import numpy as np
import pytest

from fraudrt import evaluation as ev
from fraudrt import rules
from fraudrt.model import FraudModel, top_reasons
from fraudrt.simulator import SimConfig, generate
from fraudrt.training import SplitSpec, build_frame, split, train_model

SPEC = SplitSpec(label_cut=30.0, gap=10.0, calib_days=4.0, valid_days=4.0)


@pytest.fixture(scope="module")
def world():
    d = generate(SimConfig(seed=9, n_customers=1500, days=40))
    df = build_frame(d, SPEC)
    return d, df, split(df, SPEC)


def test_split_is_by_time_with_no_overlap(world):
    _, df, parts = world
    bounds = {k: (v["day"].min(), v["day"].max()) for k, v in parts.items()}
    assert bounds["train"][1] < bounds["valid"][0] <= bounds["valid"][1] < bounds["calib"][0]
    assert bounds["calib"][1] < bounds["test"][0]
    assert sum(len(v) for v in parts.values()) == len(df)


def test_split_boundaries_follow_the_spec():
    assert (SPEC.calib_end, SPEC.valid_end, SPEC.train_end) == (20.0, 16.0, 12.0)


def test_training_labels_are_those_known_at_the_cut(world):
    d, df, parts = world
    known = d.labels[d.labels["report_time"] <= SPEC.label_cut * 86400]
    assert set(df.index[df["label"]]) == set(known["payment_id"])
    # no training-side label comes from a report after the cut
    late = d.labels[d.labels["report_time"] > SPEC.label_cut * 86400]["payment_id"]
    assert not parts["train"].loc[parts["train"].index.intersection(late), "label"].any()


def test_rows_before_the_gap_have_mostly_matured_labels(world):
    _, _, parts = world
    tr = parts["train"]
    assert tr["label"].sum() >= 0.85 * tr["is_fraud"].sum()


def test_model_beats_rules_and_calibrates(world):
    _, _, parts = world
    model, info = train_model(parts)
    te = parts["test"]
    y = te["is_fraud"].to_numpy(bool)
    p = model.predict_proba(te)
    assert ((p >= 0) & (p <= 1)).all()
    tr = parts["train"]
    rp = rules.tune(tr, tr["label"].to_numpy(bool), tr["amount"].to_numpy(), 5.0)
    assert ev.pr_auc(y, p) > ev.pr_auc(y, rules.rule_score(te, rp)) + 0.1
    # calibration: mean predicted close to the observed rate on the calibration slice
    ca = parts["calib"]
    assert model.predict_proba(ca).mean() == pytest.approx(ca["label"].mean(), rel=0.05)
    assert 0 < info["threshold"] <= 1.0


def test_model_files_roundtrip_without_pickle(world, tmp_path):
    _, _, parts = world
    model, _ = train_model(parts)
    model.save(tmp_path)
    again = FraudModel.load(tmp_path)
    te = parts["test"].head(500)
    np.testing.assert_allclose(model.predict_proba(te), again.predict_proba(te))
    assert again.threshold == model.threshold


def test_reasons_are_plain_words_for_a_flagged_payment(world):
    _, _, parts = world
    model, _ = train_model(parts)
    te = parts["test"]
    top = te.loc[te["is_fraud"]].head(20)
    reasons = top_reasons(model.contributions(top).iloc[0], k=3)
    assert 1 <= len(reasons) <= 3 and all(isinstance(r, str) and len(r) > 10 for r in reasons)


def test_rules_tuning_lowers_training_cost(world):
    _, _, parts = world
    tr = parts["train"]
    y, a = tr["label"].to_numpy(bool), tr["amount"].to_numpy()
    tuned = rules.tune(tr, y, a, 5.0)
    default = rules.RuleParams()

    def cost(p):
        al = rules.rule_alerts(tr, p)
        return a[y & ~al].sum() + 5.0 * al.sum()

    assert cost(tuned) <= cost(default)


def test_reason_wording_follows_the_direction_of_the_value():
    """Finding 3 of review 1: a small amount must never be described as a large one."""
    import pandas as pd

    from fraudrt.model import reason_text

    med = {"amount": 40.0, "c_since_last_s": 3600.0, "dist_home_km": 8.0}
    small = reason_text("amount", 2.62, med["amount"])
    large = reason_text("amount", 900.0, med["amount"])
    assert "large" not in small and "small" in small and "2.62" in small
    assert "large" in large and "small" not in large
    assert "very short" in reason_text("c_since_last_s", 5.0, med["c_since_last_s"])
    assert "long time" in reason_text("c_since_last_s", 7200.0, med["c_since_last_s"])
    assert "far from" in reason_text("dist_home_km", 900.0, med["dist_home_km"])
    assert "close to" in reason_text("dist_home_km", 0.2, med["dist_home_km"])
    # without medians (an older model file) the value is shown and the wording stays the generic one
    assert "(2.62)" in reason_text("amount", 2.62, None)
    assert "missing" in reason_text("c_n_1h", float("nan"), 3.0)
    # through top_reasons with a contribution row
    contrib = pd.Series({"amount": 2.0, "c_n_1h": 0.5, "hour_local": -1.0})
    got = top_reasons(contrib, {"amount": 2.62, "c_n_1h": 1.0, "hour_local": 3}, {"amount": 40.0, "c_n_1h": 1.0}, k=2)
    assert got[0].startswith("unusually small amount") and len(got) == 2


def test_trained_model_carries_medians_and_card_testing_alerts_say_small(world):
    _, _, parts = world
    model, _ = train_model(parts)
    assert model.feature_median is not None and set(model.feature_median) >= {"amount", "dist_home_km"}
    import tempfile
    from pathlib import Path

    from fraudrt.features import FEATURE_NAMES as FN
    from fraudrt.model import FraudModel

    with tempfile.TemporaryDirectory() as d:
        model.save(Path(d))
        again = FraudModel.load(Path(d))
    assert again.feature_median == model.feature_median
    te = parts["test"]
    low = te[te["amount"] < model.feature_median["amount"]].head(50)
    contrib = model.contributions(low)
    for i in range(len(low)):
        r = top_reasons(contrib.iloc[i], {n: float(low.iloc[i][n]) for n in FN}, model.feature_median, k=5)
        assert not any(x.startswith("unusually large amount") for x in r)
