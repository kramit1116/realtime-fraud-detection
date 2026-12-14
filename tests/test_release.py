from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraudrt import release as R
from fraudrt.features import FEATURE_NAMES
from fraudrt.monitoring import build_reference
from tests.helpers import REC, feats, tiny_model


def test_canary_cohort_is_stable_proportional_and_nested() -> None:
    cards = range(20000)
    ten = {c for c in cards if R.in_canary(c, 0.10)}
    assert 0.09 < len(ten) / 20000 < 0.11
    assert ten == {c for c in cards if R.in_canary(c, 0.10)}  # same answer every time
    assert ten <= {c for c in cards if R.in_canary(c, 0.30)}  # growing the share never moves a card back
    assert not any(R.in_canary(c, 0.0) for c in range(100))


def test_router_steady_serves_champion_only() -> None:
    r = R.Router(tiny_model("champ"), tiny_model("chall", flip=True))
    out = r.route(REC, feats(5.0), False)
    assert out["model_version"] == "champ" and out["cohort"] == "champion" and "shadow_score" not in out


def test_shadow_scores_without_acting() -> None:
    r = R.Router(tiny_model("champ"), tiny_model("chall", flip=True), stage=R.SHADOW)
    out = r.route(REC, feats(5.0), False)
    assert out["model_version"] == "champ" and out["alert"] is True  # the champion decides
    assert out["shadow_version"] == "chall" and out["shadow_score"] < 0.5  # the flipped model disagrees


def test_canary_routes_a_stable_share_to_the_challenger() -> None:
    r = R.Router(tiny_model("champ"), tiny_model("chall"), stage=R.CANARY, share=0.2)
    versions = [r.route({**REC, "card_id": c}, feats(), False)["model_version"] for c in range(2000)]
    assert 0.17 < versions.count("chall") / 2000 < 0.23
    again = [r.route({**REC, "card_id": c}, feats(), False)["model_version"] for c in range(2000)]
    assert versions == again


def test_failing_challenger_never_blocks_a_payment() -> None:
    chall = tiny_model("chall")
    chall.booster = None  # type: ignore[assignment]  # any call into it raises
    r = R.Router(tiny_model("champ"), chall, stage=R.CANARY, share=1.0)
    out = r.route(REC, feats(5.0), False)
    assert out["model_version"] == "champ" and out["error"] is True and out["cohort"] == "champion"


def test_router_follows_the_state_file(tmp_path: Path) -> None:
    for name, flip in (("a", False), ("b", True)):
        tiny_model(name, flip=flip).save(tmp_path / name)
    path = tmp_path / "state.json"
    st = R.ReleaseState(str(tmp_path / "a"), "a")
    st.save(path)
    r = R.Router.from_state(path)
    assert r.champion.version == "a" and r.stage == R.STEADY and not r.reload()
    st.challenger_dir, st.challenger_version, st.stage, st.canary_share = str(tmp_path / "b"), "b", R.CANARY, 1.0
    st.save(path)
    import os

    os.utime(path, (1e9, 1e9 + 5))  # make the change visible even on a coarse file clock
    assert r.reload() and r.challenger is not None and r.challenger.version == "b" and r.stage == R.CANARY


REF = build_reference(
    pd.DataFrame({**{c: np.random.default_rng(0).normal(size=4000) for c in FEATURE_NAMES},
                  "score": np.random.default_rng(1).beta(1, 40, 4000)}), alert_rate=0.01)  # fmt: skip


def cohort_frame(n: int, alert_rate: float, errors: float = 0.0, ms: float = 1.0, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    score = rng.beta(1, 40, 2 * n)
    alert = rng.random(2 * n) < alert_rate
    return pd.DataFrame({
        "cohort": ["champion"] * n + ["canary"] * n, "alert": alert, "score": score,
        "score_ms": rng.normal(ms, 0.05, 2 * n).clip(0.1), "error": rng.random(2 * n) < errors,
    })  # fmt: skip


def test_guards_pass_a_healthy_canary() -> None:
    v = R.evaluate_canary(cohort_frame(3000, 0.01), REF)
    assert v.status == "ok", v.breaches


def test_few_alerts_in_a_small_canary_are_not_a_breach() -> None:
    # 700 payments at a 0.3% reference rate: about 2 alerts expected, 0 or 5 are ordinary chance
    assert R.alert_rate_breach(0, 700, 0.003, (0.4, 2.5)) is None
    assert R.alert_rate_breach(5, 700, 0.003, (0.4, 2.5)) is None
    assert R.alert_rate_breach(700, 700, 0.003, (0.4, 2.5)) is not None  # alerting on everything is never chance
    assert R.alert_rate_breach(0, 20000, 0.003, (0.4, 2.5)) is not None  # silence over many payments is a signal


def test_guards_need_enough_payments() -> None:
    assert R.evaluate_canary(cohort_frame(100, 0.01), REF).status == "insufficient"


@pytest.mark.parametrize(
    ("kwargs", "word"),
    [
        ({"alert_rate": 0.2}, "alert rate"),
        ({"alert_rate": 0.0}, "alert rate"),
        ({"alert_rate": 0.01, "errors": 0.05}, "error rate"),
        ({"alert_rate": 0.01, "ms": 30.0}, "scoring time"),
    ],
)  # fmt: skip
def test_guards_catch_each_kind_of_breakage(kwargs: dict[str, float], word: str) -> None:
    df = cohort_frame(3000, 0.01)
    bad = cohort_frame(3000, kwargs.get("alert_rate", 0.01), kwargs.get("errors", 0.0), kwargs.get("ms", 1.0), seed=1)
    cols = ["alert", "score_ms", "error"]
    is_canary = df["cohort"] == "canary"
    df.loc[is_canary, cols] = bad.loc[bad["cohort"] == "canary", cols].to_numpy()
    v = R.evaluate_canary(df, REF)
    assert v.status == "breach" and any(word in b for b in v.breaches), v.breaches


def test_guards_catch_a_shifted_score_distribution() -> None:
    df = cohort_frame(3000, 0.01)
    df.loc[df["cohort"] == "canary", "score"] = 0.5
    assert any("score PSI" in b for b in R.evaluate_canary(df, REF).breaches)


def test_trigger_needs_consecutive_days_and_resets_on_a_good_day() -> None:
    t = R.RetrainTrigger()
    assert t.observe(0.3, 0.0, None) is None and t.observe(0.3, 0.0, None) is None
    assert t.observe(1.0, 0.0, None) is None  # a good day breaks the run
    assert [t.observe(0.3, 0.0, None) for _ in range(3)] == [None, None, "alert_rate_low"]


def test_trigger_reasons() -> None:
    assert [R.RetrainTrigger().observe(1.0, 0.4, None) for _ in range(1)] == [None]
    t = R.RetrainTrigger()
    assert [t.observe(1.0, 0.4, None) for _ in range(3)][-1] == "feature_drift"
    t = R.RetrainTrigger()
    assert [t.observe(1.0, 0.0, 0.5) for _ in range(3)][-1] == "matured_recall"
    t = R.RetrainTrigger()
    assert [t.observe(3.0, 0.0, None) for _ in range(3)][-1] == "alert_rate_high"


def _saved(tmp_path: Path, version: str) -> str:
    tiny_model(version).save(tmp_path / version)
    return str(tmp_path / version)


def test_manager_moves_through_stages_in_order_and_audits(tmp_path: Path) -> None:
    aliases: list[tuple[str, str]] = []
    path = tmp_path / "s.json"
    m = R.ReleaseManager(R.ReleaseState("d1", "v1"), path, lambda a, v: aliases.append((a, v)))
    with pytest.raises(RuntimeError):
        m.start_canary(1.0, 0.1)  # no shadow yet
    m.start_shadow(1.0, _saved(tmp_path, "v2"), "v2")
    with pytest.raises(RuntimeError):
        m.start_shadow(2.0, _saved(tmp_path, "v3"), "v3")  # one candidate at a time
    m.start_canary(2.0, 0.1)
    assert R.ReleaseState.load(path).stage == R.CANARY
    m.promote(3.0)
    st = R.ReleaseState.load(path)
    assert (st.champion_version, st.stage, st.challenger_version) == ("v2", R.STEADY, None)
    assert aliases == [("challenger", "v2"), ("champion", "v2")]
    assert [a.action for a in m.audit] == ["start_shadow", "start_canary", "promote"]


def test_rollback_restores_the_champion_and_keeps_reasons(tmp_path: Path) -> None:
    m = R.ReleaseManager(R.ReleaseState("d1", "v1"), tmp_path / "s.json")
    m.start_shadow(1.0, _saved(tmp_path, "v2"), "v2")
    m.start_canary(2.0, 0.1)
    m.rollback(3.0, ["alert rate 0.2 outside 0.004 to 0.025"])
    st = R.ReleaseState.load(tmp_path / "s.json")
    assert (st.champion_version, st.stage, st.challenger_dir) == ("v1", R.STEADY, None)
    last = m.audit[-1]
    assert last.action == "rollback" and last.detail["version"] == "v2" and "alert rate" in last.detail["reasons"][0]
    with pytest.raises(RuntimeError):
        m.rollback(4.0, [])
