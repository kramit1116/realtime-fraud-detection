from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
import pytest

from fraudrt import monitoring as mon
from fraudrt.features import FEATURE_NAMES
from fraudrt.logs import JsonFormatter
from fraudrt.simulator import DAY, SimConfig


def frame(n: int, seed: int, shift: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = {c: rng.normal(0, 1, n) for c in FEATURE_NAMES}
    d["amount"] = rng.normal(shift, 1, n)
    d["c_speed_kmh"] = np.where(rng.random(n) < 0.1, np.nan, d["c_speed_kmh"])
    d["score"] = rng.beta(1, 30, n)
    d["alert"] = d["score"] > 0.1
    d["arrival_time"] = np.sort(rng.uniform(0, 5 * DAY, n))
    d["payment_id"] = np.arange(n)
    return pd.DataFrame(d)


def test_psi_is_zero_for_equal_shares_and_grows_with_shift() -> None:
    a = np.array([0.25, 0.25, 0.25, 0.25, 0.0])
    assert mon.psi(a, a) == pytest.approx(0.0)
    assert mon.psi(a, np.array([0.4, 0.3, 0.2, 0.1, 0.0])) < mon.psi(a, np.array([0.7, 0.2, 0.05, 0.05, 0.0]))


def test_unshifted_stream_is_stable() -> None:
    ref = mon.build_reference(frame(20000, 1), alert_rate=0.02)
    rep = mon.drift_report(ref, frame(5000, 2))
    assert rep["max_psi"] < mon.PSI_WARN
    assert rep["score_psi"] < mon.PSI_WARN


def test_shifted_feature_is_named_and_exceeds_alarm() -> None:
    ref = mon.build_reference(frame(20000, 1), alert_rate=0.02)
    rep = mon.drift_report(ref, frame(5000, 3, shift=1.5))
    assert rep["max_feature"] == "amount"
    assert rep["max_psi"] > mon.PSI_ALARM
    others = {k: v for k, v in rep["psi"].items() if k != "amount"}
    assert max(others.values()) < mon.PSI_WARN


def test_missing_values_are_their_own_bin() -> None:
    train = frame(20000, 1)
    ref = mon.build_reference(train, 0.02)
    cur = frame(5000, 2)
    cur["c_speed_kmh"] = np.nan  # a feed that stopped sending the field
    assert mon.drift_report(ref, cur)["psi"]["c_speed_kmh"] > mon.PSI_ALARM


def test_empty_window_does_not_crash() -> None:
    ref = mon.build_reference(frame(2000, 1), 0.02)
    rep = mon.drift_report(ref, frame(0, 1))
    assert rep["n"] == 0 and rep["max_psi"] == 0.0


def test_reference_roundtrip(tmp_path: pytest.TempPathFactory) -> None:
    ref = mon.build_reference(frame(2000, 1), 0.02)
    p = tmp_path / "r.json"  # type: ignore[operator]
    ref.save(p)
    assert mon.Reference.load(p) == ref


def test_label_completeness_grows_with_age() -> None:
    cfg = SimConfig()
    shares = [mon.expected_label_share(d, cfg) for d in (0, 1, 3, 10, 30, 60)]
    assert shares == sorted(shares) and shares[0] == 0.0
    assert shares[2] == pytest.approx(0.45, abs=0.001)  # median delay: half of the reported share
    assert shares[-1] <= 1 - cfg.unreported_fraud_share + 1e-9


def test_matured_metrics_only_use_old_payments_and_known_labels() -> None:
    df = frame(4000, 5)
    rng = np.random.default_rng(0)
    fraud = set(df["payment_id"][rng.random(len(df)) < 0.02])
    df.loc[df["payment_id"].isin(fraud), "score"] = 0.9  # a perfect model
    cfg = SimConfig()
    now = 5 * DAY
    m = mon.matured_metrics(df, fraud, now, cfg, maturity_days=2.0, budget_rate=0.05)
    assert m["n"] == int((df["arrival_time"] <= now - 2 * DAY).sum())
    assert m["pr_auc"] > 0.99 and m["recall_at_budget"] > 0.99
    assert 0 < m["label_completeness"] < 1
    none = mon.matured_metrics(df, fraud, now, cfg, maturity_days=10.0, budget_rate=0.05)
    assert none["n"] == 0 and np.isnan(none["pr_auc"])


def test_windows_partition_decisions() -> None:
    df = frame(1000, 4)
    ws = mon.windows(df, DAY, 0.0, 5 * DAY)
    assert len(ws) == 5 and sum(len(w[2]) for w in ws) == len(df)


def test_json_formatter_merges_json_messages_and_extras() -> None:
    rec = logging.LogRecord("x", logging.INFO, "f", 1, json.dumps({"event": "e", "n": 3}), (), None)
    rec.model = "v1"
    out = json.loads(JsonFormatter().format(rec))
    assert out["event"] == "e" and out["n"] == 3 and out["model"] == "v1" and out["level"] == "INFO"
    plain = json.loads(JsonFormatter().format(logging.LogRecord("x", logging.WARNING, "f", 1, "hello", (), None)))
    assert plain["msg"] == "hello"
