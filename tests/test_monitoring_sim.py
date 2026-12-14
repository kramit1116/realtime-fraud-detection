"""Monitoring on simulator output with a planned change: card testing stops, account takeover jumps (day 36).

The model is trained before the change. Feature and score PSI barely move (fraud is well under 1% of payments),
but the alert rate drops by about 60% and recall at the threshold falls once chargebacks mature. That is the result the
monitor is built around, so it is asserted here.
"""

from __future__ import annotations

import pytest

from fraudrt import monitoring as mon
from fraudrt.model import FraudModel
from fraudrt.simulator import DAY, SimData, generate
from fraudrt.training import SplitSpec, build_frame, reference_for, sim_for, split, train_model

CHANGE = 36.0


@pytest.fixture(scope="module")
def world() -> tuple[SimData, FraudModel, mon.Reference, object]:
    cfg = sim_for("drift", 7, 60, 2000)
    data = generate(cfg)
    spec = SplitSpec(44.0)
    df = build_frame(data, spec)
    parts = split(df, spec)
    model, _ = train_model(parts)
    df["score"] = model.predict_proba(df)
    df["alert"] = df["score"] >= model.threshold
    df["payment_id"] = df.index
    return data, model, reference_for(model, parts), df


def test_alert_rate_collapses_after_the_change_but_stays_near_the_reference_before(world) -> None:  # type: ignore[no-untyped-def]
    _, _, ref, df = world
    before = mon.drift_report(ref, df[(df["day"] >= 26) & (df["day"] < 34)])
    after = mon.drift_report(ref, df[(df["day"] >= 40) & (df["day"] < 50)])
    assert before["alert_rate"] > 0.8 * ref.alert_rate
    assert after["alert_rate"] < 0.6 * ref.alert_rate  # measured: 0.0029 against 0.0073
    assert before["max_psi"] < mon.PSI_WARN  # an unchanged period is stable


def test_matured_recall_at_threshold_falls_after_the_change(world) -> None:  # type: ignore[no-untyped-def]
    data, _, _, df = world
    cfg = data.config

    def recall(start: float, end: float, now_day: float) -> float:
        win = df[(df["day"] >= start) & (df["day"] < end)]
        lab = data.labels[data.labels["report_time"] <= now_day * DAY]
        known = set(lab["payment_id"])
        m = mon.matured_metrics(win, known, now_day * DAY, cfg, maturity_days=0.0, budget_rate=0.005)
        return float(m["recall_at_threshold"])

    assert recall(40, 50, 59) < 0.85 * recall(26, 34, 59)  # measured: 0.62 against 0.81
