"""Turning a feature vector into a decision record, with the metrics every scoring call updates.

Kept apart from `stream.py` so that it is imported once however the processor is started (`python -m
fraudrt.stream` runs stream.py as `__main__`, and a second import would register the metrics twice).
"""

from __future__ import annotations

import math
import time
from typing import Any

from prometheus_client import Counter, Histogram

from fraudrt.model import FraudModel, top_reasons

DECISIONS = Counter("fraud_decisions_total", "Payments scored", ["model_version"])
ALERTS = Counter("fraud_alerts_total", "Alerts raised", ["model_version"])
LOAD_FAILURES = Counter("fraud_model_load_failures_total", "Models or release state that could not be loaded", ["role"])
LATE = Counter("fraud_late_events_total", "Payments older than the grace period")
SCORE_SECONDS = Histogram(
    "fraud_score_seconds", "Time to turn a feature vector into a decision (model call and reasons)",
    buckets=(0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.5),
)  # fmt: skip


def clean(v: float) -> float | None:
    """JSON has no NaN; missing values travel as null and come back as NaN."""
    return None if isinstance(v, float) and math.isnan(v) else v


def decide(model: FraudModel, rec: dict[str, Any], feats: dict[str, float], late: bool) -> dict[str, Any]:
    """Turn a feature vector into the decision record that is published and stored."""
    t0 = time.perf_counter()
    score = model.score_row(feats)
    alert = score >= model.threshold
    out: dict[str, Any] = {
        "payment_id": rec["payment_id"], "card_id": rec["card_id"], "merchant_id": rec["merchant_id"],
        "event_time": rec["event_time"], "arrival_time": rec["arrival_time"], "amount": rec["amount"],
        "score": score, "alert": bool(alert), "late": late, "model_version": model.version,
        "threshold": model.threshold, "features": {k: clean(v) for k, v in feats.items()},
    }  # fmt: skip
    if alert:
        import pandas as pd

        row = pd.DataFrame([feats])
        out["reasons"] = top_reasons(model.contributions(row).iloc[0], feats, model.feature_median)
    SCORE_SECONDS.observe(time.perf_counter() - t0)
    DECISIONS.labels(model.version).inc()
    if alert:
        ALERTS.labels(model.version).inc()
    if late:
        LATE.inc()
    return out
