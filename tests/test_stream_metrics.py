from __future__ import annotations

import lightgbm as lgb
import numpy as np
from prometheus_client import REGISTRY

from fraudrt.features import FEATURE_NAMES
from fraudrt.model import FraudModel
from fraudrt.stream import decide


def tiny_model(version: str) -> FraudModel:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, len(FEATURE_NAMES)))
    y = (x[:, 0] > 1).astype(int)
    ds = lgb.Dataset(x, y, feature_name=FEATURE_NAMES)
    b = lgb.train({"objective": "binary", "verbose": -1, "num_leaves": 4}, ds, 10)
    return FraudModel(b, [0.0, 1.0], [0.0, 1.0], threshold=0.5, version=version)


def test_decide_counts_decisions_alerts_and_late_events() -> None:
    m = tiny_model("metrics-test")
    rec = {"payment_id": 1, "card_id": 1, "merchant_id": 1, "event_time": 1.0, "arrival_time": 1.0, "amount": 5.0}
    hi = {n: 0.0 for n in FEATURE_NAMES} | {"amount": 5.0}
    hi[FEATURE_NAMES[0]] = 5.0
    lo = {n: 0.0 for n in FEATURE_NAMES} | {"amount": 5.0}
    lo[FEATURE_NAMES[0]] = -5.0
    before_late = REGISTRY.get_sample_value("fraud_late_events_total") or 0.0
    assert decide(m, rec, hi, late=False)["alert"] is True
    assert decide(m, rec, lo, late=True)["alert"] is False
    labels = {"model_version": "metrics-test"}
    assert REGISTRY.get_sample_value("fraud_decisions_total", labels) == 2
    assert REGISTRY.get_sample_value("fraud_alerts_total", labels) == 1
    assert REGISTRY.get_sample_value("fraud_late_events_total") == before_late + 1
    assert (REGISTRY.get_sample_value("fraud_score_seconds_count") or 0) >= 2
