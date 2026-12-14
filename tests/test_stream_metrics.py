from __future__ import annotations

from prometheus_client import REGISTRY

from fraudrt.scoring import decide
from tests.helpers import feats, tiny_model


def test_decide_counts_decisions_alerts_and_late_events() -> None:
    m = tiny_model("metrics-test")
    rec = {"payment_id": 1, "card_id": 1, "merchant_id": 1, "event_time": 1.0, "arrival_time": 1.0, "amount": 5.0}
    hi, lo = feats(5.0), feats(-5.0)
    before_late = REGISTRY.get_sample_value("fraud_late_events_total") or 0.0
    assert decide(m, rec, hi, late=False)["alert"] is True
    assert decide(m, rec, lo, late=True)["alert"] is False
    labels = {"model_version": "metrics-test"}
    assert REGISTRY.get_sample_value("fraud_decisions_total", labels) == 2
    assert REGISTRY.get_sample_value("fraud_alerts_total", labels) == 1
    assert REGISTRY.get_sample_value("fraud_late_events_total") == before_late + 1
    assert (REGISTRY.get_sample_value("fraud_score_seconds_count") or 0) >= 2
