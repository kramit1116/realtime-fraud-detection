from unittest.mock import MagicMock

import pytest

from fraudrt import ingest, model, sink


def test_value_at_median_gets_no_direction():
    text = model.reason_text("amount", 20.0, 20.0)
    assert "(typical)" in text
    assert "unusually large" in text and "card testing" not in text
    assert "card testing" in model.reason_text("amount", 1.0, 20.0)


def test_watermark_timeout_is_not_an_empty_topic(monkeypatch):
    from confluent_kafka import KafkaError, KafkaException

    class C:
        def __init__(self, *_a, **_k): ...
        def get_watermark_offsets(self, *_a, **_k):
            raise KafkaException(KafkaError(KafkaError._TIMED_OUT))
        def close(self): ...

    monkeypatch.setattr("confluent_kafka.Consumer", C)
    with pytest.raises(KafkaException):
        ingest.topic_end_offset("x:1", "t", attempts=2, backoff=0)


def test_malformed_label_is_skipped(monkeypatch):
    msgs = [{"kind": "label"}, {"kind": "label", "payment_id": 7, "report_time": 5.0}]
    it = iter(msgs)

    def poll(_t):
        try:
            m = MagicMock()
            m.error.return_value = None
            m._rec = next(it)
            return m
        except StopIteration:
            return None

    consumer = MagicMock()
    consumer.poll.side_effect = poll
    monkeypatch.setattr(sink, "_parse", lambda m: m._rec)
    up = MagicMock()
    monkeypatch.setattr(sink.db, "upsert_chargebacks", up)
    assert sink.drain_labels(consumer, object(), max_wait_s=0.3) == 2
    assert up.call_args[0][1] == [(7, 5.0)]
