"""Finding 2 of review 1: starting the stack twice must not replay the log or change stored decisions."""

from __future__ import annotations

import json
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import psycopg
import pytest
from confluent_kafka import KafkaError, KafkaException

from fraudrt import db, ingest
from fraudrt.stream import Topics
from tests.kafka_helpers import BROKER, broker_up
from tests.test_db import dec


def test_plan_start_resumes_and_refuses_a_foreign_topic() -> None:
    assert ingest.plan_start(0, 100) == 0
    assert ingest.plan_start(40, 100) == 40  # a partial publish continues where it stopped
    assert ingest.plan_start(100, 100) == 100  # nothing left to send
    with pytest.raises(ValueError, match="down -v"):
        ingest.plan_start(101, 100)


@pytest.mark.integration
def test_publishing_twice_leaves_the_topic_unchanged() -> None:
    if not broker_up():
        pytest.skip("no Kafka")
    topics = Topics(f"id{uuid.uuid4().hex[:6]}")
    ingest.ensure_topics(BROKER, topics)
    log: list[dict[str, Any]] = [{"kind": "payment", "payment_id": i, "merchant_id": i % 3} for i in range(250)]
    for _ in range(2):
        start = ingest.plan_start(ingest.topic_end_offset(BROKER, topics.events), len(log))
        if start < len(log):
            ingest.publish(BROKER, topics, log, start=start)
    assert ingest.topic_end_offset(BROKER, topics.events) == 250
    # a partial first run is completed, not repeated
    t2 = Topics(f"id{uuid.uuid4().hex[:6]}")
    ingest.ensure_topics(BROKER, t2)
    ingest.publish(BROKER, t2, log, stop=100)
    ingest.publish(BROKER, t2, log, start=ingest.plan_start(ingest.topic_end_offset(BROKER, t2.events), 250))
    assert ingest.topic_end_offset(BROKER, t2.events) == 250


@pytest.mark.integration
def test_ingest_command_is_idempotent(tmp_path: Path) -> None:
    if not broker_up():
        pytest.skip("no Kafka")
    prefix = f"cmd{uuid.uuid4().hex[:6]}"
    args = [sys.executable, "-m", "fraudrt.ingest", "--broker", BROKER, "--prefix", prefix, "--customers", "30",
            "--days", "4", "--scenario", "baseline"]  # fmt: skip
    first = subprocess.run(args, capture_output=True, text=True, timeout=300)
    assert first.returncode == 0, first.stderr[-1000:]
    n = ingest.topic_end_offset(BROKER, Topics(prefix).events)
    assert n > 0 and f"{n} records published" in first.stdout
    second = subprocess.run(args, capture_output=True, text=True, timeout=300)
    assert second.returncode == 0 and "nothing to publish" in second.stdout
    assert ingest.topic_end_offset(BROKER, Topics(prefix).events) == n


@pytest.mark.integration
def test_a_replayed_decision_never_overwrites_the_stored_one() -> None:
    try:
        conn = db.connect()
    except psycopg.OperationalError:
        pytest.skip("no Postgres")
    conn.execute("DROP TABLE IF EXISTS labels, decisions, release_audit")
    db.init_schema(conn)
    original = dec(7, score=0.91, alert=True)
    db.upsert_decisions(conn, [original])
    replay = dec(7, score=0.02, alert=False, late=True, features={"amount": 1.0}, reasons=["x"])
    db.upsert_decisions(conn, [replay])
    row = conn.execute("SELECT score, alert, late, features FROM decisions WHERE payment_id = 7").fetchone()
    assert row is not None and row["score"] == pytest.approx(0.91) and row["alert"] is True and row["late"] is False
    assert json.dumps(row["features"], sort_keys=True) == json.dumps(original["features"], sort_keys=True)


class _FakeConsumer:
    def __init__(self, *outcomes: Any) -> None:
        self.outcomes = list(outcomes)
        self.calls = 0
        self.closed = False

    def get_watermark_offsets(self, tp: Any, timeout: float = 0) -> tuple[int, int]:
        self.calls += 1
        out = self.outcomes.pop(0)
        if isinstance(out, tuple):
            return 0, out[0]  # (end offset,)
        raise KafkaException(KafkaError(out))

    def close(self) -> None:
        self.closed = True


def test_a_leader_that_is_not_elected_yet_is_retried() -> None:
    fake = _FakeConsumer(KafkaError.NOT_LEADER_FOR_PARTITION, KafkaError.LEADER_NOT_AVAILABLE, (42,))
    got = ingest.topic_end_offset("x", "t", backoff=0, consumer_factory=lambda: fake)
    assert got == 42 and fake.calls == 3 and fake.closed


def test_a_lasting_error_is_raised_not_read_as_an_empty_topic() -> None:
    fake = _FakeConsumer(*[KafkaError._TIMED_OUT] * 3)
    with pytest.raises(KafkaException):
        ingest.topic_end_offset("x", "t", attempts=3, backoff=0, consumer_factory=lambda: fake)
    assert fake.calls == 3 and fake.closed


def test_an_unknown_topic_is_zero_and_other_errors_are_not_retried() -> None:
    unknown = _FakeConsumer(KafkaError.UNKNOWN_TOPIC_OR_PART)
    assert ingest.topic_end_offset("x", "t", consumer_factory=lambda: unknown) == 0
    fake = _FakeConsumer(KafkaError._FATAL, (5,))
    with pytest.raises(KafkaException):
        ingest.topic_end_offset("x", "t", backoff=0, consumer_factory=lambda: fake)
    assert fake.calls == 1
