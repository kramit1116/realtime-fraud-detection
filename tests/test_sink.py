"""The sink stores each decision once, even when a batch is delivered twice."""

from __future__ import annotations

import json
import uuid
from typing import Any

import psycopg
import pytest
from confluent_kafka import Producer

from fraudrt import db, sink
from fraudrt.ingest import ensure_topics
from fraudrt.stream import Topics
from tests.kafka_helpers import BROKER, broker_up

pytestmark = pytest.mark.integration
if not broker_up():
    pytest.skip("no Kafka broker on localhost:9092", allow_module_level=True)


def _decision(pid: int) -> dict[str, Any]:
    return {
        "payment_id": pid, "card_id": pid % 3, "merchant_id": 9, "event_time": float(pid), "arrival_time": float(pid),
        "amount": 10.0 * pid, "score": 0.9, "alert": pid % 2 == 0, "late": False, "model_version": "t",
        "threshold": 0.5, "features": {"amount": 10.0 * pid, "c_speed_kmh": None}, "reasons": ["x"],
    }  # fmt: skip


def test_sink_stores_each_decision_once_after_a_replay() -> None:
    try:
        conn = db.connect()
    except psycopg.OperationalError:
        pytest.skip("no Postgres")
    conn.execute("DROP TABLE IF EXISTS labels, decisions")
    db.init_schema(conn)
    prefix = f"sk{uuid.uuid4().hex[:6]}"
    topics = Topics(prefix)
    ensure_topics(BROKER, topics)
    p = Producer({"bootstrap.servers": BROKER})
    for _ in range(2):  # the same 40 decisions twice: what a crashed-and-restarted processor can produce
        for pid in range(1, 41):
            p.produce(topics.decisions, key=str(pid), value=json.dumps(_decision(pid)))
    p.flush()
    sink.run(BROKER, topics, f"{prefix}-sink", stop_after_idle_s=4)
    assert conn.execute("SELECT count(*) AS n FROM decisions").fetchone()["n"] == 40  # type: ignore[index]
    assert len(db.alert_queue(conn, "open", limit=100)) == 20
    assert db.get_alert(conn, 7)["features"]["c_speed_kmh"] is None  # type: ignore[index]
    # a second run with the same group finds nothing new (offsets were committed after the database commit)
    assert sink.run(BROKER, topics, f"{prefix}-sink", stop_after_idle_s=2) is None
    assert conn.execute("SELECT count(*) AS n FROM decisions").fetchone()["n"] == 40  # type: ignore[index]


def test_sink_stores_chargebacks_from_the_ingress_log_and_skips_payments() -> None:
    try:
        conn = db.connect()
    except psycopg.OperationalError:
        pytest.skip("no Postgres")
    conn.execute("DROP TABLE IF EXISTS labels, decisions")
    db.init_schema(conn)
    prefix = f"sl{uuid.uuid4().hex[:6]}"
    topics = Topics(prefix)
    ensure_topics(BROKER, topics)
    p = Producer({"bootstrap.servers": BROKER})
    recs = [{"kind": "payment", "payment_id": 1}, {"kind": "label", "payment_id": 1, "report_time": 90.0}] * 2
    for r in recs:  # repeated on purpose: a replayed report must not create a second row
        p.produce(topics.events, key="9", value=json.dumps(r))
    p.flush()
    sink.run(BROKER, topics, f"{prefix}-sink", stop_after_idle_s=10)  # a new group needs a few seconds to be assigned
    assert db.chargeback_ids(conn) == {1}
    assert db.chargeback_ids(conn, known_at=50.0) == set()


def test_a_message_that_is_not_json_does_not_stop_the_sink() -> None:
    """Finding 6 of review 1: log and skip it, store the rest, and do not read it again after a restart."""
    try:
        conn = db.connect()
    except psycopg.OperationalError:
        pytest.skip("no Postgres")
    conn.execute("DROP TABLE IF EXISTS labels, decisions")
    db.init_schema(conn)
    prefix = f"sb{uuid.uuid4().hex[:6]}"
    topics = Topics(prefix)
    ensure_topics(BROKER, topics)
    p = Producer({"bootstrap.servers": BROKER})
    p.produce(topics.decisions, key="1", value=json.dumps(_decision(1)))
    p.produce(topics.decisions, key="x", value=b"not json")
    p.produce(topics.decisions, key="y", value=b"[1, 2]")  # JSON, but not an object
    p.produce(topics.decisions, key="2", value=json.dumps(_decision(2)))
    p.produce(topics.events, key="z", value=b"\xff\xfe not utf-8")
    p.flush()
    sink.run(BROKER, topics, f"{prefix}-sink", stop_after_idle_s=10)
    assert conn.execute("SELECT count(*) AS n FROM decisions").fetchone()["n"] == 2  # type: ignore[index]
    sink.run(BROKER, topics, f"{prefix}-sink", stop_after_idle_s=4)  # a restart: no crash, nothing changes
    assert conn.execute("SELECT count(*) AS n FROM decisions").fetchone()["n"] == 2  # type: ignore[index]
