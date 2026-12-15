"""Publish a simulated ingress log to Kafka, one ordered partition (see docs/design.md, 3.2.1)."""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import Any

from confluent_kafka import Producer
from confluent_kafka.admin import AdminClient, NewTopic  # type: ignore[attr-defined]

from fraudrt.features import build_log
from fraudrt.simulator import SimData, generate
from fraudrt.stream import Topics
from fraudrt.training import sim_for


def jsonable(rec: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in rec.items():
        if hasattr(v, "item"):  # numpy scalar
            v = v.item()
        out[k] = None if isinstance(v, float) and math.isnan(v) else v
    return out


def ensure_topics(broker: str, topics: Topics, partitions: int = 1) -> None:
    admin = AdminClient({"bootstrap.servers": broker})
    existing = set(admin.list_topics(timeout=10).topics)
    wanted = [t for t in (topics.events, topics.decisions, topics.late) if t not in existing]
    if not wanted:  # a second start: the topics are there already
        return
    for fut in admin.create_topics([NewTopic(t, partitions if t != topics.events else 1, 1) for t in wanted]).values():
        fut.result()


_RETRIABLE = ("NOT_LEADER_FOR_PARTITION", "LEADER_NOT_AVAILABLE", "_TIMED_OUT", "_TRANSPORT", "REQUEST_TIMED_OUT")


def _is_retriable(err: Any) -> bool:
    return any(str(getattr(err, "name", lambda: "")()) == name for name in _RETRIABLE)


def topic_end_offset(
    broker: str, topic: str, *, attempts: int = 8, backoff: float = 0.5, consumer_factory: Any = None
) -> int:
    """Number of records ever written to the (single-partition) topic, 0 when it does not exist yet.

    Right after a topic is created the broker may answer `NOT_LEADER_FOR_PARTITION` until a leader is elected; that is
    retried with a short backoff. Any other error, or a retriable one that lasts, is raised: a timeout must not look
    like an empty topic, because the whole log would be published a second time.
    """
    from confluent_kafka import Consumer, KafkaError, KafkaException, TopicPartition

    make = consumer_factory or (
        lambda: Consumer({"bootstrap.servers": broker, "group.id": "fraud-ingest-probe", "enable.auto.commit": False})
    )
    c = make()
    try:
        for attempt in range(attempts):
            try:
                return int(c.get_watermark_offsets(TopicPartition(topic, 0), timeout=10)[1])
            except KafkaException as e:
                err = e.args[0] if e.args else None
                if err is not None and err.code() == KafkaError.UNKNOWN_TOPIC_OR_PART:
                    return 0  # the topic does not exist yet
                if err is None or not _is_retriable(err) or attempt == attempts - 1:
                    raise
                time.sleep(backoff * (attempt + 1))
        raise AssertionError("unreachable")  # pragma: no cover
    finally:
        c.close()


def plan_start(existing: int, total: int) -> int:
    """Where to resume publishing a log of `total` records when the topic already holds `existing`.

    Publishing is idempotent across restarts: a repeat `docker compose up` would otherwise send the whole log
    a second time, and every payment would be scored again as a late replay of itself.
    """
    if existing > total:
        raise ValueError(
            f"the topic already holds {existing} records but this log has {total}; it was filled by a different "
            "run. Start from empty topics (`docker compose down -v`) or use another --prefix."
        )
    return existing


def publish(broker: str, topics: Topics, log: list[dict[str, Any]], start: int = 0, stop: int | None = None) -> int:
    """Send log[start:stop]; returns how many records were sent. The key is the merchant id."""
    p = Producer({"bootstrap.servers": broker, "linger.ms": 20, "enable.idempotence": True})
    n = 0
    for rec in log[start:stop]:
        p.produce(topics.events, key=str(rec["merchant_id"]), value=json.dumps(jsonable(rec)))
        n += 1
        if n % 5000 == 0:
            p.flush()
    p.flush()
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--broker", default="localhost:9092")
    ap.add_argument("--prefix", default="fraud")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--customers", type=int, default=2000)
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--scenario", choices=["baseline", "drift"], default="drift")
    a = ap.parse_args()
    data: SimData = generate(sim_for(a.scenario, a.seed, a.days, a.customers))
    topics = Topics(a.prefix)
    ensure_topics(a.broker, topics)
    log = build_log(data)
    start = plan_start(topic_end_offset(a.broker, topics.events), len(log))
    if start == len(log):
        print(f"topic {topics.events} already holds all {len(log)} records; nothing to publish")
        return
    print(publish(a.broker, topics, log, start=start), f"records published (resumed at {start})")


if __name__ == "__main__":
    main()
