"""Publish a simulated ingress log to Kafka, one ordered partition (see docs/design.md, 3.2.1)."""

from __future__ import annotations

import argparse
import json
import math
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
    for fut in admin.create_topics([NewTopic(t, partitions if t != topics.events else 1, 1) for t in wanted]).values():
        fut.result()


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
    print(publish(a.broker, topics, build_log(data)), "records published")


if __name__ == "__main__":
    main()
