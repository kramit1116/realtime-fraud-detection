"""Postgres sink: reads `decisions` (committed messages only) and upserts them.

Offsets are committed after the database commit. A crash between the two replays a batch, which the upsert on
`payment_id` absorbs, so the table ends up with exactly one row per payment.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from typing import Any

from confluent_kafka import Consumer

from fraudrt import db
from fraudrt.stream import Topics, wait_for_broker

log = logging.getLogger("fraudrt.sink")


def make_consumer(broker: str, topic: str, group: str) -> Consumer:
    c = Consumer({
        "bootstrap.servers": broker, "group.id": group, "auto.offset.reset": "earliest",
        "isolation.level": "read_committed", "enable.auto.commit": False,
    })  # fmt: skip
    c.subscribe([topic])
    return c


def _parse(m: Any) -> dict[str, Any] | None:
    """The message as a dict, or None for a message that is not a JSON object (logged, then skipped).

    One poison message must not stop the sink: on restart it would be read again and stop it again."""
    try:
        rec = json.loads(m.value() or b"{}")
    except (ValueError, UnicodeDecodeError) as exc:
        rec = None
        reason = f"{type(exc).__name__}: {exc}"
    else:
        reason = "not a JSON object"
    if not isinstance(rec, dict):
        log.warning(json.dumps({"event": "bad_message", "topic": m.topic(), "partition": m.partition(),
                                "offset": m.offset(), "reason": reason}))  # fmt: skip
        return None
    return rec


def drain(consumer: Consumer, conn: Any, batch_size: int = 500, max_wait_s: float = 1.0) -> int:
    """Read one batch, store it, then commit offsets. Returns the number of decisions stored."""
    batch: list[dict[str, Any]] = []
    skipped = 0
    deadline = time.time() + max_wait_s
    while len(batch) < batch_size and time.time() < deadline:
        m = consumer.poll(0.2)
        if m is None:
            continue
        if m.error():
            log.warning(json.dumps({"event": "kafka_error", "error": str(m.error())}))
            continue
        rec = _parse(m)
        if rec is not None:
            batch.append(rec)
        else:
            skipped += 1
    if not batch:
        if skipped:  # only bad messages: commit past them, or the next start reads them again
            consumer.commit(asynchronous=False)
        return skipped
    n = db.upsert_decisions(conn, batch)
    consumer.commit(asynchronous=False)
    log.info(json.dumps({"event": "batch_stored", "n": n, "skipped": skipped}))
    return n + skipped


def drain_labels(consumer: Consumer, conn: Any, batch_size: int = 2000, max_wait_s: float = 0.5) -> int:
    """Read the ingress log and store the chargeback reports in it (payments are skipped)."""
    reports: list[tuple[int, float]] = []
    seen = 0
    deadline = time.time() + max_wait_s
    while seen < batch_size and time.time() < deadline:
        m = consumer.poll(0.1)
        if m is None or m.error():
            continue
        seen += 1
        rec = _parse(m)
        if rec is not None and rec.get("kind") == "label":
            try:
                reports.append((int(rec["payment_id"]), float(rec["report_time"])))
            except (KeyError, TypeError, ValueError):
                log.warning("skipping malformed label report")
    if not seen:
        return 0
    if reports:
        db.upsert_chargebacks(conn, reports)
    consumer.commit(asynchronous=False)
    return seen


def run(broker: str, topics: Topics, group: str, stop_after_idle_s: float | None = None) -> None:
    conn = db.connect()
    db.init_schema(conn)
    consumer = make_consumer(broker, topics.decisions, group)
    label_consumer = make_consumer(broker, topics.events, f"{group}-labels")
    idle_since = time.time()
    try:
        while True:
            moved = drain(consumer, conn) + drain_labels(label_consumer, conn)
            if moved:
                idle_since = time.time()
            elif stop_after_idle_s is not None and time.time() - idle_since > stop_after_idle_s:
                return
    finally:
        consumer.close()
        label_consumer.close()
        conn.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--broker", default="localhost:9092")
    ap.add_argument("--prefix", default="fraud")
    ap.add_argument("--group", default=None)
    ap.add_argument("--stop-after-idle", type=float, default=None, help="seconds without data before exiting (tests)")
    a = ap.parse_args()
    wait_for_broker(a.broker)
    run(a.broker, Topics(a.prefix), a.group or f"{a.prefix}-sink", a.stop_after_idle)


if __name__ == "__main__":
    main()
