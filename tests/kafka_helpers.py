"""Helpers for the Kafka integration tests."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from confluent_kafka import Consumer

BROKER = "localhost:9092"


def broker_up() -> bool:
    from fraudrt.stream import wait_for_broker

    return wait_for_broker(BROKER, 3)


def read_topic(
    topic: str, group: str, idle_s: int = 3, expect: int | None = None, timeout: float = 180
) -> list[dict[str, Any]]:
    """Read everything committed to `topic` (read_committed hides aborted transactions)."""
    c = Consumer({"bootstrap.servers": BROKER, "group.id": group, "auto.offset.reset": "earliest",
                  "isolation.level": "read_committed", "enable.auto.commit": False})  # fmt: skip
    c.subscribe([topic])
    out: list[dict[str, Any]] = []
    idle, end = 0, time.time() + timeout
    while time.time() < end:
        m = c.poll(1.0)
        if m is None or m.error():
            idle += 1
            if expect is None and idle >= idle_s:
                break
            continue
        idle = 0
        out.append(json.loads(m.value()))
        if expect is not None and len(out) >= expect:
            break
    c.close()
    return out


def start_processor(
    prefix: str, model_dir: Path, state_dir: Path, log: Path, commit_interval: float = 0.5
) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [sys.executable, "-m", "fraudrt.stream", "--broker", BROKER, "--model-dir", str(model_dir), "--prefix", prefix,
         "--state-dir", str(state_dir), "--commit-interval", str(commit_interval)],
        stdout=open(log, "ab"), stderr=subprocess.STDOUT,
    )  # fmt: skip
