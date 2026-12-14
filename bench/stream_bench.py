"""Throughput and end-to-end latency of the stream processor, with exactly-once on and off.

throughput: the whole log is published first, then the processor starts; events per second is the number of
            payments divided by the time from the processor's start to the last decision becoming readable
            (read_committed, so it includes the transaction commit).
latency:    payments are published at a fixed rate; latency is the wall-clock time from the producer's timestamp
            on the payment to the moment a read_committed consumer receives its decision.
Scoring time alone (model call, no Kafka) is measured separately by `bench/scoring_bench.py`.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from confluent_kafka import Consumer, Producer

from fraudrt import features as F
from fraudrt.ingest import ensure_topics, jsonable, publish
from fraudrt.simulator import SimConfig, generate
from fraudrt.stream import Topics
from fraudrt.training import SplitSpec, build_frame, split, train_model

BROKER = "localhost:9092"


def spawn(prefix: str, model_dir: Path, state: Path, exactly_once: bool, commit: float) -> subprocess.Popen[bytes]:
    cmd = [
        sys.executable, "-m", "fraudrt.stream", "--broker", BROKER, "--model-dir", str(model_dir), "--prefix", prefix,
        "--state-dir", str(state), "--commit-interval", str(commit), "--metrics-port", "0",
    ]  # fmt: skip
    if not exactly_once:
        cmd.append("--at-least-once")
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def consumer(topic: str, group: str) -> Consumer:
    c = Consumer({"bootstrap.servers": BROKER, "group.id": group, "auto.offset.reset": "earliest",
                  "isolation.level": "read_committed", "enable.auto.commit": False})  # fmt: skip
    c.subscribe([topic])
    return c


def throughput(model_dir: Path, log: list[dict[str, Any]], exactly_once: bool, commit: float) -> dict[str, Any]:
    prefix = f"bt{uuid.uuid4().hex[:6]}"
    topics = Topics(prefix)
    ensure_topics(BROKER, topics)
    n_pay = sum(1 for r in log if r["kind"] == F.KIND_PAYMENT)
    publish(BROKER, topics, log)
    c = consumer(topics.decisions, f"{prefix}-bench")
    with tempfile.TemporaryDirectory() as state:
        t0 = time.time()
        proc = spawn(prefix, model_dir, Path(state), exactly_once, commit)
        got, last = 0, t0
        try:
            while got < n_pay and time.time() - t0 < 600:
                m = c.poll(0.5)
                if m is not None and not m.error():
                    got += 1
                    last = time.time()
        finally:
            proc.terminate()
            proc.wait(timeout=30)
            c.close()
    return {"exactly_once": exactly_once, "commit_interval_s": commit, "payments": n_pay, "received": got,
            "seconds": round(last - t0, 2), "events_per_second": round(got / (last - t0), 1)}  # fmt: skip


def latency(model_dir: Path, log: list[dict[str, Any]], rate: float, seconds: float, exactly_once: bool,
            commit: float) -> dict[str, Any]:  # fmt: skip
    prefix = f"bl{uuid.uuid4().hex[:6]}"
    topics = Topics(prefix)
    ensure_topics(BROKER, topics)
    warm = log[: len(log) // 2]  # build state first so the card histories are not empty
    publish(BROKER, topics, warm)
    c = consumer(topics.decisions, f"{prefix}-bench")
    sent: dict[int, float] = {}
    lat: list[float] = []
    with tempfile.TemporaryDirectory() as state:
        proc = spawn(prefix, model_dir, Path(state), exactly_once, commit)
        try:
            n_warm = sum(1 for r in warm if r["kind"] == F.KIND_PAYMENT)
            seen = 0
            end_warm = time.time() + 300
            while seen < n_warm and time.time() < end_warm:  # wait until the warm-up is processed
                m = c.poll(0.5)
                if m is not None and not m.error():
                    seen += 1
            p = Producer({"bootstrap.servers": BROKER, "linger.ms": 0})
            todo = [r for r in log[len(warm):] if r["kind"] == F.KIND_PAYMENT][: int(rate * seconds)]
            start = time.time()
            for i, rec in enumerate(todo):
                target = start + i / rate
                while time.time() < target:
                    now = time.time()
                    for m in c.consume(num_messages=500, timeout=0.001):
                        if not m.error():
                            d = json.loads(m.value())
                            if d["payment_id"] in sent:
                                lat.append(now - sent.pop(d["payment_id"]))
                sent[int(rec["payment_id"])] = time.time()
                p.produce(topics.events, key=str(rec["merchant_id"]), value=json.dumps(jsonable(rec)))
                p.poll(0)
            p.flush()
            drain_end = time.time() + 30
            while sent and time.time() < drain_end:
                now = time.time()
                for m in c.consume(num_messages=500, timeout=0.2):
                    if not m.error():
                        d = json.loads(m.value())
                        if d["payment_id"] in sent:
                            lat.append(now - sent.pop(d["payment_id"]))
        finally:
            proc.terminate()
            proc.wait(timeout=30)
            c.close()
    a = np.asarray(lat) * 1000.0
    pct = {f"p{q}_ms": round(float(np.percentile(a, q)), 1) for q in (50, 95, 99)} if len(a) else {}
    return {"exactly_once": exactly_once, "commit_interval_s": commit, "target_rate_per_s": rate, "sent": len(todo),
            "received": len(a), "max_ms": round(float(a.max()), 1) if len(a) else None, **pct}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--customers", type=int, default=1500)
    ap.add_argument("--days", type=int, default=40)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--rate", type=float, default=300.0)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--only", choices=["throughput", "latency"], default=None)
    a = ap.parse_args()
    cfg = SimConfig(seed=5, n_customers=a.customers, days=a.days)
    data = generate(cfg)
    spec = SplitSpec(a.days * 0.75, gap=7.0, calib_days=3.0, valid_days=3.0)
    model, _ = train_model(split(build_frame(data, spec), spec))
    model.version = "bench"
    log = F.build_log(data)
    out: dict[str, Any] = {
        "date": datetime.now(UTC).strftime("%Y-%m-%d"),
        "commit": subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip(),
        "hardware": f"{platform.processor() or platform.machine()}, {platform.platform()}, 4 vCPU, shared with Kafka",
        "note": "Synthetic data; broker, processor and load generator share one machine; one processor, one partition.",
        "throughput": [], "latency": [],
    }  # fmt: skip
    with tempfile.TemporaryDirectory() as tmp:
        model.save(Path(tmp) / "m")
        for eo, commit in ((True, 1.0), (True, 0.2), (False, 1.0)):
            if a.only == "latency":
                break
            out["throughput"].append(throughput(Path(tmp) / "m", log, eo, commit))
            print(out["throughput"][-1], flush=True)
        for eo, commit in ((True, 1.0), (True, 0.2), (False, 1.0)):
            if a.only == "throughput":
                break
            out["latency"].append(latency(Path(tmp) / "m", log, a.rate, a.seconds, eo, commit))
            print(out["latency"][-1], flush=True)
    a.out.mkdir(exist_ok=True)
    (a.out / f"bench_stream_{out['date']}{'_' + a.only if a.only else ''}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
