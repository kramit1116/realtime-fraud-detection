"""Scoring time alone: feature dict to decision (model call, and reasons for alerts), no Kafka.

The p99 of this is the floor under any end-to-end latency figure.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from fraudrt.features import FEATURE_NAMES
from fraudrt.scoring import decide
from fraudrt.simulator import SimConfig, generate
from fraudrt.training import SplitSpec, build_frame, split, train_model


def pct(a: np.ndarray) -> dict[str, float]:
    return {f"p{q}_ms": round(float(np.percentile(a, q)), 3) for q in (50, 95, 99)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--n", type=int, default=5000)
    a = ap.parse_args()
    data = generate(SimConfig(seed=5, n_customers=1500, days=40))
    spec = SplitSpec(30.0, gap=7.0, calib_days=3.0, valid_days=3.0)
    df = build_frame(data, spec)
    model, _ = train_model(split(df, spec))
    rows = df[FEATURE_NAMES].sample(a.n, random_state=0).to_dict("records")
    feats = [{str(k): float(v) for k, v in r.items()} for r in rows]
    rec = {"payment_id": 1, "card_id": 1, "merchant_id": 1, "event_time": 0.0, "arrival_time": 0.0, "amount": 1.0}
    for f in feats[:200]:  # warm-up
        decide(model, rec, f, False)
    all_t, alert_t, quiet_t = [], [], []
    for f in feats:
        t0 = time.perf_counter()
        out = decide(model, rec, f, False)
        dt = (time.perf_counter() - t0) * 1000.0
        all_t.append(dt)
        (alert_t if out["alert"] else quiet_t).append(dt)
    res = {
        "date": datetime.now(UTC).strftime("%Y-%m-%d"),
        "commit": subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip(),
        "hardware": f"{platform.processor() or platform.machine()}, {platform.platform()}",
        "n": a.n, "all": pct(np.asarray(all_t)), "alerts_with_reasons": {"n": len(alert_t), **pct(np.asarray(alert_t))},
        "no_alert": {"n": len(quiet_t), **pct(np.asarray(quiet_t))},
        "note": "In-process, single thread, one payment at a time: LightGBM predict and calibration, plus "
        "per-feature contributions for alerts.",
    }  # fmt: skip
    a.out.mkdir(exist_ok=True)
    (a.out / f"bench_scoring_{res['date']}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
