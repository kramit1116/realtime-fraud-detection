"""Fill Postgres with decisions from a small simulated run, scored offline, so the UI has data to show.

This uses the same feature code and `decide` as the stream processor, but needs no Kafka. It is for the UI demo and
the browser tests; the streaming path is covered by the Kafka integration tests.
"""

from __future__ import annotations

import argparse
from typing import Any

from fraudrt import db
from fraudrt import features as F
from fraudrt.scoring import decide
from fraudrt.simulator import SimConfig, generate
from fraudrt.training import SplitSpec, build_frame, split, train_model


def demo_decisions(seed: int = 7, customers: int = 600, days: int = 30, last_days: float = 3.0) -> list[dict[str, Any]]:
    cfg = SimConfig(seed=seed, n_customers=customers, days=days)
    data = generate(cfg)
    spec = SplitSpec(label_cut=days * 0.7, gap=5.0, calib_days=3.0, valid_days=3.0)
    model, _ = train_model(split(build_frame(data, spec), spec))
    model.version = f"demo-seed{seed}"
    eng = F.FeatureEngine()
    out: list[dict[str, Any]] = []
    t0 = days * 86400.0 - last_days * 86400.0
    for rec in F.build_log(data):
        res = eng.process(rec)
        if res is not None and float(rec["event_time"]) >= t0:
            out.append(decide(model, rec, res[0], res[1]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    decisions = demo_decisions(a.seed)
    conn = db.connect()
    db.init_schema(conn)
    db.upsert_decisions(conn, decisions)
    print(f"{len(decisions)} decisions, {sum(d['alert'] for d in decisions)} alerts stored")


if __name__ == "__main__":
    main()
