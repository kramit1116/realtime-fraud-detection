"""The monitor service: reads decisions and chargebacks from Postgres, publishes drift and matured-label metrics.

"Now" is the newest arrival time in the decisions table (simulated seconds), so the same code works while the
simulator runs accelerated and when replaying a finished run.
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

import pandas as pd
import psycopg
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY, CollectorRegistry, Counter, Gauge, generate_latest

from fraudrt import db, logs
from fraudrt import monitoring as mon
from fraudrt.simulator import DAY, SimConfig
from fraudrt.training import ALERT_BUDGET_RATE

log = logging.getLogger("fraudrt.monitor")


class Gauges:
    def __init__(self, registry: CollectorRegistry = REGISTRY) -> None:
        self.registry = registry

        def g(name: str, doc: str, *labels: str) -> Gauge:
            return Gauge(name, doc, list(labels), registry=registry)

        self.psi = g("fraud_feature_psi", "PSI of a feature against the training reference", "feature")
        self.max_psi = g("fraud_max_psi", "Largest feature PSI (history features excluded)")
        self.score_psi = g("fraud_score_psi", "PSI of the score distribution")
        self.alert_rate = g("fraud_alert_rate", "Share of payments alerted in the window")
        self.ref_alert_rate = g("fraud_reference_alert_rate", "Alert rate on the reference period")
        self.recall = g("fraud_matured_recall_at_threshold", "Recall of alerts on matured payments")
        self.pr_auc = g("fraud_matured_pr_auc", "PR-AUC on matured payments")
        self.completeness = g("fraud_label_completeness", "Expected share of final labels known")
        self.sim_time = g("fraud_monitor_sim_time_seconds", "Newest decision arrival time")
        self.last_run = g("fraud_monitor_last_run_timestamp", "Wall-clock time of the last monitor pass")
        self.errors = Counter("fraud_monitor_errors_total", "Monitor passes that failed", ["kind"], registry=registry)


class Monitor:
    def __init__(self, ref: mon.Reference, cfg: SimConfig, window_s: float = DAY, maturity_days: float = 7.0,
                 gauges: Gauges | None = None, conninfo: str | None = None) -> None:  # fmt: skip
        self.ref, self.cfg, self.window_s, self.maturity_days = ref, cfg, window_s, maturity_days
        self.g = gauges or Gauges()
        self.conninfo = conninfo
        self.last: dict[str, Any] | None = None
        self.last_ok = 0.0

    def step(self, conn: psycopg.Connection[Any]) -> dict[str, Any] | None:
        newest = conn.execute("SELECT max(arrival_time) AS t FROM decisions").fetchone()
        if newest is None or newest["t"] is None:
            return None
        now = float(newest["t"])
        rows = db.decisions_between(conn, now - self.window_s, now + 1.0)
        window = _frame(rows)
        report = mon.drift_report(self.ref, window)
        # payments that have just become mature: one window's worth, ending `maturity_days` ago
        edge = now - self.maturity_days * DAY
        old = _frame(db.decisions_between(conn, edge - self.window_s, edge + 1.0))
        matured = mon.matured_metrics(old, db.chargeback_ids(conn, now), now, self.cfg, self.maturity_days,
                                      ALERT_BUDGET_RATE)  # fmt: skip
        self._publish(report, matured, now)
        self.last = {"sim_time": now, "drift": report, "matured": matured}
        self.last_ok = time.time()
        log.info(json.dumps({
            "event": "monitor_pass", "sim_time": now, "max_psi": report["max_psi"],
            "alert_rate": report["alert_rate"], "recall": matured["recall_at_threshold"],
        }))  # fmt: skip
        return self.last

    def _publish(self, report: dict[str, Any], matured: dict[str, Any], now: float) -> None:
        for name, v in report["psi"].items():
            self.g.psi.labels(name).set(v)
        self.g.max_psi.set(report["max_psi"])
        self.g.score_psi.set(report["score_psi"])
        self.g.alert_rate.set(report["alert_rate"])
        self.g.ref_alert_rate.set(self.ref.alert_rate)
        self.g.recall.set(matured["recall_at_threshold"])
        self.g.pr_auc.set(matured["pr_auc"])
        self.g.completeness.set(matured["label_completeness"])
        self.g.sim_time.set(now)
        self.g.last_run.set(time.time())


def _frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    from fraudrt.features import FEATURE_NAMES

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["payment_id", "arrival_time", "score", "alert", *FEATURE_NAMES])
    feats = pd.DataFrame([r or {} for r in df["features"]], columns=FEATURE_NAMES).astype("float64")
    return pd.concat([df[["payment_id", "arrival_time", "score", "alert"]].reset_index(drop=True), feats], axis=1)


def create_app(monitor: Monitor, stale_after_s: float = 120.0) -> FastAPI:
    app = FastAPI(title="Fraud monitor", docs_url=None, redoc_url=None)

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        if monitor.last_ok == 0.0:
            raise HTTPException(503, "no pass has finished yet")
        age = time.time() - monitor.last_ok
        if age > stale_after_s:
            raise HTTPException(503, f"last pass finished {age:.0f}s ago")
        return {"status": "ok", "seconds_since_last_pass": round(age, 1)}

    @app.get("/report")
    def report() -> dict[str, Any]:
        return monitor.last or {}

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(monitor.g.registry), media_type=CONTENT_TYPE_LATEST)

    return app


def loop(monitor: Monitor, every_s: float, stop: threading.Event) -> None:
    while not stop.is_set():
        try:
            with db.connect(monitor.conninfo) as conn:
                monitor.step(conn)
        except psycopg.Error as e:
            monitor.g.errors.labels("database").inc()
            log.warning(json.dumps({"event": "monitor_db_error", "error": str(e)}))
        except Exception:  # a bug or bad data in one pass must not end the thread: log it, count it, go on
            monitor.g.errors.labels("pass").inc()
            log.exception("monitor pass failed")
        stop.wait(every_s)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--port", type=int, default=9102)
    ap.add_argument("--every", type=float, default=15.0, help="seconds between passes")
    ap.add_argument("--maturity-days", type=float, default=7.0)
    ap.add_argument("--seed-config-days", type=int, default=60)
    a = ap.parse_args()
    logs.setup()
    ref = mon.Reference.load(a.reference)
    monitor = Monitor(ref, SimConfig(days=a.seed_config_days), maturity_days=a.maturity_days)
    stop = threading.Event()
    threading.Thread(target=loop, args=(monitor, a.every, stop), daemon=True).start()
    uvicorn.run(create_app(monitor), host="0.0.0.0", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
