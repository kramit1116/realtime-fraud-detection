"""The monitor service on a real Postgres: one pass publishes gauges, health goes stale, /report works."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import psycopg
import pytest
from fastapi.testclient import TestClient
from prometheus_client import CollectorRegistry

from fraudrt import db
from fraudrt import monitoring as mon
from fraudrt.features import FEATURE_NAMES
from fraudrt.monitor import Gauges, Monitor, create_app
from fraudrt.simulator import DAY, SimConfig

pytestmark = pytest.mark.integration


@pytest.fixture()
def conn() -> Iterator[psycopg.Connection[Any]]:
    try:
        c = db.connect()
    except psycopg.OperationalError:
        pytest.skip("no Postgres")
    c.execute("DROP TABLE IF EXISTS labels, decisions")
    db.init_schema(c)
    yield c
    c.close()


def make_ref() -> mon.Reference:
    import pandas as pd

    rng = np.random.default_rng(0)
    df = pd.DataFrame({c: rng.normal(size=3000) for c in FEATURE_NAMES})
    df["score"] = rng.beta(1, 30, 3000)
    return mon.build_reference(df, alert_rate=0.01)


def decisions(n: int, t0: float, rng: np.random.Generator) -> list[dict[str, Any]]:
    out = []
    for i in range(n):
        score = float(rng.beta(1, 30))
        out.append({
            "payment_id": int(t0) * 1000 + i, "card_id": i % 50, "merchant_id": 1, "event_time": t0 + i,
            "arrival_time": t0 + i, "amount": 20.0, "score": score, "alert": score > 0.1, "late": False,
            "model_version": "v1", "threshold": 0.1, "reasons": [],
            "features": {c: float(rng.normal()) for c in FEATURE_NAMES} | {"c_speed_kmh": None},
        })  # fmt: skip
    return out


def test_pass_publishes_drift_and_label_metrics(conn: psycopg.Connection[Any]) -> None:
    rng = np.random.default_rng(1)
    rows = decisions(800, 1.5 * DAY, rng) + decisions(800, 9 * DAY, rng)
    db.upsert_decisions(conn, rows)
    fraud = [r["payment_id"] for r in rows[:800]][:20]
    db.upsert_chargebacks(conn, [(p, 2 * DAY) for p in fraud])
    registry = CollectorRegistry()
    m = Monitor(make_ref(), SimConfig(), window_s=DAY, maturity_days=7.0, gauges=Gauges(registry))
    out = m.step(conn)
    assert out is not None and out["drift"]["n"] == 800  # only the last day is the drift window
    assert out["matured"]["n"] == 800 and out["matured"]["positives"] == 20  # the older batch has just become mature
    assert registry.get_sample_value("fraud_alert_rate") == pytest.approx(out["drift"]["alert_rate"])
    assert registry.get_sample_value("fraud_feature_psi", {"feature": "amount"}) is not None
    assert registry.get_sample_value("fraud_reference_alert_rate") == 0.01


def test_empty_database_gives_no_report_and_unhealthy_status(conn: psycopg.Connection[Any]) -> None:
    m = Monitor(make_ref(), SimConfig(), gauges=Gauges(CollectorRegistry()))
    assert m.step(conn) is None
    client = TestClient(create_app(m))
    assert client.get("/healthz").status_code == 503
    assert client.get("/report").json() == {}


def test_health_turns_ok_after_a_pass_and_stale_after_a_gap(conn: psycopg.Connection[Any]) -> None:
    db.upsert_decisions(conn, decisions(300, 0.0, np.random.default_rng(2)))
    m = Monitor(make_ref(), SimConfig(), gauges=Gauges(CollectorRegistry()))
    m.step(conn)
    client = TestClient(create_app(m, stale_after_s=60.0))
    assert client.get("/healthz").json()["status"] == "ok"
    m.last_ok -= 3600
    assert client.get("/healthz").status_code == 503
    assert "fraud_max_psi" in client.get("/metrics").text


def test_monitor_thread_survives_an_error_that_is_not_a_database_error(caplog) -> None:
    """Finding 7 of review 1: log the cause with a traceback, count it, and keep looping."""
    import threading

    from prometheus_client import CollectorRegistry

    from fraudrt import monitor as M

    class Broken(M.Monitor):
        calls = 0

        def step(self, conn):  # type: ignore[no-untyped-def]
            Broken.calls += 1
            raise ValueError("bad data in the window")

    class FakeConn:
        def __enter__(self):  # type: ignore[no-untyped-def]
            return self

        def __exit__(self, *a):  # type: ignore[no-untyped-def]
            return False

    m = Broken.__new__(Broken)
    m.g = M.Gauges(CollectorRegistry())
    m.conninfo = None
    stop = threading.Event()
    real = M.db.connect
    M.db.connect = lambda *_a, **_k: FakeConn()  # type: ignore[assignment]
    try:
        t = threading.Thread(target=M.loop, args=(m, 0.01, stop), daemon=True)
        t.start()
        for _ in range(100):
            if Broken.calls >= 3:
                break
            stop.wait(0.02)
        stop.set()
        t.join(2)
    finally:
        M.db.connect = real  # type: ignore[assignment]
    assert Broken.calls >= 3 and not t.is_alive()  # it kept looping after the error, and stopped on request
    assert m.g.errors.labels("pass")._value.get() >= 3
    assert any("bad data in the window" in r.getMessage() or r.exc_info for r in caplog.records)
