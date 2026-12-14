"""Postgres storage tests. Skipped when no Postgres answers at FRAUD_DSN (default localhost)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import psycopg
import pytest

from fraudrt import db

pytestmark = pytest.mark.integration


@pytest.fixture()
def conn() -> Iterator[psycopg.Connection[Any]]:
    try:
        c = db.connect()
    except psycopg.OperationalError:
        pytest.skip("no Postgres")
    c.execute("DROP TABLE IF EXISTS labels, decisions, release_audit")
    db.init_schema(c)
    yield c
    c.close()


def dec(pid: int, score: float = 0.9, amount: float = 100.0, alert: bool = True, **kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "payment_id": pid, "card_id": 1, "merchant_id": 2, "event_time": float(pid), "arrival_time": float(pid),
        "amount": amount, "score": score, "alert": alert, "late": False, "model_version": "v1", "threshold": 0.5,
        "features": {"amount": amount, "c_speed_kmh": None}, "reasons": ["unusually large amount"],
    }  # fmt: skip
    return {**base, **kw}


def test_replay_does_not_duplicate(conn: psycopg.Connection[Any]) -> None:
    batch = [dec(1), dec(2), dec(3, alert=False, score=0.1)]
    db.upsert_decisions(conn, batch)
    db.upsert_decisions(conn, batch)
    assert conn.execute("SELECT count(*) AS n FROM decisions").fetchone()["n"] == 3  # type: ignore[index]
    assert len(db.alert_queue(conn)) == 2


def test_queue_sorted_by_expected_loss(conn: psycopg.Connection[Any]) -> None:
    db.upsert_decisions(conn, [dec(1, 0.9, 100), dec(2, 0.6, 1000), dec(3, 0.99, 10)])
    assert [r["payment_id"] for r in db.alert_queue(conn)] == [2, 1, 3]
    assert [r["payment_id"] for r in db.alert_queue(conn, min_score=0.8)] == [1, 3]


def test_feedback_moves_alert_out_of_open_queue_and_keeps_chargebacks_apart(conn: psycopg.Connection[Any]) -> None:
    db.upsert_decisions(conn, [dec(1), dec(2)])
    db.record_label(conn, 1, "analyst", True, "looks stolen")
    assert [r["payment_id"] for r in db.alert_queue(conn, "open")] == [2]
    assert [r["payment_id"] for r in db.alert_queue(conn, "reviewed")] == [1]
    assert len(db.alert_queue(conn, "all")) == 2
    db.record_label(conn, 1, "chargeback", False)
    sources = {r["source"]: r["is_fraud"] for r in db.labels_for(conn, 1)}
    assert sources == {"analyst": True, "chargeback": False}
    db.record_label(conn, 1, "analyst", False, "changed my mind")
    assert {r["source"]: r["is_fraud"] for r in db.labels_for(conn, 1)}["analyst"] is False


def test_card_history_is_newest_first_and_stops_at_the_alert(conn: psycopg.Connection[Any]) -> None:
    db.upsert_decisions(conn, [dec(i) for i in range(1, 6)])
    assert [r["payment_id"] for r in db.card_history(conn, 1, before=4.0, limit=3)] == [4, 3, 2]


def test_unknown_status_is_rejected(conn: psycopg.Connection[Any]) -> None:
    with pytest.raises(ValueError):
        db.alert_queue(conn, "bogus")


def test_chargebacks_are_idempotent_and_filtered_by_report_time(conn: psycopg.Connection[Any]) -> None:
    db.upsert_chargebacks(conn, [(1, 100.0), (2, 500.0)])
    db.upsert_chargebacks(conn, [(1, 100.0), (2, 500.0)])
    assert db.chargeback_ids(conn) == {1, 2}
    assert db.chargeback_ids(conn, known_at=200.0) == {1}
    assert conn.execute("SELECT count(*) AS n FROM labels").fetchone()["n"] == 2  # type: ignore[index]


def test_decisions_between_is_half_open(conn: psycopg.Connection[Any]) -> None:
    db.upsert_decisions(conn, [dec(5), dec(6), dec(7)])
    assert [r["payment_id"] for r in db.decisions_between(conn, 5.0, 7.0)] == [5, 6]


def test_release_columns_and_audit_trail_roundtrip(conn: psycopg.Connection[Any]) -> None:
    extra = {"cohort": "canary", "score_ms": 1.5, "error": False, "shadow_version": "v3", "shadow_score": 0.2}
    db.upsert_decisions(conn, [dec(1, **extra)])
    row = db.get_alert(conn, 1)
    assert row is not None and row["cohort"] == "canary" and row["shadow_version"] == "v3"
    db.record_audit(conn, 10.0, "rollback", {"version": "v3", "reasons": ["alert rate"]})
    assert db.audit_trail(conn)[0]["detail"]["reasons"] == ["alert rate"]
    db.init_schema(conn)  # running the schema again on an existing database changes nothing
