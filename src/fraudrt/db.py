"""Postgres storage for decisions, alerts and labels.

Every write is an upsert keyed on `payment_id`, so replaying a decision (after a crash or a rebalance) cannot
create a second row or a second alert.
"""

from __future__ import annotations

import os
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

DEFAULT_DSN = "postgresql://fraud:fraud@localhost:5432/fraud"

SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    payment_id    BIGINT PRIMARY KEY,
    card_id       BIGINT NOT NULL,
    merchant_id   BIGINT NOT NULL,
    event_time    DOUBLE PRECISION NOT NULL,
    arrival_time  DOUBLE PRECISION NOT NULL,
    amount        DOUBLE PRECISION NOT NULL,
    score         DOUBLE PRECISION NOT NULL,
    alert         BOOLEAN NOT NULL,
    late          BOOLEAN NOT NULL,
    model_version TEXT NOT NULL,
    threshold     DOUBLE PRECISION NOT NULL,
    features      JSONB NOT NULL,
    reasons       JSONB NOT NULL DEFAULT '[]',
    stored_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS decisions_alert_idx ON decisions (alert, (score * amount) DESC) WHERE alert;
CREATE INDEX IF NOT EXISTS decisions_card_idx ON decisions (card_id, event_time DESC);

-- One row per payment and source. 'analyst' comes from the review screen, 'chargeback' from the label stream.
CREATE TABLE IF NOT EXISTS labels (
    payment_id BIGINT NOT NULL,
    source     TEXT NOT NULL CHECK (source IN ('analyst', 'chargeback')),
    is_fraud   BOOLEAN NOT NULL,
    note       TEXT NOT NULL DEFAULT '',
    labelled_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (payment_id, source)
);
"""


def dsn() -> str:
    return os.environ.get("FRAUD_DSN", DEFAULT_DSN)


def connect(conninfo: str | None = None) -> psycopg.Connection[dict[str, Any]]:
    return psycopg.connect(conninfo or dsn(), row_factory=dict_row)  # type: ignore[arg-type]


def init_schema(conn: psycopg.Connection[Any]) -> None:
    conn.execute(SCHEMA)
    conn.commit()


UPSERT_DECISION = """
INSERT INTO decisions (payment_id, card_id, merchant_id, event_time, arrival_time, amount, score, alert, late,
                       model_version, threshold, features, reasons)
VALUES (%(payment_id)s, %(card_id)s, %(merchant_id)s, %(event_time)s, %(arrival_time)s, %(amount)s, %(score)s,
        %(alert)s, %(late)s, %(model_version)s, %(threshold)s, %(features)s, %(reasons)s)
ON CONFLICT (payment_id) DO UPDATE SET
    score = EXCLUDED.score, alert = EXCLUDED.alert, late = EXCLUDED.late, model_version = EXCLUDED.model_version,
    threshold = EXCLUDED.threshold, features = EXCLUDED.features, reasons = EXCLUDED.reasons
"""


def upsert_decisions(conn: psycopg.Connection[Any], decisions: list[dict[str, Any]]) -> int:
    """Store a batch in one transaction. Returns the batch size (rows touched, new or replayed)."""
    rows = [{**d, "features": Jsonb(d["features"]), "reasons": Jsonb(d.get("reasons", []))} for d in decisions]
    with conn.cursor() as cur:
        cur.executemany(UPSERT_DECISION, rows)
    conn.commit()
    return len(rows)


def record_label(conn: psycopg.Connection[Any], payment_id: int, source: str, is_fraud: bool, note: str = "") -> None:
    """The latest label of a given source wins; the other source is kept so the two can be compared."""
    conn.execute(
        """INSERT INTO labels (payment_id, source, is_fraud, note) VALUES (%s, %s, %s, %s)
           ON CONFLICT (payment_id, source) DO UPDATE SET
               is_fraud = EXCLUDED.is_fraud, note = EXCLUDED.note, labelled_at = now()""",
        (payment_id, source, is_fraud, note),
    )
    conn.commit()


QUEUE_SQL = """
SELECT d.payment_id, d.card_id, d.merchant_id, d.amount, d.score, d.score * d.amount AS expected_loss,
       d.event_time, d.late, d.reasons, a.is_fraud AS analyst_label
FROM decisions d
LEFT JOIN labels a ON a.payment_id = d.payment_id AND a.source = 'analyst'
WHERE d.alert
  AND (%(status)s = 'all'
       OR (%(status)s = 'open' AND a.payment_id IS NULL)
       OR (%(status)s = 'reviewed' AND a.payment_id IS NOT NULL))
  AND d.score >= %(min_score)s
ORDER BY d.score * d.amount DESC, d.payment_id
LIMIT %(limit)s OFFSET %(offset)s
"""


def alert_queue(
    conn: psycopg.Connection[Any], status: str = "open", min_score: float = 0.0, limit: int = 50, offset: int = 0
) -> list[dict[str, Any]]:
    if status not in ("open", "reviewed", "all"):
        raise ValueError(f"unknown status {status!r}")
    return conn.execute(
        QUEUE_SQL, {"status": status, "min_score": min_score, "limit": limit, "offset": offset}
    ).fetchall()


def get_alert(conn: psycopg.Connection[Any], payment_id: int) -> dict[str, Any] | None:
    return conn.execute("SELECT * FROM decisions WHERE payment_id = %s", (payment_id,)).fetchone()


def card_history(conn: psycopg.Connection[Any], card_id: int, before: float, limit: int = 10) -> list[dict[str, Any]]:
    return conn.execute(
        """SELECT payment_id, merchant_id, event_time, amount, score, alert
           FROM decisions WHERE card_id = %s AND event_time <= %s
           ORDER BY event_time DESC, payment_id DESC LIMIT %s""",
        (card_id, before, limit),
    ).fetchall()


def labels_for(conn: psycopg.Connection[Any], payment_id: int) -> list[dict[str, Any]]:
    return conn.execute("SELECT * FROM labels WHERE payment_id = %s ORDER BY source", (payment_id,)).fetchall()
