"""The analyst UI against a real Postgres (skipped when none answers)."""

from __future__ import annotations

from collections.abc import Iterator

import psycopg
import pytest
from fastapi.testclient import TestClient

from fraudrt import db
from fraudrt.ui import create_app, sim_time
from tests.test_db import dec

pytestmark = pytest.mark.integration


@pytest.fixture()
def client() -> Iterator[TestClient]:
    try:
        c = db.connect()
    except psycopg.OperationalError:
        pytest.skip("no Postgres")
    c.execute("DROP TABLE IF EXISTS labels, decisions")
    db.init_schema(c)
    db.upsert_decisions(c, [dec(1, 0.9, 100), dec(2, 0.6, 1000), dec(3, 0.2, 50, alert=False, reasons=[])])
    c.close()
    yield TestClient(create_app())


def test_queue_lists_alerts_by_expected_loss(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200
    assert r.text.index("#2") < r.text.index("#1")
    assert "#3" not in r.text  # not an alert


def test_feedback_roundtrip(client: TestClient) -> None:
    r = client.post(
        "/alerts/2/feedback", data={"verdict": "fraud", "note": "card reported stolen"}, follow_redirects=False
    )
    assert r.status_code == 303
    page = client.get(r.headers["location"])
    assert "Saved: marked fraud" in page.text and "card reported stolen" in page.text
    assert "#2" not in client.get("/?status=open").text
    assert "#2" in client.get("/?status=reviewed").text


def test_bad_input_is_rejected(client: TestClient) -> None:
    assert client.post("/alerts/1/feedback", data={"verdict": "maybe"}).status_code == 400
    assert client.post("/alerts/1/feedback", data={"verdict": "fraud", "note": "x" * 501}).status_code == 400
    assert client.post("/alerts/3/feedback", data={"verdict": "fraud"}).status_code == 404  # not an alert
    assert client.get("/alerts/999").status_code == 404
    assert client.get("/?status=bogus").status_code == 400


def test_note_is_escaped(client: TestClient) -> None:
    client.post("/alerts/1/feedback", data={"verdict": "not_fraud", "note": "<script>alert(1)</script>"})
    assert "<script>alert(1)</script>" not in client.get("/alerts/1").text


def test_empty_state_and_health(client: TestClient) -> None:
    assert "No alerts here" in client.get("/?min_score=0.99").text
    assert client.get("/healthz").json() == {"status": "ok"}
    assert "ui_requests_total" in client.get("/metrics").text


def test_database_down_shows_an_error_not_a_crash() -> None:
    c = TestClient(create_app("postgresql://fraud:fraud@localhost:1/none?connect_timeout=1"))
    r = c.get("/")
    assert r.status_code == 200 and "not reachable" in r.text
    assert c.get("/healthz").status_code == 503


def test_sim_time() -> None:
    assert sim_time(86400 * 3 + 3600 * 5 + 60 * 7) == "day 3 05:07"


def test_alert_page_and_feedback_show_a_503_page_when_the_database_is_down() -> None:
    """Finding 8 of review 1: no bare 500."""
    c = TestClient(
        create_app("postgresql://fraud:fraud@localhost:1/none?connect_timeout=1"), raise_server_exceptions=False
    )
    r = c.get("/alerts/1")
    assert r.status_code == 503 and "not reachable" in r.text and "Traceback" not in r.text
    r = c.post("/alerts/1/feedback", data={"verdict": "fraud", "note": ""}, follow_redirects=False)
    assert r.status_code == 503 and "not reachable" in r.text
