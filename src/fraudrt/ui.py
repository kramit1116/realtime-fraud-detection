"""Analyst UI: alert queue, alert page, feedback. Server-rendered; every action works without JavaScript."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import psycopg
from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from fraudrt import db

HERE = Path(__file__).parent
log = logging.getLogger("fraudrt.ui")
REQUESTS = Counter("ui_requests_total", "UI requests", ["route", "status"])
LATENCY = Histogram("ui_request_seconds", "UI request latency", ["route"])
FEEDBACK = Counter("ui_feedback_total", "Analyst labels written", ["verdict"])
NOTE_MAX = 500
PAGE = 25


def sim_time(t: float) -> str:
    """Simulated seconds as 'day N hh:mm' (the simulator starts at day 0)."""
    day, rest = divmod(int(t), 86400)
    return f"day {day} {rest // 3600:02d}:{rest % 3600 // 60:02d}"


def create_app(conninfo: str | None = None) -> FastAPI:
    app = FastAPI(title="Fraud analyst queue", docs_url=None, redoc_url=None)
    templates = Jinja2Templates(directory=str(HERE / "templates"))
    templates.env.filters["simtime"] = sim_time
    app.mount("/static", StaticFiles(directory=str(HERE / "static")), name="static")

    @contextmanager
    def conn() -> Iterator[psycopg.Connection[Any]]:
        c = db.connect(conninfo)
        try:
            yield c
        finally:
            c.close()

    @app.middleware("http")
    async def observe(request: Request, call_next: Any) -> Any:
        start = time.perf_counter()
        route = request.scope.get("route")
        resp = await call_next(request)
        name = getattr(request.scope.get("route", route), "path", request.url.path)
        LATENCY.labels(name).observe(time.perf_counter() - start)
        REQUESTS.labels(name, str(resp.status_code)).inc()
        log.info(json.dumps({"event": "request", "method": request.method, "route": name, "status": resp.status_code}))
        return resp

    @app.exception_handler(psycopg.Error)
    def database_error(request: Request, exc: psycopg.Error) -> Response:
        """Any page that needs the database shows a plain error with 503, not a bare 500."""
        log.warning(json.dumps({"event": "db_error", "path": request.url.path, "error": str(exc)[:200]}))
        return templates.TemplateResponse(
            request,
            "error.html",
            {"message": "The database is not reachable. Try again in a moment."},
            status_code=503,
        )

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        try:
            with conn() as c:
                c.execute("SELECT 1")
        except psycopg.Error as e:
            raise HTTPException(503, "database unavailable") from e
        return {"status": "ok"}

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/", response_class=HTMLResponse)
    def queue(request: Request, status: str = "open", min_score: float = 0.0, page: int = 1) -> Response:
        if status not in ("open", "reviewed", "all"):
            raise HTTPException(400, "status must be open, reviewed or all")
        page = max(page, 1)
        error = None
        rows: list[dict[str, Any]] = []
        try:
            with conn() as c:
                rows = db.alert_queue(c, status, min_score, PAGE + 1, (page - 1) * PAGE)
        except psycopg.Error:
            error = "The database is not reachable. Try again in a moment."
        more = len(rows) > PAGE
        return templates.TemplateResponse(
            request, "queue.html",
            {"rows": rows[:PAGE], "status": status, "min_score": min_score, "page": page, "more": more, "error": error},
        )  # fmt: skip

    @app.get("/alerts/{payment_id}", response_class=HTMLResponse)
    def alert_page(request: Request, payment_id: int, saved: str | None = None) -> Response:
        with conn() as c:
            alert = db.get_alert(c, payment_id)
            if alert is None or not alert["alert"]:
                raise HTTPException(404, "no such alert")
            history = db.card_history(c, alert["card_id"], alert["event_time"])
            labels = {r["source"]: r for r in db.labels_for(c, payment_id)}
            nxt = db.alert_queue(c, "open", 0.0, 2)
        next_id = next((r["payment_id"] for r in nxt if r["payment_id"] != payment_id), None)
        return templates.TemplateResponse(
            request, "alert.html",
            {"a": alert, "history": history, "labels": labels, "next_id": next_id, "saved": saved},
        )  # fmt: skip

    @app.post("/alerts/{payment_id}/feedback")
    def feedback(payment_id: int, verdict: str = Form(...), note: str = Form("")) -> RedirectResponse:
        if verdict not in ("fraud", "not_fraud"):
            raise HTTPException(400, "verdict must be fraud or not_fraud")
        if len(note) > NOTE_MAX:
            raise HTTPException(400, f"note is longer than {NOTE_MAX} characters")
        with conn() as c:
            alert = db.get_alert(c, payment_id)
            if alert is None or not alert["alert"]:
                raise HTTPException(404, "no such alert")
            db.record_label(c, payment_id, "analyst", verdict == "fraud", note.strip())
        FEEDBACK.labels(verdict).inc()
        log.info(json.dumps({"event": "feedback", "payment_id": payment_id, "verdict": verdict}))
        return RedirectResponse(f"/alerts/{payment_id}?saved={verdict}", status_code=303)

    return app


def main() -> None:
    import uvicorn

    uvicorn.run(create_app, factory=True, host="0.0.0.0", port=8000, log_level="warning")


if __name__ == "__main__":
    main()
