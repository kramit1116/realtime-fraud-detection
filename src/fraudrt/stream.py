"""The stream processor: ingress log -> merchant stage -> card stage -> score -> decisions.

Built on Quix Streams with exactly-once processing: state updates, output messages and input offsets are
committed in one Kafka transaction. The feature maths lives in `features.py` and is shared with offline training.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from prometheus_client import Counter, Histogram, start_http_server
from quixstreams import Application
from quixstreams.state.base import State

from fraudrt import features as F
from fraudrt import logs
from fraudrt.model import FraudModel, top_reasons

DECISIONS = Counter("fraud_decisions_total", "Payments scored", ["model_version"])
ALERTS = Counter("fraud_alerts_total", "Alerts raised", ["model_version"])
LATE = Counter("fraud_late_events_total", "Payments older than the grace period")
SCORE_SECONDS = Histogram(
    "fraud_score_seconds", "Time to turn a feature vector into a decision (model call and reasons)",
    buckets=(0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.5),
)  # fmt: skip


@dataclass(frozen=True)
class Topics:
    prefix: str = "fraud"

    @property
    def events(self) -> str:
        return f"{self.prefix}.events"

    @property
    def decisions(self) -> str:
        return f"{self.prefix}.decisions"

    @property
    def late(self) -> str:
        return f"{self.prefix}.late-events"


def clean(v: float) -> float | None:
    """JSON has no NaN; missing values travel as null and come back as NaN."""
    return None if isinstance(v, float) and math.isnan(v) else v


def decide(model: FraudModel, rec: dict[str, Any], feats: dict[str, float], late: bool) -> dict[str, Any]:
    """Turn a feature vector into the decision record that is published and stored."""
    t0 = time.perf_counter()
    score = model.score_row(feats)
    alert = score >= model.threshold
    out: dict[str, Any] = {
        "payment_id": rec["payment_id"], "card_id": rec["card_id"], "merchant_id": rec["merchant_id"],
        "event_time": rec["event_time"], "arrival_time": rec["arrival_time"], "amount": rec["amount"],
        "score": score, "alert": bool(alert), "late": late, "model_version": model.version,
        "threshold": model.threshold, "features": {k: clean(v) for k, v in feats.items()},
    }  # fmt: skip
    if alert:
        import pandas as pd

        row = pd.DataFrame([feats])
        out["reasons"] = top_reasons(model.contributions(row).iloc[0])
    SCORE_SECONDS.observe(time.perf_counter() - t0)
    DECISIONS.labels(model.version).inc()
    if alert:
        ALERTS.labels(model.version).inc()
    if late:
        LATE.inc()
    return out


def _make_router(model_dir: Path, release_state: Path | None) -> Any:
    from fraudrt.release import ReleaseState, Router

    if release_state is None:
        return Router(FraudModel.load(model_dir))
    if not release_state.exists():
        ReleaseState(str(model_dir), FraudModel.load(model_dir).version).save(release_state)
    return Router.from_state(release_state)


def build_app(
    broker: str,
    model_dir: Path,
    topics: Topics | None = None,
    group: str = "fraud-processor",
    state_dir: Path = Path("state"),
    exactly_once: bool = True,
    commit_interval: float = 1.0,
    grace: float = F.GRACE_S,
    release_state: Path | None = None,
) -> tuple[Application, Any]:
    topics = topics or Topics()
    app = Application(
        broker_address=broker,
        consumer_group=group,
        auto_offset_reset="earliest",
        commit_interval=commit_interval,
        state_dir=state_dir,
        processing_guarantee="exactly-once" if exactly_once else "at-least-once",
        loglevel="WARNING",
    )
    router = _make_router(model_dir, release_state)
    events = app.topic(topics.events, key_serializer="str", value_serializer="json")
    decisions = app.topic(topics.decisions, key_serializer="str", value_serializer="json")
    late_topic = app.topic(topics.late, key_serializer="str", value_serializer="json")

    def merchant_stage(rec: dict[str, Any], state: State[Any, Any]) -> dict[str, Any]:
        st = state.get("m", None) or F.new_merchant_state()
        if rec["kind"] == F.KIND_LABEL:
            F.merchant_label(st)
            state.set("m", st)
            return rec
        mfeats, mlate = F.merchant_step(st, rec, grace)
        state.set("m", st)
        return {**rec, "mfeats": mfeats, "mlate": mlate}

    def card_stage(rec: dict[str, Any], state: State[Any, Any]) -> dict[str, Any]:
        st = state.get("c", None) or F.new_card_state()
        feats, clate = F.card_step(st, rec, rec["mfeats"], grace)
        state.set("c", st)
        router.reload()  # picks up a promotion or rollback written by the release manager
        out: dict[str, Any] = router.route(rec, feats, clate or rec["mlate"])
        return out

    sdf = app.dataframe(events)
    sdf = sdf.apply(merchant_stage, stateful=True)
    sdf = sdf.filter(lambda r: r["kind"] == F.KIND_PAYMENT)
    sdf = sdf.group_by("card_id", name="by-card")
    sdf = sdf.apply(card_stage, stateful=True)
    sdf.to_topic(decisions, key=lambda d: str(d["payment_id"]))
    late_only = sdf.filter(lambda d: d["late"])
    late_only.to_topic(late_topic, key=lambda d: str(d["payment_id"]))
    return app, sdf


def run_processor(*args: Any, timeout: float = 0.0, **kwargs: Any) -> None:
    app, sdf = build_app(*args, **kwargs)
    app.run(sdf, timeout=timeout, collect=False) if timeout else app.run(sdf)


def wait_for_broker(broker: str, seconds: float = 30.0) -> bool:
    from confluent_kafka.admin import AdminClient

    end = time.time() + seconds
    while time.time() < end:
        try:
            AdminClient({"bootstrap.servers": broker}).list_topics(timeout=3)
            return True
        except Exception:
            time.sleep(1)
    return False


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Run the fraud stream processor until stopped.")
    ap.add_argument("--broker", default="localhost:9092")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--prefix", default="fraud")
    ap.add_argument("--group", default=None)
    ap.add_argument("--state-dir", type=Path, default=Path("state"))
    ap.add_argument("--at-least-once", action="store_true", help="comparison mode for the throughput benchmark")
    ap.add_argument("--commit-interval", type=float, default=1.0)
    ap.add_argument("--release-state", type=Path, default=None, help="JSON file written by the release manager")
    ap.add_argument("--metrics-port", type=int, default=9101, help="Prometheus metrics; 0 turns them off")
    a = ap.parse_args()
    logs.setup()
    if a.metrics_port:
        start_http_server(a.metrics_port)
    wait_for_broker(a.broker)
    run_processor(
        a.broker, a.model_dir, Topics(a.prefix), group=a.group or f"{a.prefix}-processor", state_dir=a.state_dir,
        exactly_once=not a.at_least_once, commit_interval=a.commit_interval, release_state=a.release_state,
    )  # fmt: skip


if __name__ == "__main__":
    main()
