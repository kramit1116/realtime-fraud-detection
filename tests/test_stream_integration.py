"""Needs a Kafka broker on localhost:9092 (docker compose up kafka). Skipped when there is none."""

import shutil
import signal
import time
import uuid

import numpy as np
import pandas as pd
import pytest
from tests.kafka_helpers import BROKER, broker_up, read_topic, start_processor

from fraudrt import features as F
from fraudrt.ingest import ensure_topics, publish
from fraudrt.model import FraudModel
from fraudrt.simulator import SimConfig, generate
from fraudrt.stream import Topics
from fraudrt.training import SplitSpec, build_frame, split, train_model

pytestmark = pytest.mark.integration
if not broker_up():
    pytest.skip("no Kafka broker on localhost:9092", allow_module_level=True)


def _train(cfg: SimConfig, tmp_path) -> FraudModel:
    spec = SplitSpec(label_cut=cfg.days * 0.75, gap=10.0, calib_days=4.0, valid_days=4.0)
    data = generate(cfg)
    model, _ = train_model(split(build_frame(data, spec), spec))
    model.version = "test-1"
    model.save(tmp_path / "model")
    return model


def _compare_with_offline(decisions, data, model):
    """Every decision's features and score must equal the offline replay of the same log."""
    off = F.replay(data)
    got = pd.DataFrame(
        {d["payment_id"]: {k: (np.nan if v is None else v) for k, v in d["features"].items()} for d in decisions}
    ).T
    got = got.sort_index()
    ref = off.loc[got.index, F.FEATURE_NAMES]
    np.testing.assert_allclose(
        got[F.FEATURE_NAMES].to_numpy(float), ref.to_numpy(float), rtol=1e-9, atol=1e-9, equal_nan=True
    )
    scores = pd.Series({d["payment_id"]: d["score"] for d in decisions}).sort_index()
    np.testing.assert_allclose(scores.to_numpy(), model.predict_proba(off.loc[scores.index]), rtol=1e-9, atol=1e-12)
    late = pd.Series({d["payment_id"]: d["late"] for d in decisions}).sort_index()
    assert (late.to_numpy() == off.loc[late.index, "late"].to_numpy()).all()


def test_online_features_equal_offline_on_100k_events(tmp_path):
    cfg = SimConfig(seed=21, n_customers=1500, days=60)
    data = generate(cfg)
    assert len(data.payments) >= 100_000
    model = _train(cfg, tmp_path)
    prefix = f"eq{uuid.uuid4().hex[:6]}"
    topics = Topics(prefix)
    ensure_topics(BROKER, topics)
    publish(BROKER, topics, F.build_log(data))
    proc = start_processor(prefix, tmp_path / "model", tmp_path / "state", tmp_path / "proc.log")
    try:
        dec = read_topic(topics.decisions, f"{prefix}-chk", expect=len(data.payments), timeout=600)
    finally:
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=60)
    assert len(dec) == len(data.payments)
    assert len({d["payment_id"] for d in dec}) == len(dec)
    _compare_with_offline(dec, data, model)
    late = read_topic(topics.late, f"{prefix}-late")
    assert len(late) == int(F.replay(data)["late"].sum()) > 0


def test_crash_and_restart_gives_exactly_one_decision_per_payment(tmp_path):
    cfg = SimConfig(seed=22, n_customers=500, days=40)
    data = generate(cfg)
    model = _train(cfg, tmp_path)
    prefix = f"cr{uuid.uuid4().hex[:6]}"
    topics = Topics(prefix)
    ensure_topics(BROKER, topics)
    log = F.build_log(data)
    n_pay = len(data.payments)
    rng = np.random.default_rng(5)
    publish(BROKER, topics, log)
    state = tmp_path / "state"
    for i in range(4):  # kill the processor hard at random moments while it is working
        proc = start_processor(prefix, tmp_path / "model", state, tmp_path / "proc.log")
        time.sleep(float(rng.uniform(4, 9)))
        proc.kill()
        proc.wait()
        if i == 2:
            shutil.rmtree(state, ignore_errors=True)  # lose local state: recover from the changelog topics
    proc = start_processor(prefix, tmp_path / "model", state, tmp_path / "proc.log")
    try:
        dec = read_topic(topics.decisions, f"{prefix}-chk", expect=n_pay, timeout=300)
        time.sleep(3)
        dec = read_topic(topics.decisions, f"{prefix}-chk2")  # re-read: nothing extra may have appeared
    finally:
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=60)
    ids = [d["payment_id"] for d in dec]
    assert len(ids) == n_pay and len(set(ids)) == n_pay  # (a) exactly one decision per payment
    alerts = [d["payment_id"] for d in dec if d["alert"]]
    assert len(alerts) == len(set(alerts)) > 0  # (b) no alert duplicated
    _compare_with_offline(dec, data, model)  # (c) same features and scores as an uninterrupted offline run
