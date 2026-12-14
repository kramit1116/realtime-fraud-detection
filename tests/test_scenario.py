"""The scenario end to end on a small world: detection, retrain, release, and two automatic rollbacks."""

from __future__ import annotations

from pathlib import Path

import pytest

from fraudrt.scenario import Plan, run


@pytest.fixture(scope="module")
def result(tmp_path_factory: pytest.TempPathFactory) -> dict:  # type: ignore[type-arg]
    plan = Plan(customers=2000, days=70, change_day=26, first_day=21, champion_cut=24.0, retrain_wait_days=8)
    return run(plan, Path(tmp_path_factory.mktemp("scn")))


def actions(res: dict) -> list[tuple[str, str]]:  # type: ignore[type-arg]
    return [(a["action"], a.get("version", "")) for a in res["audit"]]


def test_change_is_detected_within_days_and_before_any_labels_could_show_it(result: dict) -> None:  # type: ignore[type-arg]
    assert result["trigger_day"] is not None
    assert 0 <= result["detection_delay_days"] <= 5
    trig = next(a for a in result["audit"] if a["action"] == "retrain_triggered")
    assert trig["reason"] in ("alert_rate_low", "feature_drift")  # chargebacks for the new fraud had not matured


def test_retrained_model_goes_shadow_then_canary_then_champion(result: dict) -> None:  # type: ignore[type-arg]
    seq = [x for x in actions(result) if x[1] == "v2"]
    assert [a for a, _ in seq] == ["retrain_done", "start_shadow", "start_canary", "promote"]
    assert result["timeline"][-1]["champion"] in ("v2",)


def test_promotion_cuts_the_loss(result: dict) -> None:  # type: ignore[type-arg]
    # measured 156k against 280k; most of the loss is in the 16 days before the new model could be promoted
    assert result["actual_loss_since_change"]["loss"] < 0.7 * result["loss_if_never_retrained"]["loss"]


def test_alert_everything_model_is_rolled_back_in_shadow_with_no_exposure(result: dict) -> None:  # type: ignore[type-arg]
    rb = next(a for a in result["audit"] if a["action"] == "rollback" and "flood" in a["version"])
    assert "alert rate" in rb["reasons"][0] and rb["reasons"][0].startswith("shadow")
    assert not any(a["action"] == "start_canary" and "flood" in a["version"] for a in result["audit"])


def test_slow_model_is_rolled_back_in_canary_after_at_most_one_day(result: dict) -> None:  # type: ignore[type-arg]
    start = next(a for a in result["audit"] if a["action"] == "start_canary" and "slow" in a["version"])
    rb = next(a for a in result["audit"] if a["action"] == "rollback" and "slow" in a["version"])
    assert "p99 scoring time" in rb["reasons"][0]
    assert rb["day"] - start["day"] <= 1.0
    assert rb["champion"] == "v2"


def test_the_good_model_is_never_rolled_back(result: dict) -> None:  # type: ignore[type-arg]
    assert not any(a["action"] == "rollback" and a["version"] == "v2" for a in result["audit"])
