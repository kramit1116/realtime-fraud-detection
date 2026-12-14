"""Finding 1 of review 1: a candidate (or state file) that cannot be loaded must never stop scoring."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from fraudrt.release import CANARY, SHADOW, STEADY, CandidateError, ReleaseManager, ReleaseState, Router
from tests.helpers import REC, feats, tiny_model


def _dir(tmp: Path, name: str, version: str, **kw: object) -> str:
    d = tmp / name
    tiny_model(version, **kw).save(d)  # type: ignore[arg-type]
    return str(d)


def _write(state_path: Path, st: ReleaseState) -> None:
    st.save(state_path)
    # force a different mtime so the router notices the change even on coarse file systems
    import os

    t = state_path.stat().st_mtime + 2
    os.utime(state_path, (t, t))


@pytest.fixture()
def setup(tmp_path: Path) -> tuple[Path, str, Router]:
    champ = _dir(tmp_path, "v1", "v1")
    sp = tmp_path / "release.json"
    ReleaseState(champ, "v1").save(sp)
    r = Router.from_state(sp)
    r.RETRY_S = 0.0  # retry at once in tests
    return sp, champ, r


def test_missing_candidate_directory_keeps_serving_with_the_champion(
    setup: tuple[Path, str, Router], tmp_path: Path
) -> None:
    sp, champ, r = setup
    _write(sp, ReleaseState(champ, "v1", str(tmp_path / "v2-missing"), "v2", SHADOW, 0.0))
    assert r.reload() is True  # did not raise
    out = r.route(REC, feats(3.0), False)
    assert out["model_version"] == "v1" and out["cohort"] == "champion"
    assert "challenger" in r.failures and "FileNotFoundError" in r.failures["challenger"]
    # a restart with the same state file also works
    r2 = Router.from_state(sp)
    assert r2.route(REC, feats(3.0), False)["model_version"] == "v1" and r2.challenger is None


def test_candidate_trained_on_another_feature_list_is_not_loaded(
    setup: tuple[Path, str, Router], tmp_path: Path
) -> None:
    sp, champ, r = setup
    bad = Path(_dir(tmp_path, "v2", "v2"))
    meta = json.loads((bad / "calibration.json").read_text())
    meta["features"] = meta["features"][:-1]
    (bad / "calibration.json").write_text(json.dumps(meta))
    _write(sp, ReleaseState(champ, "v1", str(bad), "v2", CANARY, 1.0))
    r.reload()
    assert r.challenger is None
    assert r.route(REC, feats(3.0), False)["model_version"] == "v1"  # canary share 1.0 still answered by the champion
    assert "ValueError" in r.failures["challenger"]


def test_half_copied_candidate_is_picked_up_when_it_becomes_complete(
    setup: tuple[Path, str, Router], tmp_path: Path
) -> None:
    sp, champ, r = setup
    cand = tmp_path / "v2"
    good = Path(_dir(tmp_path, "v2-complete", "v2"))
    cand.mkdir()
    shutil.copy(good / "calibration.json", cand / "calibration.json")  # model.txt not there yet
    _write(sp, ReleaseState(champ, "v1", str(cand), "v2", SHADOW, 0.0))
    r.reload()
    assert r.challenger is None and "challenger" in r.failures
    shutil.copy(good / "model.txt", cand / "model.txt")
    r.reload()  # same state file, retried
    assert r.challenger is not None and r.challenger.version == "v2" and "challenger" not in r.failures
    assert r.route(REC, feats(3.0), False)["shadow_version"] == "v2"


def test_unloadable_new_champion_keeps_the_previous_one(setup: tuple[Path, str, Router], tmp_path: Path) -> None:
    sp, champ, r = setup
    _write(sp, ReleaseState(str(tmp_path / "nope"), "v9"))
    r.reload()
    assert r.champion.version == "v1" and "champion" in r.failures
    assert r.route(REC, feats(3.0), False)["model_version"] == "v1"


def test_deleted_or_corrupt_state_file_does_not_stop_scoring(setup: tuple[Path, str, Router]) -> None:
    sp, _, r = setup
    sp.unlink()
    assert r.reload() is False
    assert r.route(REC, feats(), False)["model_version"] == "v1" and "state" in r.failures
    sp.write_text("{not json")
    assert r.reload() is False and "state" in r.failures
    assert r.route(REC, feats(), False)["model_version"] == "v1"


def test_failure_is_counted_and_clears_when_fixed(setup: tuple[Path, str, Router], tmp_path: Path) -> None:
    from fraudrt.scoring import LOAD_FAILURES

    sp, champ, r = setup
    before = LOAD_FAILURES.labels("challenger")._value.get()
    _write(sp, ReleaseState(champ, "v1", str(tmp_path / "gone"), "v2", SHADOW, 0.0))
    r.reload()
    assert LOAD_FAILURES.labels("challenger")._value.get() > before
    _write(sp, ReleaseState(champ, "v1"))  # candidate withdrawn
    r.reload()
    assert "challenger" not in r.failures and r.stage == STEADY


def test_manager_refuses_to_start_shadow_with_a_broken_candidate(tmp_path: Path) -> None:
    champ = _dir(tmp_path, "v1", "v1")
    sp = tmp_path / "release.json"
    m = ReleaseManager(ReleaseState(champ, "v1"), sp)
    with pytest.raises(CandidateError):
        m.start_shadow(1.0, str(tmp_path / "missing"), "v2")
    assert m.state.stage == STEADY and ReleaseState.load(sp).challenger_dir is None  # nothing was written
    assert m.audit[-1].action == "candidate_rejected"


def test_manager_rolls_back_a_candidate_the_processor_could_not_load(tmp_path: Path) -> None:
    champ = _dir(tmp_path, "v1", "v1")
    cand = Path(_dir(tmp_path, "v2", "v2"))
    sp = tmp_path / "release.json"
    m = ReleaseManager(ReleaseState(champ, "v1"), sp)
    r = Router.from_state(sp)
    r.RETRY_S = 0.0
    m.start_shadow(1.0, str(cand), "v2")
    (cand / "model.txt").unlink()  # the files vanish after the manager validated them
    import os

    t = sp.stat().st_mtime + 2
    os.utime(sp, (t, t))
    r.reload()
    assert m.sync_health(2.0) is True
    assert m.state.stage == STEADY and m.audit[-1].action == "rollback"
    assert "could not load" in m.audit[-1].detail["reasons"][0]
    assert ReleaseState.load(sp).challenger_dir is None
