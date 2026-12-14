"""Safe releases: shadow, canary by card, guards that need no labels, automatic rollback, and the retrain trigger.

A release cannot wait for labels (they arrive weeks late), so a new model is judged first by signals available
now: errors, latency, alert rate and score distribution. Labels confirm the decision later (see `monitoring.py`).
Every change is written to an audit trail.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import poisson

from fraudrt import monitoring as mon
from fraudrt.model import FraudModel
from fraudrt.scoring import LOAD_FAILURES, decide

log = logging.getLogger("fraudrt.release")

STEADY, SHADOW, CANARY = "steady", "shadow", "canary"
CHAMPION_COHORT, CANARY_COHORT = "champion", "canary"


def in_canary(card_id: int, share: float) -> bool:
    """Stable choice by card, so one card is always scored by one model while a canary runs."""
    h = int.from_bytes(hashlib.blake2b(str(card_id).encode(), digest_size=8).digest(), "big")
    return (h % 10_000) < share * 10_000


class CandidateError(ValueError):
    """A candidate model cannot be loaded, so it never enters shadow."""


@dataclass
class ReleaseState:
    """What the processor should be running. Written by the release manager, polled by the processor."""

    champion_dir: str
    champion_version: str
    challenger_dir: str | None = None
    challenger_version: str | None = None
    stage: str = STEADY
    canary_share: float = 0.0

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self)))
        os.replace(tmp, path)  # readers never see half a file

    @classmethod
    def load(cls, path: Path) -> ReleaseState:
        return cls(**json.loads(path.read_text()))


class Router:
    """Chooses the serving model for each payment and records what the shadow model would have said.

    Loading is defensive. A champion is the only thing that must exist to score payments; everything else
    (a new challenger, a changed state file) may be broken without stopping the stream: the router logs and
    counts the failure, keeps serving what it has, and tries again after `RETRY_S`.
    """

    RETRY_S = 5.0

    def __init__(self, champion: FraudModel, challenger: FraudModel | None = None, stage: str = STEADY,
                 share: float = 0.0) -> None:  # fmt: skip
        self.champion, self.challenger, self.stage, self.share = champion, challenger, stage, share
        self._state_path: Path | None = None
        self._state_mtime = 0.0
        self._retry_at = 0.0
        self.failures: dict[str, str] = {}  # role -> last error, cleared when that role loads again

    @classmethod
    def from_state(cls, path: Path) -> Router:
        """Start from the state file. The champion must load (there is nothing to serve without it); a bad
        challenger or stage in the file is tolerated and reported through `failures`."""
        r = cls(FraudModel.load(Path(ReleaseState.load(path).champion_dir)))
        r._state_path = path
        r.reload()
        return r

    def _failed(self, role: str, exc: BaseException) -> None:
        msg = f"{type(exc).__name__}: {exc}"
        if self.failures.get(role) != msg:
            log.warning("router: could not load %s (%s); keeping what is being served", role, msg)
        self.failures[role] = msg
        LOAD_FAILURES.labels(role).inc()
        self._retry_at = time.monotonic() + self.RETRY_S

    def reload(self) -> bool:
        """Re-read the state file if it changed. Returns True when the models or stage changed.

        Never raises: a missing or corrupt state file, or a model that cannot be loaded, keeps the current
        models in place and is retried every `RETRY_S` seconds.
        """
        if self._state_path is None or time.monotonic() < self._retry_at:
            return False
        try:
            mtime = self._state_path.stat().st_mtime
            if mtime == self._state_mtime:
                return False
            st = ReleaseState.load(self._state_path)
        except (OSError, ValueError, TypeError) as exc:  # missing, unreadable or corrupt state file
            self._failed("state", exc)
            return False
        self.failures.pop("state", None)
        ok = True
        if st.champion_version != self.champion.version:
            try:
                self.champion = FraudModel.load(Path(st.champion_dir))
                self.failures.pop("champion", None)
            except Exception as exc:  # keep the previous champion
                self._failed("champion", exc)
                ok = False
        if st.challenger_dir:
            if self.challenger is None or st.challenger_version != self.challenger.version:
                try:
                    self.challenger = FraudModel.load(Path(st.challenger_dir))
                    self.failures.pop("challenger", None)
                except Exception as exc:  # no challenger: every payment is answered by the champion
                    self.challenger = None
                    self._failed("challenger", exc)
                    ok = False
        else:
            self.challenger = None
            self.failures.pop("challenger", None)
        self.stage, self.share = st.stage, st.canary_share
        if ok:
            self._state_mtime = mtime  # otherwise the same file is tried again after RETRY_S
        self._write_health(st)
        return True

    def _write_health(self, st: ReleaseState) -> None:
        """Tell the release manager (another process) which candidate the processor could not load."""
        if self._state_path is None:
            return
        failed = st.challenger_version if "challenger" in self.failures else None
        body = {"challenger_failed": failed, "error": self.failures.get("challenger")}
        path = self._state_path.with_suffix(".health")
        try:
            tmp = path.with_suffix(".health.tmp")
            tmp.write_text(json.dumps(body))
            os.replace(tmp, path)
        except OSError as exc:  # health reporting must never stop scoring
            log.warning("router: could not write %s: %s", path, exc)

    def serving(self, card_id: int) -> tuple[FraudModel, str]:
        if self.stage == CANARY and self.challenger is not None and in_canary(card_id, self.share):
            return self.challenger, CANARY_COHORT
        return self.champion, CHAMPION_COHORT

    def route(self, rec: dict[str, Any], feats: dict[str, float], late: bool) -> dict[str, Any]:
        """Decision for one payment. A failing challenger never blocks a payment: the champion answers."""
        model, cohort = self.serving(int(rec["card_id"]))
        t0 = time.perf_counter()
        error = False
        try:
            out = decide(model, rec, feats, late)
        except Exception:
            if model is self.champion:
                raise
            error = True
            out = decide(self.champion, rec, feats, late)
            cohort = CHAMPION_COHORT
        out.update(cohort=cohort, error=error, score_ms=(time.perf_counter() - t0) * 1000.0)
        if self.stage == SHADOW and self.challenger is not None:
            try:
                out["shadow_version"] = self.challenger.version
                out["shadow_score"] = self.challenger.score_row(feats)
            except Exception:
                out["shadow_version"], out["shadow_score"] = self.challenger.version, None
        return out


@dataclass(frozen=True)
class Guards:
    """The band a canary must stay in. Alert rate and score distribution are compared with the reference
    period (what the model was validated on), not with the champion, which may itself have degraded."""

    min_canary_payments: int = 500
    max_error_rate: float = 0.001
    max_latency_ratio: float = 3.0
    latency_floor_ms: float = 5.0
    alert_rate_band: tuple[float, float] = (0.4, 2.5)  # times the reference alert rate
    max_score_psi: float = mon.PSI_ALARM


def alert_rate_breach(alerts: int, n: int, ref_rate: float, band: tuple[float, float], p: float = 1e-3) -> str | None:
    """Say why `alerts` out of `n` payments is outside the band, or None.

    A canary sees few payments, so a rate outside the band can be chance (with 700 payments and a 0.3% alert rate
    the expected count is about 2). A breach needs the count to be unlikely (below `p`) under the band's edge.
    """
    lo, hi = band[0] * ref_rate, band[1] * ref_rate
    if alerts > n * hi and poisson.sf(alerts - 1, n * hi) < p:
        return f"alert rate {alerts / n:.4f} above {hi:.4f} ({alerts} alerts in {n} payments)"
    if alerts < n * lo and poisson.cdf(alerts, n * lo) < p:
        return f"alert rate {alerts / n:.4f} below {lo:.4f} ({alerts} alerts in {n} payments)"
    return None


@dataclass
class Verdict:
    status: str  # "ok", "breach" or "insufficient"
    breaches: list[str] = field(default_factory=list)
    stats: dict[str, float] = field(default_factory=dict)


def evaluate_canary(decisions: pd.DataFrame, ref: mon.Reference, g: Guards | None = None) -> Verdict:
    """Judge the canary cohort in `decisions` (columns: cohort, alert, score, score_ms, error)."""
    g = g or Guards()
    can = decisions[decisions["cohort"] == CANARY_COHORT]
    champ = decisions[decisions["cohort"] == CHAMPION_COHORT]
    if len(can) < g.min_canary_payments:
        return Verdict("insufficient", stats={"n_canary": float(len(can))})
    breaches: list[str] = []
    err = float(can["error"].mean())
    rate = float(can["alert"].mean())
    p99 = float(np.percentile(can["score_ms"], 99))
    champ_p99 = float(np.percentile(champ["score_ms"], 99)) if len(champ) else 0.0
    c = mon._counts(can["score"].to_numpy(dtype=np.float64), ref.edges["score"])
    spsi = mon.psi(np.asarray(ref.props["score"]), c / c.sum())
    if err > g.max_error_rate:
        breaches.append(f"error rate {err:.4f} above {g.max_error_rate}")
    if p99 > max(g.max_latency_ratio * champ_p99, g.latency_floor_ms):
        breaches.append(f"p99 scoring time {p99:.1f} ms against champion {champ_p99:.1f} ms")
    rate_issue = alert_rate_breach(int(can["alert"].sum()), len(can), ref.alert_rate, g.alert_rate_band)
    if rate_issue:
        breaches.append(rate_issue)
    if spsi > g.max_score_psi:
        breaches.append(f"score PSI {spsi:.2f} above {g.max_score_psi}")
    stats = {"n_canary": float(len(can)), "error_rate": err, "alert_rate": rate, "p99_ms": p99,
             "champion_p99_ms": champ_p99, "score_psi": spsi}  # fmt: skip
    return Verdict("breach" if breaches else "ok", breaches, stats)


@dataclass(frozen=True)
class TriggerConfig:
    alert_ratio_low: float = 0.6  # alert rate below this share of the reference
    alert_ratio_high: float = 2.0
    recall_ratio_low: float = 0.75  # matured recall below this share of the reference recall
    psi_alarm: float = mon.PSI_ALARM
    days: int = 3  # how many days in a row a signal must hold


class RetrainTrigger:
    """Fires when a signal holds for several consecutive days; a single bad day never retrains."""

    def __init__(self, cfg: TriggerConfig | None = None) -> None:
        self.cfg = cfg or TriggerConfig()
        self.streak: dict[str, int] = {}

    def observe(self, alert_ratio: float, max_psi: float, recall_ratio: float | None) -> str | None:
        c = self.cfg
        signals = {
            "alert_rate_low": alert_ratio < c.alert_ratio_low,
            "alert_rate_high": alert_ratio > c.alert_ratio_high,
            "feature_drift": max_psi > c.psi_alarm,
            "matured_recall": recall_ratio is not None and recall_ratio < c.recall_ratio_low,
        }
        fired = None
        for name, on in signals.items():
            self.streak[name] = self.streak.get(name, 0) + 1 if on else 0
            if fired is None and self.streak[name] >= c.days:
                fired = name
        return fired

    def reset(self) -> None:
        self.streak.clear()


@dataclass
class AuditEntry:
    sim_time: float
    action: str  # start_shadow, start_canary, promote, rollback, retrain_triggered, retrain_done
    detail: dict[str, Any]


class ReleaseManager:
    """Moves a candidate through shadow and canary and records every step.

    `on_alias(alias, version)` is called when a registry alias should move (MLflow in the scenario and in the
    deployed system); the state file tells the processor which models to load.
    """

    def __init__(self, state: ReleaseState, state_path: Path | None = None,
                 on_alias: Callable[[str, str], None] | None = None,
                 validate: Callable[[Path], object] | None = FraudModel.load) -> None:  # fmt: skip
        """`validate(model_dir)` must raise if the processor could not load the candidate; the scenario, whose
        models live in memory, passes None."""
        self.state, self.state_path, self.on_alias, self.validate = state, state_path, on_alias, validate
        self.audit: list[AuditEntry] = []
        self._write()

    def _write(self) -> None:
        if self.state_path is not None:
            self.state.save(self.state_path)

    def _log(self, t: float, action: str, **detail: Any) -> None:
        self.audit.append(AuditEntry(t, action, detail))

    def start_shadow(self, t: float, model_dir: str, version: str) -> None:
        s = self.state
        if s.stage != STEADY:
            raise RuntimeError(f"a candidate is already in {s.stage}")
        try:  # refuse a candidate the processor could not load, before anything is written
            if self.validate is not None:
                self.validate(Path(model_dir))
        except Exception as exc:
            self._log(t, "candidate_rejected", version=version, reason=f"{type(exc).__name__}: {exc}")
            raise CandidateError(f"candidate {version} cannot be loaded: {exc}") from exc
        s.challenger_dir, s.challenger_version, s.stage, s.canary_share = model_dir, version, SHADOW, 0.0
        if self.on_alias:
            self.on_alias("challenger", version)
        self._log(t, "start_shadow", version=version)
        self._write()

    def start_canary(self, t: float, share: float) -> None:
        if self.state.stage != SHADOW:
            raise RuntimeError("canary must follow shadow")
        self.state.stage, self.state.canary_share = CANARY, share
        self._log(t, "start_canary", version=self.state.challenger_version, share=share)
        self._write()

    def promote(self, t: float) -> None:
        s = self.state
        if s.stage != CANARY or s.challenger_dir is None or s.challenger_version is None:
            raise RuntimeError("only a canary can be promoted")
        old = s.champion_version
        s.champion_dir, s.champion_version = s.challenger_dir, s.challenger_version
        s.challenger_dir = s.challenger_version = None
        s.stage, s.canary_share = STEADY, 0.0
        if self.on_alias:
            self.on_alias("champion", s.champion_version)
        self._log(t, "promote", version=s.champion_version, replaced=old)
        self._write()

    def sync_health(self, t: float) -> bool:
        """Roll back a candidate that the processor reported it could not load (see `Router._write_health`)."""
        s = self.state
        if self.state_path is None or s.stage not in (SHADOW, CANARY):
            return False
        try:
            body = json.loads(self.state_path.with_suffix(".health").read_text())
        except (OSError, ValueError):
            return False
        if body.get("challenger_failed") and body["challenger_failed"] == s.challenger_version:
            self.rollback(t, [f"processor could not load the candidate: {body.get('error')}"])
            return True
        return False

    def rollback(self, t: float, reasons: list[str]) -> None:
        s = self.state
        if s.stage not in (SHADOW, CANARY):
            raise RuntimeError("nothing to roll back")
        bad = s.challenger_version
        s.challenger_dir = s.challenger_version = None
        s.stage, s.canary_share = STEADY, 0.0
        if self.on_alias:
            self.on_alias("champion", s.champion_version)  # the alias never left the champion; this makes it explicit
        self._log(t, "rollback", version=bad, reasons=reasons, champion=s.champion_version)
        self._write()
