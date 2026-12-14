"""`make scenario`: a drift, retrain, release and rollback run over simulated weeks.

The world: card testing stops and account takeover rises on day 36 (`simulator.drift_schedule`). A champion is
trained before that. The run then walks forward one day at a time and does what the deployed system does:

1. The monitor looks at each day's decisions and, once chargebacks mature, at recall.
2. The retrain trigger fires when a signal holds for several days.
3. Labels take days to arrive, so the retrain waits until the new fraud has mature labels.
4. The new model runs in shadow, then as a canary on part of the cards, then is promoted.
5. Two broken models are pushed afterwards: one that alerts on everything and one that is too slow. Guards
   roll them back without labels.

Scores of every model are computed once over the whole simulated history (features do not depend on the model),
and each day uses the scores of the model that served it. The real-time path (`release.Router`, used by the
stream processor) is covered by its own tests; this module checks the policy, not the plumbing.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraudrt import monitoring as mon
from fraudrt import release as R
from fraudrt.features import FEATURE_NAMES, replay
from fraudrt.model import FraudModel
from fraudrt.simulator import DAY, SimConfig, SimData, drift_schedule, generate
from fraudrt.training import (
    ALERT_BUDGET_RATE,
    REVIEW_COST,
    SplitSpec,
    _git_sha,
    build_frame,
    reference_for,
    split,
    train_model,
)


@dataclass(frozen=True)
class Plan:
    seed: int = 7
    customers: int = 3000
    days: int = 80
    change_day: int = 36
    first_day: int = 30  # monitoring starts here
    champion_cut: float = 34.0
    retrain_wait_days: int = 10  # after the trigger: wait for labels of the new fraud to arrive
    retrain_gap: float = 6.0
    shadow_days: int = 2
    canary_share: float = 0.2
    canary_days_to_promote: int = 3
    quiet_days: int = 3  # steady days between steps
    maturity_days: float = 7.0
    baseline_readings: int = 4


class SlowModel(FraudModel):
    """A model whose scoring got slow: it behaves like its parent, 20 ms later."""

    def score_row(self, feats: dict[str, float]) -> float:
        time.sleep(0.02)
        return super().score_row(feats)


def clone(model: FraudModel, version: str, **changes: Any) -> FraudModel:
    return FraudModel(
        model.booster, model.calib_x, model.calib_y, changes.get("threshold", model.threshold), version,
        model.feature_median,
    )  # fmt: skip


def measure_ms(model: FraudModel, rows: pd.DataFrame, n: int = 200, seed: int = 0) -> np.ndarray:
    """Real wall-clock time of `score_row` on `n` sampled payments, in milliseconds."""
    picked = rows.sample(min(n, len(rows)), random_state=seed)[FEATURE_NAMES]
    sample = [{str(k): float(v) for k, v in r.items()} for r in picked.to_dict("records")]
    out = []
    for f in sample:
        t0 = time.perf_counter()
        model.score_row(f)
        out.append((time.perf_counter() - t0) * 1000.0)
    return np.asarray(out)


class World:
    def __init__(self, plan: Plan) -> None:
        self.plan = plan
        cfg = SimConfig(seed=plan.seed, days=plan.days, n_customers=plan.customers,
                        schedule=drift_schedule(plan.days, plan.change_day))  # fmt: skip
        self.cfg: SimConfig = cfg
        self.data: SimData = generate(cfg)
        self.feats = replay(self.data)
        spec = SplitSpec(plan.champion_cut, gap=7.0, calib_days=3.0, valid_days=3.0)
        self.frame = build_frame(self.data, spec, self.feats)
        self.frame["payment_id"] = self.frame.index
        parts = split(self.frame, spec)
        self.models: dict[str, FraudModel] = {}
        self.refs: dict[str, mon.Reference] = {}
        self.scores: dict[str, np.ndarray] = {}
        v1, _ = train_model(parts)
        v1.version = "v1"
        self.add(v1, reference_for(v1, parts))
        self.report_time = dict(zip(self.data.labels["payment_id"], self.data.labels["report_time"], strict=True))
        self._cohort_memo: dict[tuple[int, float], bool] = {}

    def add(self, model: FraudModel, ref: mon.Reference) -> None:
        self.models[model.version], self.refs[model.version] = model, ref
        self.scores[model.version] = model.predict_proba(self.frame)

    def retrain(self, now_day: int, version: str) -> FraudModel:
        spec = SplitSpec(float(now_day), gap=self.plan.retrain_gap, calib_days=3.0, valid_days=3.0)
        df = build_frame(self.data, spec, self.feats)
        parts = split(df, spec)
        model, _ = train_model(parts)
        model.version = version
        self.add(model, reference_for(model, parts))
        return model

    def day_rows(self, day: int) -> pd.DataFrame:
        return self.frame[(self.frame["day"] >= day) & (self.frame["day"] < day + 1)]

    def cohort(self, cards: pd.Series, share: float) -> np.ndarray:
        def one(c: int) -> bool:
            key = (c, share)
            if key not in self._cohort_memo:
                self._cohort_memo[key] = R.in_canary(c, share)
            return self._cohort_memo[key]

        return np.array([one(int(c)) for c in cards])


def serve_day(w: World, day: int, state: R.ReleaseState, latency_ms: dict[str, np.ndarray]) -> pd.DataFrame:
    """The decisions a day would have produced under `state`."""
    rows = w.day_rows(day)
    champ = state.champion_version
    score = w.scores[champ][w.frame.index.get_indexer(rows.index)].copy()
    thr = np.full(len(rows), w.models[champ].threshold)
    cohort = np.array([R.CHAMPION_COHORT] * len(rows), dtype=object)
    rng = np.random.default_rng(day)
    if state.stage == R.CANARY and state.challenger_version:
        mask = w.cohort(rows["card_id"], state.canary_share)
        ch = state.challenger_version
        score[mask] = w.scores[ch][w.frame.index.get_indexer(rows.index[mask])]
        thr[mask] = w.models[ch].threshold
        cohort[mask] = R.CANARY_COHORT
    ms = np.array([0.0] * len(rows))
    for name, mask in ((R.CHAMPION_COHORT, cohort == R.CHAMPION_COHORT), (R.CANARY_COHORT, cohort == R.CANARY_COHORT)):
        if mask.any():
            v = champ if name == R.CHAMPION_COHORT else str(state.challenger_version)
            ms[mask] = rng.choice(latency_ms[v], int(mask.sum()))
    out = rows[["payment_id", "card_id", "arrival_time", "is_fraud", *FEATURE_NAMES]].copy()  # amount is a feature
    out["score"], out["alert"] = score, score >= thr
    out["cohort"], out["score_ms"], out["error"] = cohort, ms, False
    return out


def day_loss(d: pd.DataFrame) -> dict[str, float]:
    fraud = d["is_fraud"].to_numpy(bool)
    alert = d["alert"].to_numpy(bool)
    amt = d["amount"].to_numpy()
    return {
        "missed_fraud": float(amt[fraud & ~alert].sum()), "caught_fraud": float(amt[fraud & alert].sum()),
        "review_cost": float(alert.sum()) * REVIEW_COST, "n_fraud": float(fraud.sum()),
        "fraud_caught_share": float((fraud & alert).sum() / fraud.sum()) if fraud.any() else float("nan"),
    }  # fmt: skip


def run(plan: Plan, out_dir: Path, tracking_uri: str | None = None) -> dict[str, Any]:
    w = World(plan)
    state = R.ReleaseState("models/v1", "v1")
    aliases: list[tuple[str, str]] = []
    mgr = R.ReleaseManager(state, on_alias=lambda a, v: aliases.append((a, v)), validate=None)
    trig = R.RetrainTrigger()
    latency = {"v1": measure_ms(w.models["v1"], w.frame[w.frame["day"] < plan.first_day])}
    timeline: list[dict[str, Any]] = []
    baseline: list[float] = []
    base_recall: float | None = None
    retrain_at: int | None = None
    stage_since = plan.first_day
    ok_days = 0
    pending_bad: list[str] = []
    bad_after: int | None = None
    promoted_day: int | None = None
    trigger_day: int | None = None
    next_version = 2

    def stats_of(d: pd.DataFrame, ref: mon.Reference) -> dict[str, Any]:
        rep = mon.drift_report(ref, d)
        return {"alert_rate": rep["alert_rate"], "max_psi": rep["max_psi"], "score_psi": rep["score_psi"],
                "max_feature": rep["max_feature"]}  # fmt: skip

    history: list[pd.DataFrame] = []
    for day in range(plan.first_day, plan.days):
        d = serve_day(w, day, state, latency)
        history.append(d)
        now = (day + 1) * DAY
        champ_ref = w.refs[state.champion_version]
        s = stats_of(d[d["cohort"] == R.CHAMPION_COHORT] if state.stage == R.CANARY else d, champ_ref)
        # matured recall of the champion's own decisions, payments `maturity_days` old, labels known now
        edge = now - plan.maturity_days * DAY
        past = pd.concat(history[-int(plan.maturity_days) - 2 :])
        known = {p for p in past["payment_id"] if w.report_time.get(p, 1e18) <= now}
        m = mon.matured_metrics(past[(past["arrival_time"] > edge - DAY) & (past["cohort"] == R.CHAMPION_COHORT)],
                                known, now, w.cfg, plan.maturity_days, ALERT_BUDGET_RATE)  # fmt: skip
        recall = m["recall_at_threshold"]
        if base_recall is None and not np.isnan(recall) and state.champion_version == "v1":
            baseline.append(recall)
            if len(baseline) >= plan.baseline_readings:
                base_recall = float(np.mean(baseline))
        recall_ratio = recall / base_recall if (base_recall and not np.isnan(recall)) else None
        row: dict[str, Any] = {
            "day": day, "stage": state.stage, "champion": state.champion_version,
            "challenger": state.challenger_version,
            **s, "reference_alert_rate": champ_ref.alert_rate, "matured_recall": recall,
            "matured_recall_baseline": base_recall, "label_completeness": m["label_completeness"],
            "n": len(d), **{f"truth_{k}": v for k, v in day_loss(d).items()},
        }  # fmt: skip
        events: list[str] = []

        # --- release steps that act on today's evidence ---
        if state.stage == R.SHADOW and state.challenger_version:
            ch = state.challenger_version
            sh = w.scores[ch][w.frame.index.get_indexer(d.index)] >= w.models[ch].threshold
            ref = w.refs[ch]
            row["shadow_alert_rate"] = float(sh.mean())
            issue = R.alert_rate_breach(int(sh.sum()), len(sh), ref.alert_rate, R.Guards().alert_rate_band)
            if issue:
                mgr.rollback(now, [f"shadow: {issue}"])
                events.append(f"rollback of {ch} in shadow: {issue}")
            elif day - stage_since + 1 >= plan.shadow_days:
                mgr.start_canary(now, plan.canary_share)
                stage_since, ok_days = day + 1, 0
                events.append(f"canary {ch} at {plan.canary_share:.0%} of cards")
        elif state.stage == R.CANARY and state.challenger_version:
            ch = state.challenger_version
            verdict = R.evaluate_canary(d, w.refs[ch])
            row["canary"] = {"status": verdict.status, **verdict.stats, "breaches": verdict.breaches}
            if verdict.status == "breach":
                mgr.rollback(now, verdict.breaches)
                events.append(f"rollback of {ch} in canary: {'; '.join(verdict.breaches)}")
            elif verdict.status == "ok":
                ok_days += 1
                if ok_days >= plan.canary_days_to_promote:
                    mgr.promote(now)
                    trig.reset()
                    base_recall, baseline[:] = None, []
                    events.append(f"promoted {ch}")
                    if ch == "v2":
                        promoted_day = day + 1
        elif state.stage == R.STEADY and retrain_at is None and bad_after is None:
            fired = trig.observe(s["alert_rate"] / champ_ref.alert_rate, s["max_psi"], recall_ratio)
            if fired and trigger_day is None:
                trigger_day = day + 1
                retrain_at = day + 1 + plan.retrain_wait_days
                mgr._log(now, "retrain_triggered", reason=fired, retrain_on_day=retrain_at)
                events.append(f"retrain triggered: {fired}; retrain scheduled for day {retrain_at}")

        # --- scheduled actions at the start of the next day ---
        nd = day + 1
        if retrain_at is not None and nd >= retrain_at and state.stage == R.STEADY:
            v = f"v{next_version}"
            next_version += 1
            model = w.retrain(nd, v)
            latency[v] = measure_ms(model, w.frame[w.frame["day"] < nd])
            mgr._log(nd * DAY, "retrain_done", version=v, trained_on_labels_known_until_day=nd)
            mgr.start_shadow(nd * DAY, f"models/{v}", v)
            stage_since = nd
            retrain_at = None
            bad_after = nd + plan.shadow_days + plan.canary_days_to_promote + plan.quiet_days + 3
            events.append(f"retrained {v}; shadow started")
        if bad_after is not None and nd >= bad_after and state.stage == R.STEADY and promoted_day:
            if not pending_bad:
                pending_bad = ["flood", "slow"]
            kind = pending_bad.pop(0)
            good = w.models[state.champion_version]
            v = f"v{next_version}-{kind}"
            next_version += 1
            bad: FraudModel = clone(good, v, threshold=0.0) if kind == "flood" else SlowModel(
                good.booster, good.calib_x, good.calib_y, good.threshold, v)  # fmt: skip
            w.add(bad, w.refs[good.version])
            latency[v] = measure_ms(bad, w.frame[w.frame["day"] < nd], n=40)
            mgr.start_shadow(nd * DAY, f"models/{v}", v)
            stage_since = nd
            bad_after = nd + plan.shadow_days + plan.canary_days_to_promote + 2 if pending_bad else None
            events.append(f"pushed broken model {v} ({kind})")
        row["events"] = events
        timeline.append(row)

    return summarise(w, plan, timeline, mgr, aliases, trigger_day, promoted_day, out_dir, tracking_uri)


def summarise(w: World, plan: Plan, timeline: list[dict[str, Any]], mgr: R.ReleaseManager,
              aliases: list[tuple[str, str]], trigger_day: int | None, promoted_day: int | None, out_dir: Path,
              tracking_uri: str | None) -> dict[str, Any]:  # fmt: skip
    def window_loss(v: str, a: int, b: int) -> dict[str, float]:
        rows = w.frame[(w.frame["day"] >= a) & (w.frame["day"] < b)]
        alert = w.scores[v][w.frame.index.get_indexer(rows.index)] >= w.models[v].threshold
        d = pd.DataFrame({"is_fraud": rows["is_fraud"].to_numpy(), "amount": rows["amount"].to_numpy(), "alert": alert})
        x = day_loss(d)
        return {**x, "loss": x["missed_fraud"] + x["review_cost"]}

    out: dict[str, Any] = {
        "date": datetime.now(UTC).strftime("%Y-%m-%d"), "commit": _git_sha(),
        "hardware": f"{platform.processor() or platform.machine()}, {platform.platform()}",
        "plan": plan.__dict__, "note": "Synthetic data. Truth columns use the simulator's fraud flag.",
        "change_day": plan.change_day, "trigger_day": trigger_day, "promoted_day": promoted_day,
        "detection_delay_days": None if trigger_day is None else trigger_day - plan.change_day,
        "audit": [{"day": a.sim_time / DAY, "action": a.action, **a.detail} for a in mgr.audit],
        "alias_moves": aliases, "timeline": timeline,
    }  # fmt: skip
    served = [t for t in timeline if t["day"] >= plan.change_day]
    actual = {
        "days": [plan.change_day, plan.days],
        "missed_fraud": sum(t["truth_missed_fraud"] for t in served),
        "caught_fraud": sum(t["truth_caught_fraud"] for t in served),
        "review_cost": sum(t["truth_review_cost"] for t in served),
    }
    actual["loss"] = actual["missed_fraud"] + actual["review_cost"]
    out["actual_loss_since_change"] = actual
    out["loss_if_never_retrained"] = window_loss("v1", plan.change_day, plan.days)
    if promoted_day is not None:
        a, b = plan.change_day, promoted_day
        out["degraded_period"] = {
            "days": [a, b],
            "loss_with_champion_v1": window_loss("v1", a, b),
            "loss_if_v2_had_been_live_hindsight": window_loss("v2", a, b),
        }
        out["after_promotion"] = {
            "days": [promoted_day, plan.days],
            "loss_with_champion_v1": window_loss("v1", promoted_day, plan.days),
            "loss_with_v2": window_loss("v2", promoted_day, plan.days),
        }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"scenario_{out['date']}.json").write_text(json.dumps(out, indent=2, default=float))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--customers", type=int, default=Plan.customers)
    ap.add_argument("--days", type=int, default=Plan.days)
    ap.add_argument("--seed", type=int, default=Plan.seed)
    a = ap.parse_args()
    res = run(Plan(seed=a.seed, customers=a.customers, days=a.days), a.out)
    for e in res["audit"]:
        print(f"day {e['day']:.0f}  {e['action']}  { {k: v for k, v in e.items() if k not in ('day', 'action')} }")


if __name__ == "__main__":
    main()
