"""Time-split training with a label cut-off, a rules baseline, LightGBM, calibration and a cost threshold."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from fraudrt import evaluation as ev
from fraudrt import rules
from fraudrt.features import FEATURE_NAMES, replay
from fraudrt.model import FraudModel, fit_isotonic
from fraudrt.monitoring import Reference, build_reference
from fraudrt.simulator import DAY, SimConfig, SimData, drift_schedule, generate

REFERENCE_FILE = "reference.json"
REVIEW_COST = 5.0
ALERT_BUDGET_RATE = 0.005  # analysts can review 0.5% of payments


@dataclass(frozen=True)
class SplitSpec:
    """All times in days. Labels are read as known at `label_cut`; training-side rows stop `gap` days
    earlier so that almost all of their labels have been reported."""

    label_cut: float
    gap: float = 14.0
    calib_days: float = 5.0
    valid_days: float = 5.0
    train_start: float = 0.0

    @property
    def calib_end(self) -> float:
        return self.label_cut - self.gap

    @property
    def valid_end(self) -> float:
        return self.calib_end - self.calib_days

    @property
    def train_end(self) -> float:
        return self.valid_end - self.valid_days


def build_frame(data: SimData, spec: SplitSpec, feats: pd.DataFrame | None = None) -> pd.DataFrame:
    """Features + the label as known at the cut-off + the hidden truth, one row per payment."""
    feats = replay(data) if feats is None else feats
    p = data.payments.set_index("payment_id")
    df = feats.join(p[["card_id", "arrival_time", "event_time", "is_fraud", "pattern"]])
    known = data.labels[data.labels["report_time"] <= spec.label_cut * DAY]["payment_id"]
    df["label"] = df.index.isin(known)
    df["reported_final"] = df.index.isin(data.labels["payment_id"])  # chargebacks known at the end of the run
    df["day"] = df["arrival_time"] / DAY
    return df


def split(df: pd.DataFrame, spec: SplitSpec) -> dict[str, pd.DataFrame]:
    d = df["day"]
    return {
        "train": df[(d >= spec.train_start) & (d < spec.train_end)],
        "valid": df[(d >= spec.train_end) & (d < spec.valid_end)],
        "calib": df[(d >= spec.valid_end) & (d < spec.calib_end)],
        "test": df[d >= spec.calib_end],
    }


PARAMS: dict[str, Any] = {
    "objective": "binary", "metric": "average_precision", "learning_rate": 0.05, "num_leaves": 31,
    "min_data_in_leaf": 40, "feature_fraction": 0.9, "bagging_fraction": 0.9, "bagging_freq": 1,
    "lambda_l2": 1.0, "verbose": -1, "seed": 1, "deterministic": True, "num_threads": 4,
}  # fmt: skip


def train_model(parts: dict[str, pd.DataFrame], review_cost: float = REVIEW_COST) -> tuple[FraudModel, dict[str, Any]]:
    tr, va, ca = parts["train"], parts["valid"], parts["calib"]
    dtr = lgb.Dataset(tr[FEATURE_NAMES], tr["label"].astype(int), categorical_feature=["category"])
    dva = lgb.Dataset(va[FEATURE_NAMES], va["label"].astype(int), reference=dtr)
    booster = lgb.train(
        PARAMS, dtr, num_boost_round=600, valid_sets=[dva],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )  # fmt: skip
    model = FraudModel(booster, [0.0, 1.0], [0.0, 1.0])
    cx, cy = fit_isotonic(model.raw(ca), ca["label"].to_numpy(dtype=np.float64))
    model.calib_x, model.calib_y = cx, cy
    p_va = model.predict_proba(va)
    thr, loss = ev.cost_threshold(
        va["label"].to_numpy(bool), va["amount"].to_numpy(), p_va, review_cost, ALERT_BUDGET_RATE
    )
    model.threshold = thr
    model.feature_median = {n: float(tr[n].median()) for n in FEATURE_NAMES}
    info = {"best_iteration": int(booster.best_iteration), "threshold": thr, "valid_loss": loss}
    return model, info


def evaluate(parts: dict[str, pd.DataFrame], model: FraudModel, rule_params: rules.RuleParams,
             review_cost: float = REVIEW_COST, n_boot: int = 200) -> dict[str, Any]:  # fmt: skip
    te = parts["test"]
    y = te["is_fraud"].to_numpy(bool)  # simulator ground truth
    y_rep = te["reported_final"].to_numpy(bool)
    amt = te["amount"].to_numpy()
    cards = te["card_id"].to_numpy()
    scores = {"lightgbm": model.predict_proba(te), "rules": rules.rule_score(te, rule_params)}
    scores["lightgbm_expected_cost"] = scores["lightgbm_expected_cost_budget"] = scores["lightgbm"]
    alerts = {
        "lightgbm": scores["lightgbm"] >= model.threshold,
        "rules": rules.rule_alerts(te, rule_params),
        # same model, amount-aware decision: alert when probability x amount >= review cost
        "lightgbm_expected_cost": ev.expected_cost_alerts(scores["lightgbm"], amt, review_cost),
        "lightgbm_expected_cost_budget": ev.expected_cost_alerts(
            scores["lightgbm"], amt, review_cost, ALERT_BUDGET_RATE
        ),
    }
    out: dict[str, Any] = {"n_test": len(te), "n_fraud": int(y.sum()), "fraud_rate": float(y.mean())}

    def stats(name: str, w: Any) -> dict[str, float]:
        s = scores[name]
        b = ev.at_budget(y, s, ALERT_BUDGET_RATE, w)
        m = ev.money(y, amt, alerts[name], review_cost, w)
        n_alerts = float(alerts[name].sum() if w is None else (w * alerts[name]).sum())
        return {
            "pr_auc": ev.pr_auc(y, s, w),
            "recall_at_budget": b.recall,
            "precision_at_budget": b.precision,
            "loss": m["loss"],
            "caught_fraud": m["caught_fraud"],
            "alerts": n_alerts,
        }

    for name in ("lightgbm", "rules", "lightgbm_expected_cost", "lightgbm_expected_cost_budget"):
        res = stats(name, None)
        res["pr_auc_reported_labels"] = ev.pr_auc(y_rep, scores[name])
        for key in ("pr_auc", "recall_at_budget", "loss"):
            lo, hi = ev.cluster_bootstrap(cards, lambda w, k=key, n=name: stats(n, w)[k], n=n_boot)  # type: ignore[misc]
            res[f"{key}_ci95"] = [lo, hi]  # type: ignore[assignment]
        out[name] = res
    saved = out["rules"]["loss"] - out["lightgbm"]["loss"]
    out["money_saved_vs_rules"] = saved
    lo_hi = ev.cluster_bootstrap(
        cards,
        lambda w: (
            ev.money(y, amt, alerts["rules"], review_cost, w)["loss"]
            - ev.money(y, amt, alerts["lightgbm"], review_cost, w)["loss"]
        ),
        n=n_boot,
    )
    out["money_saved_vs_rules_ci95"] = list(lo_hi)
    out["loss_if_no_alerts"] = float(amt[y].sum())
    return out


def reliability(parts: dict[str, pd.DataFrame], model: FraudModel, bins: int = 10) -> list[dict[str, float]]:
    te = parts["test"]
    p = model.predict_proba(te)
    y = te["is_fraud"].to_numpy(bool)
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        if m.any():
            rows.append({"mean_predicted": float(p[m].mean()), "observed_rate": float(y[m].mean()), "n": int(m.sum())})
    return rows


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def sim_for(scenario: str, seed: int, days: int, n_customers: int) -> SimConfig:
    if scenario == "baseline":
        return SimConfig(seed=seed, days=days, n_customers=n_customers)
    if scenario == "drift":
        return SimConfig(seed=seed, days=days, n_customers=n_customers, schedule=drift_schedule(days, days * 0.6))
    raise ValueError(scenario)


def reference_for(model: FraudModel, parts: dict[str, pd.DataFrame]) -> Reference:
    """The distribution the monitor compares against: the validation period (the newest rows the model did not
    train on), with the model's scores and the alert rate it gives there."""
    va = parts["valid"].copy()
    va["score"] = model.predict_proba(va)
    return build_reference(va, float((va["score"] >= model.threshold).mean()))


def run(cfg: SimConfig, spec: SplitSpec, out_dir: Path, scenario: str, mlflow_uri: str | None = None,
        n_boot: int = 200, register: bool = True, model_dir: Path | None = None) -> dict[str, Any]:  # fmt: skip
    data = generate(cfg)
    df = build_frame(data, spec)
    parts = split(df, spec)
    tr = parts["train"]
    rp = rules.tune(tr, tr["label"].to_numpy(bool), tr["amount"].to_numpy(), REVIEW_COST)
    model, info = train_model(parts)
    result = {
        "date": datetime.now(UTC).strftime("%Y-%m-%d"), "commit": _git_sha(),
        "hardware": f"{platform.processor() or platform.machine()}, {platform.platform()}",
        "simulator": {"seed": cfg.seed, "scenario": scenario, "days": cfg.days, "n_customers": cfg.n_customers},
        "split": {**asdict(spec), "train_end": spec.train_end, "valid_end": spec.valid_end, "calib_end": spec.calib_end,
                  "rows": {k: len(v) for k, v in parts.items()},
                  "positives_known_at_cut": {k: int(v["label"].sum()) for k, v in parts.items()}},
        "review_cost": REVIEW_COST, "alert_budget_rate": ALERT_BUDGET_RATE,
        "rules": rp.as_dict(), "model": info,
        "metrics": evaluate(parts, model, rp, n_boot=n_boot),
        "reliability": reliability(parts, model),
        "note": "Synthetic data. Metrics use the simulator's true fraud flag; "
        "pr_auc_reported_labels uses the chargebacks reported by the end of the run.",
    }  # fmt: skip
    if model_dir is not None:
        model.save(model_dir)
        reference_for(model, parts).save(model_dir / REFERENCE_FILE)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"train_{scenario}.json").write_text(json.dumps(result, indent=2))
    if mlflow_uri is not None:
        from fraudrt.registry import log_and_register

        result["mlflow"] = log_and_register(model, result, mlflow_uri, register=register)
        (out_dir / f"train_{scenario}.json").write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenario", default="baseline", choices=["baseline", "drift"])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--customers", type=int, default=2000)
    ap.add_argument("--label-cut", type=float, default=44.0)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--mlflow-uri", default=None)
    ap.add_argument("--model-dir", type=Path, default=None, help="also write the model files and reference.json here")
    a = ap.parse_args()
    r = run(sim_for(a.scenario, a.seed, a.days, a.customers), SplitSpec(a.label_cut), a.out, a.scenario, a.mlflow_uri,
            model_dir=a.model_dir)  # fmt: skip
    print(json.dumps(r["metrics"], indent=2))


if __name__ == "__main__":
    main()
