"""Drift (PSI), delayed-label metrics and the numbers the monitor publishes.

Everything here works on plain DataFrames of decisions, so the same code runs on rows read from Postgres, in the
scenario run and in tests. Drift needs no labels; label metrics only use payments old enough to have most of
their chargebacks, and every window says how complete its labels are expected to be.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from fraudrt import evaluation as ev
from fraudrt.features import FEATURE_NAMES
from fraudrt.simulator import DAY, SimConfig

EPS = 1e-4
BINS = 10
PSI_WARN = 0.10  # common rule of thumb: below 0.1 stable, 0.1 to 0.25 moderate, above 0.25 large
PSI_ALARM = 0.25
# Features that grow with the age of the system, not with fraud: the merchant chargeback rate rises as chargebacks
# arrive, and the share of new merchants falls as cards build history. A short simulation never reaches a steady
# state, so these two would alarm forever (PSI above 4 on an unchanged world, see docs/design.md section 10).
# They are still reported, but left out of `max_psi`.
HISTORY_FEATURES = ("c_new_merchant_share_7d", "m_chargeback_rate")
F64 = NDArray[np.float64]


@dataclass
class Reference:
    """Binned distribution of every feature and of the score on the training period."""

    edges: dict[str, list[float]]
    props: dict[str, list[float]]  # last entry of each list is the share of missing values
    alert_rate: float
    n: int

    def save(self, path: Path) -> None:
        d = {"edges": self.edges, "props": self.props, "alert_rate": self.alert_rate, "n": self.n}
        path.write_text(json.dumps(d))

    @classmethod
    def load(cls, path: Path) -> Reference:
        d = json.loads(path.read_text())
        return cls(d["edges"], d["props"], d["alert_rate"], d["n"])


def _counts(values: F64, edges: list[float]) -> F64:
    """Counts per bin (len(edges)+1 bins) and a last bin for NaN."""
    nan = np.isnan(values)
    idx = np.searchsorted(np.asarray(edges), values[~nan], side="right")
    c = np.bincount(idx, minlength=len(edges) + 1).astype(np.float64)
    return np.asarray(np.r_[c, float(nan.sum())], dtype=np.float64)


def build_reference(df: pd.DataFrame, alert_rate: float, bins: int = BINS) -> Reference:
    """`df` has the feature columns and a `score` column (the training period, scored by the model)."""
    edges: dict[str, list[float]] = {}
    props: dict[str, list[float]] = {}
    for col in [*FEATURE_NAMES, "score"]:
        v = df[col].to_numpy(dtype=np.float64)
        ok = v[~np.isnan(v)]
        e = sorted({float(x) for x in np.quantile(ok, np.linspace(0, 1, bins + 1)[1:-1])}) if len(ok) else []
        c = _counts(v, e)
        edges[col], props[col] = e, [float(x) for x in c / c.sum()]
    return Reference(edges, props, alert_rate, len(df))


def psi(expected: F64, actual: F64) -> float:
    """Population stability index between two bin-share vectors."""
    e = np.clip(expected, EPS, None)
    a = np.clip(actual, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift_report(ref: Reference, df: pd.DataFrame) -> dict[str, Any]:
    """PSI of each feature and of the score for one window of decisions, plus the alert rate."""
    out: dict[str, Any] = {"n": len(df), "psi": {}}
    if len(df) == 0:
        return {**out, "score_psi": 0.0, "max_psi": 0.0, "max_feature": None, "alert_rate": float("nan")}
    for col in FEATURE_NAMES:
        c = _counts(df[col].to_numpy(dtype=np.float64), ref.edges[col])
        out["psi"][col] = psi(np.asarray(ref.props[col]), c / c.sum())
    c = _counts(df["score"].to_numpy(dtype=np.float64), ref.edges["score"])
    out["score_psi"] = psi(np.asarray(ref.props["score"]), c / c.sum())
    judged = {k: v for k, v in out["psi"].items() if k not in HISTORY_FEATURES}
    top = max(judged, key=judged.__getitem__)
    out.update(max_feature=top, max_psi=judged[top], alert_rate=float(df["alert"].mean()))
    return out


def expected_label_share(age_days: float, cfg: SimConfig) -> float:
    """Share of all fraud that has been reported `age_days` after the payment, from the simulator's settings:
    the reported share of fraud times the log-normal delay CDF (capped at the maximum delay)."""
    if age_days <= 0:
        return 0.0
    age = min(age_days, cfg.label_delay_max_days)
    z = (math.log(age) - math.log(cfg.label_delay_median_days)) / cfg.label_delay_sigma
    return (1.0 - cfg.unreported_fraud_share) * 0.5 * (1.0 + math.erf(z / math.sqrt(2)))


def matured_metrics(
    decisions: pd.DataFrame, labelled_ids: set[int], now: float, cfg: SimConfig, maturity_days: float,
    budget_rate: float,
) -> dict[str, Any]:  # fmt: skip
    """PR-AUC and recall at the alert budget on payments at least `maturity_days` old, using only the
    chargebacks known at `now`. Fraud still unreported counts as legitimate, so numbers are a floor, and
    `label_completeness` says how far from complete they still are."""
    old = decisions[decisions["arrival_time"] <= now - maturity_days * DAY]
    completeness = expected_label_share(maturity_days, cfg) / max(expected_label_share(1e9, cfg), 1e-9)
    base: dict[str, Any] = {"n": len(old), "maturity_days": maturity_days, "label_completeness": completeness}
    y = old["payment_id"].isin(labelled_ids).to_numpy(bool)
    if len(old) == 0 or not y.any():
        return {
            **base,
            "positives": int(y.sum()),
            "pr_auc": float("nan"),
            "recall_at_budget": float("nan"),
            "recall_at_threshold": float("nan"),
        }
    s = old["score"].to_numpy(dtype=np.float64)
    b = ev.at_budget(y, s, budget_rate)
    raised = old["alert"].to_numpy(bool)
    return {
        **base, "positives": int(y.sum()), "pr_auc": ev.pr_auc(y, s), "recall_at_budget": b.recall,
        "precision_at_budget": b.precision,
        "recall_at_threshold": float(np.count_nonzero(raised & y)) / float(np.count_nonzero(y)),
    }  # fmt: skip


def windows(
    decisions: pd.DataFrame, size_s: float, start: float, end: float
) -> list[tuple[float, float, pd.DataFrame]]:
    """Split decisions into consecutive windows of arrival time [t, t + size)."""
    out = []
    t = start
    while t < end:
        m = (decisions["arrival_time"] >= t) & (decisions["arrival_time"] < t + size_s)
        out.append((t, t + size_s, decisions[m]))
        t += size_s
    return out
