"""Metrics: PR-AUC, recall at an alert budget, and money. All accept per-row weights for cluster bootstrap."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]
B = NDArray[np.bool_]


def pr_auc(y: B, score: F64, w: F64 | None = None) -> float:
    """Average precision (step-wise area under the precision-recall curve), ties handled as one group."""
    w = np.ones(len(y)) if w is None else w
    order = np.argsort(-score, kind="stable")
    s, yy, ww = score[order], y[order], w[order]
    tp = np.cumsum(ww * yy)
    seen = np.cumsum(ww)
    last = np.r_[s[1:] != s[:-1], True]  # last row of each group of tied scores
    tp, seen = tp[last], seen[last]
    total_pos = tp[-1]
    if total_pos == 0:
        return float("nan")
    recall = tp / total_pos
    precision = np.divide(tp, seen, out=np.zeros_like(tp), where=seen > 0)
    prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - prev) * precision))


@dataclass(frozen=True)
class BudgetResult:
    recall: float
    precision: float
    alerts: float


def at_budget(y: B, score: F64, budget_rate: float, w: F64 | None = None) -> BudgetResult:
    """Alert on the top `budget_rate` share of payments by score."""
    w = np.ones(len(y)) if w is None else w
    order = np.argsort(-score, kind="stable")
    ww, yy = w[order], y[order]
    k = budget_rate * ww.sum()
    cum = np.cumsum(ww)
    take = np.clip(k - (cum - ww), 0.0, ww) / np.where(ww > 0, ww, 1.0)  # fraction of each row inside budget
    alerts = float((take * ww).sum())
    caught = float((take * ww * yy).sum())
    pos = float((ww * yy).sum())
    return BudgetResult(caught / pos if pos else float("nan"), caught / alerts if alerts else float("nan"), alerts)


def money(y: B, amount: F64, alert: B, review_cost: float, w: F64 | None = None) -> dict[str, float]:
    """Loss = fraud not alerted (its amount) + review cost for every alert. Lower is better."""
    w = np.ones(len(y)) if w is None else w
    missed = float((w * amount * (y & ~alert)).sum())
    caught = float((w * amount * (y & alert)).sum())
    reviews = float((w * alert).sum()) * review_cost
    return {"missed_fraud": missed, "caught_fraud": caught, "review_cost": reviews, "loss": missed + reviews}


def expected_cost_alerts(p: F64, amount: F64, review_cost: float, max_alert_rate: float | None = None) -> B:
    """Alert when the expected loss from not alerting (probability times amount) exceeds the review cost.

    With a calibrated probability this is the loss-minimising rule payment by payment, so it alerts on a
    large amount at a low score and skips a tiny amount at a high one. The deployed rule is a single
    probability threshold; this one is reported next to it (`training.evaluate`).

    `max_alert_rate` caps the share of payments alerted (analyst capacity): only the largest expected losses
    inside the cap are kept, which is the fair comparison with a threshold that was fitted under the same cap.
    """
    expected = p * amount
    alert = np.asarray(expected >= review_cost, dtype=bool)
    if max_alert_rate is not None:
        k = int(max_alert_rate * len(p))
        if alert.sum() > k:
            cut = np.sort(expected)[::-1][k - 1] if k > 0 else np.inf
            alert &= expected >= cut
    return alert


def cost_threshold(
    y: B, amount: F64, p: F64, review_cost: float, max_alert_rate: float | None = None
) -> tuple[float, float]:
    """Probability threshold with the lowest loss; optionally forced up to respect an alert budget."""
    order = np.argsort(-p, kind="stable")
    ps, ys, am = p[order], y[order], amount[order]
    caught_cum = np.cumsum(am * ys)
    alerts = np.arange(1, len(p) + 1)
    loss = (am * ys).sum() - caught_cum + review_cost * alerts
    loss = np.r_[(am * ys).sum(), loss]  # zero alerts first
    k = int(np.argmin(loss))
    if max_alert_rate is not None:
        k = min(k, int(max_alert_rate * len(p)))
    if k == 0:
        return 1.0 + 1e-9, float(loss[0])
    return float(ps[k - 1]), float(loss[k])


def cluster_bootstrap(
    groups: NDArray[np.int64], stat: Callable[[F64], float], n: int = 200, seed: int = 0
) -> tuple[float, float]:
    """95% interval of `stat(weights)` when whole groups (cards) are resampled."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    vals = []
    for _ in range(n):
        counts = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        v = stat(counts[inv].astype(np.float64))
        if not np.isnan(v):
            vals.append(v)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)
