"""The baseline a fraud team would start with: a few hand-written rules, thresholds tuned on the training period."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product

import numpy as np
import pandas as pd
from numpy.typing import NDArray


@dataclass(frozen=True)
class RuleParams:
    amount_limit: float = 400.0
    burst_count: float = 4.0  # payments in 10 minutes
    speed_kmh: float = 900.0
    min_hits: int = 1

    def as_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items()}


def rule_hits(x: pd.DataFrame, p: RuleParams) -> NDArray[np.int64]:
    """Number of rules triggered per payment."""
    big = x["amount"] > p.amount_limit
    burst = x["c_n_10m"] >= p.burst_count
    jump = (x["c_speed_kmh"] > p.speed_kmh) & (x["c_dist_last_km"] > 300)
    new_dev_big = (x["new_device"] == 1.0) & (x["c_amount_ratio"] > 5)
    night_new = (x["new_merchant"] == 1.0) & ((x["hour_local"] < 5) | (x["hour_local"] > 23.0))
    hits = big.astype(int) + burst.astype(int) + jump.astype(int) + new_dev_big.astype(int) + night_new.astype(int)
    return np.asarray(hits.to_numpy(), dtype=np.int64)


def rule_alerts(x: pd.DataFrame, p: RuleParams) -> NDArray[np.bool_]:
    return np.asarray(rule_hits(x, p) >= p.min_hits)


def rule_score(x: pd.DataFrame, p: RuleParams) -> NDArray[np.float64]:
    """Rules give a count, so ties are broken by amount (the analyst looks at the biggest first)."""
    return np.asarray(rule_hits(x, p) + np.minimum(x["amount"].to_numpy(), 1e5) / 1e6, dtype=np.float64)


def tune(x: pd.DataFrame, fraud: NDArray[np.bool_], amount: NDArray[np.float64], review_cost: float) -> RuleParams:
    """Grid search the rule thresholds for the lowest cost on the training period."""
    best: tuple[float, RuleParams] | None = None
    for lim, burst, speed, hits in product((150, 250, 400, 700), (3, 4, 6), (600, 900, 1500), (1, 2)):
        p = RuleParams(float(lim), float(burst), float(speed), hits)
        a = rule_alerts(x, p)
        cost = float(amount[fraud & ~a].sum() + review_cost * a.sum())
        if best is None or cost < best[0]:
            best = (cost, p)
    assert best is not None
    return best[1]
