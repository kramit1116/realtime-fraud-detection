from __future__ import annotations

import lightgbm as lgb
import numpy as np

from fraudrt.features import FEATURE_NAMES
from fraudrt.model import FraudModel


def tiny_model(version: str, threshold: float = 0.5, flip: bool = False) -> FraudModel:
    """A small model that alerts when the first feature is large (or small, when `flip`)."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, len(FEATURE_NAMES)))
    y = ((x[:, 0] < -1) if flip else (x[:, 0] > 1)).astype(int)
    ds = lgb.Dataset(x, y, feature_name=FEATURE_NAMES)
    b = lgb.train({"objective": "binary", "verbose": -1, "num_leaves": 4}, ds, 10)
    return FraudModel(b, [0.0, 1.0], [0.0, 1.0], threshold=threshold, version=version)


def feats(first: float = 0.0) -> dict[str, float]:
    f = {n: 0.0 for n in FEATURE_NAMES}
    f[FEATURE_NAMES[0]] = first
    return f


REC = {"payment_id": 1, "card_id": 1, "merchant_id": 1, "event_time": 1.0, "arrival_time": 1.0, "amount": 5.0}
