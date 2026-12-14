"""A calibrated LightGBM scorer that can be saved as two plain files (no pickle) and loaded anywhere."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.isotonic import IsotonicRegression

from fraudrt.features import FEATURE_NAMES

MODEL_FILE = "model.txt"
CALIB_FILE = "calibration.json"
FloatArray = NDArray[np.float64]


@dataclass
class FraudModel:
    booster: lgb.Booster
    calib_x: list[float]  # isotonic mapping: raw score -> calibrated probability (piecewise linear)
    calib_y: list[float]
    threshold: float = 0.5
    version: str = "unversioned"

    def raw(self, x: pd.DataFrame) -> FloatArray:
        return np.asarray(self.booster.predict(x[FEATURE_NAMES]), dtype=np.float64)

    def score_row(self, feats: dict[str, float]) -> float:
        """Calibrated probability for one feature dict (the serving path; avoids building a DataFrame)."""
        x = np.array([[feats[n] for n in FEATURE_NAMES]], dtype=np.float64)
        return float(self.calibrate(np.asarray(self.booster.predict(x), dtype=np.float64))[0])

    def calibrate(self, raw: FloatArray) -> FloatArray:
        return np.interp(raw, self.calib_x, self.calib_y)

    def predict_proba(self, x: pd.DataFrame) -> FloatArray:
        return self.calibrate(self.raw(x))

    def contributions(self, x: pd.DataFrame) -> pd.DataFrame:
        """Per-feature log-odds contributions (last column of LightGBM output is the bias, dropped)."""
        c = np.asarray(self.booster.predict(x[FEATURE_NAMES], pred_contrib=True))
        return pd.DataFrame(c[:, :-1], columns=FEATURE_NAMES, index=x.index)

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(path / MODEL_FILE))
        meta = {"x": self.calib_x, "y": self.calib_y, "threshold": self.threshold, "version": self.version,
                "features": FEATURE_NAMES}  # fmt: skip
        (path / CALIB_FILE).write_text(json.dumps(meta))

    @classmethod
    def load(cls, path: Path) -> FraudModel:
        meta = json.loads((path / CALIB_FILE).read_text())
        if meta["features"] != FEATURE_NAMES:
            raise ValueError("model was trained on a different feature list")
        booster = lgb.Booster(model_file=str(path / MODEL_FILE))
        return cls(booster, meta["x"], meta["y"], meta["threshold"], meta["version"])


def fit_isotonic(raw: FloatArray, y: FloatArray) -> tuple[list[float], list[float]]:
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(raw, y)
    return [float(v) for v in iso.X_thresholds_], [float(v) for v in iso.y_thresholds_]


# Plain-words names for the UI's "reasons".
REASON_TEXT = {
    "amount": "unusually large amount",
    "category": "merchant category",
    "hour_local": "unusual hour of day",
    "dist_home_km": "far from the cardholder's home",
    "new_device": "device not seen before on this card",
    "new_merchant": "first payment at this merchant",
    "c_n_10m": "many payments on this card in 10 minutes",
    "c_sum_10m": "high spend on this card in 10 minutes",
    "c_n_1h": "many payments on this card in the last hour",
    "c_sum_1h": "high spend on this card in the last hour",
    "c_n_24h": "many payments on this card in 24 hours",
    "c_sum_24h": "high spend on this card in 24 hours",
    "c_since_last_s": "very short time since the previous payment",
    "c_dist_last_km": "far from the previous payment",
    "c_speed_kmh": "implausible travel speed since the previous payment",
    "c_new_merchant_share_7d": "many first-time merchants this week",
    "c_amount_ratio": "amount far above this card's usual",
    "m_n_1h": "busy merchant in the last hour",
    "m_cards_1h": "many different cards at this merchant in the last hour",
    "m_chargeback_rate": "merchant has a high chargeback rate",
}


def top_reasons(contrib_row: pd.Series, k: int = 3) -> list[str]:
    pos = contrib_row[contrib_row > 0].sort_values(ascending=False).head(k)
    return [REASON_TEXT[str(name)] for name in pos.index]
