"""A calibrated LightGBM scorer that can be saved as two plain files (no pickle) and loaded anywhere."""

from __future__ import annotations

import json
from collections.abc import Mapping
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
    feature_median: dict[str, float] | None = None  # training medians, to say whether a value is high or low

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
                "features": FEATURE_NAMES, "feature_median": self.feature_median}  # fmt: skip
        (path / CALIB_FILE).write_text(json.dumps(meta))

    @classmethod
    def load(cls, path: Path) -> FraudModel:
        meta = json.loads((path / CALIB_FILE).read_text())
        if meta["features"] != FEATURE_NAMES:
            raise ValueError("model was trained on a different feature list")
        booster = lgb.Booster(model_file=str(path / MODEL_FILE))
        return cls(booster, meta["x"], meta["y"], meta["threshold"], meta["version"], meta.get("feature_median"))


def fit_isotonic(raw: FloatArray, y: FloatArray) -> tuple[list[float], list[float]]:
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(raw, y)
    return [float(v) for v in iso.X_thresholds_], [float(v) for v in iso.y_thresholds_]


# Plain words for the UI's "reasons": (text when the value is above the training median, text when it is below).
# A feature can push the score up from either end (a tiny amount is card testing, a huge one is theft), so the
# sentence follows the value, not just the feature name.
REASONS: dict[str, tuple[str, str]] = {
    "amount": ("unusually large amount", "unusually small amount, the size used in card testing"),
    "category": ("merchant category", "merchant category"),
    "hour_local": ("unusual hour of day", "unusual hour of day"),
    "dist_home_km": ("far from the cardholder's home", "unusually close to the cardholder's home"),
    "new_device": ("device not seen before on this card", "device already known on this card"),
    "new_merchant": ("first payment at this merchant", "merchant already used by this card"),
    "c_n_10m": ("many payments on this card in 10 minutes", "fewer payments than usual on this card in 10 minutes"),
    "c_sum_10m": ("high spend on this card in 10 minutes", "low spend on this card in 10 minutes"),
    "c_n_1h": ("many payments on this card in the last hour", "fewer payments than usual this hour"),
    "c_sum_1h": ("high spend on this card in the last hour", "low spend on this card in the last hour"),
    "c_n_24h": ("many payments on this card in 24 hours", "fewer payments than usual on this card in 24 hours"),
    "c_sum_24h": ("high spend on this card in 24 hours", "low spend on this card in 24 hours"),
    "c_since_last_s": ("long time since the previous payment", "very short time since the previous payment"),
    "c_dist_last_km": ("far from the previous payment", "very close to the previous payment"),
    "c_speed_kmh": ("implausible travel speed since the last payment", "unusually slow movement since last payment"),
    "c_new_merchant_share_7d": ("many first-time merchants this week", "few first-time merchants this week"),
    "c_amount_ratio": ("amount far above this card's usual", "amount far below this card's usual"),
    "m_n_1h": ("busy merchant in the last hour", "quiet merchant in the last hour"),
    "m_cards_1h": ("many different cards at this merchant lately", "few different cards at this merchant lately"),
    "m_chargeback_rate": ("merchant has a high chargeback rate", "merchant has a low chargeback rate"),
}  # fmt: skip
# Kept for callers that only know the feature name (the "high" wording).
REASON_TEXT = {k: v[0] for k, v in REASONS.items()}


def _value_text(name: str, v: float) -> str:
    if name == "amount":
        return f" ({v:.2f})"
    if name in ("dist_home_km", "c_dist_last_km"):
        return f" ({v:.0f} km)"
    if name == "c_speed_kmh":
        return f" ({v:.0f} km/h)"
    if name == "hour_local":
        return f" ({int(v):02d}:00)"
    if name == "c_since_last_s":
        return f" ({v:.0f} s)" if v < 600 else f" ({v / 3600:.1f} h)"
    if name in ("new_device", "new_merchant", "category"):
        return ""
    return f" ({v:.3g})"


def reason_text(name: str, value: float | None, median: float | None) -> str:
    """One reason, worded for the direction of the value against the training median, with the value shown."""
    high, low = REASONS[name]
    if value is None or value != value:  # missing value: say what the model did, without a direction
        return high if high == low else f"{high.split(' (')[0]} (value missing)"
    if median is not None and value == median and high != low:  # at the median there is no direction to claim
        return high.split(" (")[0] + _value_text(name, value) + " (typical)"
    below = median is not None and value < median
    text = low if below else high
    return text + _value_text(name, value)


def top_reasons(
    contrib_row: pd.Series,
    feats: Mapping[str, float] | None = None,
    medians: Mapping[str, float] | None = None,
    k: int = 3,
) -> list[str]:
    """The k features pushing the score up most. With `feats` and `medians` the wording follows the value."""
    pos = contrib_row[contrib_row > 0].sort_values(ascending=False).head(k)
    if feats is None:
        return [REASON_TEXT[str(name)] for name in pos.index]
    return [reason_text(str(n), feats.get(str(n)), (medians or {}).get(str(n))) for n in pos.index]
