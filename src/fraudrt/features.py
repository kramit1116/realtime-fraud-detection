"""Feature definitions shared by the stream processor and the offline training-set builder.

Both sides call exactly these functions on the same sequence of records, in the same order, so a feature
value cannot differ between training and serving. The order is the ingress log order (see docs/design.md,
section 2): point in time means "what had arrived before this payment", not "what happened before it".

State is plain JSON-friendly dicts (lists, floats, ints) so the stream processor can keep it in its own
state store without a custom serializer.
"""

from __future__ import annotations

import math
from bisect import bisect_right, insort
from typing import Any

import numpy as np
import pandas as pd

from fraudrt.simulator import SimData

GRACE_S = 300.0  # a payment this much older (event time) than its key's watermark is "late"
CARD_RETENTION_S = 7 * 86_400.0
MERCHANT_RETENTION_S = 3_600.0
NEW_MERCHANT_AFTER_S = 30 * 86_400.0
MEDIAN_WINDOW = 30
MERCHANT_PRIOR_RATE = 0.005
MERCHANT_PRIOR_WEIGHT = 50.0

CARD_FEATURES = [
    "c_n_10m", "c_sum_10m", "c_n_1h", "c_sum_1h", "c_n_24h", "c_sum_24h",
    "c_since_last_s", "c_dist_last_km", "c_speed_kmh", "c_new_merchant_share_7d",
    "c_amount_ratio",
]  # fmt: skip
MERCHANT_FEATURES = ["m_n_1h", "m_cards_1h", "m_chargeback_rate"]
STATIC_FEATURES = ["amount", "category", "hour_local", "dist_home_km", "new_device", "new_merchant"]
FEATURE_NAMES = STATIC_FEATURES + CARD_FEATURES + MERCHANT_FEATURES

KIND_PAYMENT = "payment"
KIND_LABEL = "label"


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p = math.pi / 180
    a = (
        math.sin((lat2 - lat1) * p / 2) ** 2
        + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lon2 - lon1) * p / 2) ** 2
    )
    return 12742.0 * math.asin(math.sqrt(a))


def new_card_state() -> dict[str, Any]:
    return {"wm": -1.0, "events": [], "devices": {}, "merchants": {}}


def new_merchant_state() -> dict[str, Any]:
    return {"wm": -1.0, "events": [], "n": 0, "cb": 0}


def _is_late(state: dict[str, Any], t: float, grace: float) -> bool:
    return bool(state["wm"] >= 0 and t < state["wm"] - grace)


def merchant_label(state: dict[str, Any]) -> None:
    """A chargeback became known for a payment at this merchant."""
    state["cb"] += 1


def merchant_step(state: dict[str, Any], ev: dict[str, Any], grace: float = GRACE_S) -> tuple[dict[str, float], bool]:
    """Read merchant features for payment `ev`, then add it to the merchant's state. Returns (features, late)."""
    t = float(ev["event_time"])
    late = _is_late(state, t, grace)
    events = state["events"]
    lo = bisect_right(events, t - 3600.0, key=lambda e: e[0])
    hi = bisect_right(events, t, key=lambda e: e[0])
    window = events[lo:hi]
    feats = {
        "m_n_1h": float(len(window)),
        "m_cards_1h": float(len({e[1] for e in window})),
        "m_chargeback_rate": (state["cb"] + MERCHANT_PRIOR_RATE * MERCHANT_PRIOR_WEIGHT)
        / (state["n"] + MERCHANT_PRIOR_WEIGHT),
    }
    state["n"] += 1
    if not late:
        insort(events, [t, int(ev["card_id"])], key=lambda e: e[0])
        state["wm"] = max(state["wm"], t)
        cut = bisect_right(events, state["wm"] - MERCHANT_RETENTION_S - grace, key=lambda e: e[0])
        del events[:cut]
    return feats, late


def card_step(
    state: dict[str, Any], ev: dict[str, Any], merchant_feats: dict[str, float], grace: float = GRACE_S
) -> tuple[dict[str, float], bool]:
    """Compute the feature vector for payment `ev`, then add it to the card's state."""
    t = float(ev["event_time"])
    amount = float(ev["amount"])
    mid = int(ev["merchant_id"])
    dev = int(ev["device_id"])
    late = _is_late(state, t, grace)
    events = state["events"]
    hi = bisect_right(events, t, key=lambda e: e[0])

    def window(w: float) -> list[list[float]]:
        out: list[list[float]] = events[bisect_right(events, t - w, key=lambda e: e[0]) : hi]
        return out

    w10, w1h, w24 = window(600.0), window(3600.0), window(86_400.0)
    last = events[hi - 1] if hi else None
    nan = float("nan")
    since = t - last[0] if last else nan
    dist = haversine_km(last[2], last[3], float(ev["lat"]), float(ev["lon"])) if last else nan
    speed = dist / max(since, 60.0) * 3600.0 if last else nan
    w7 = events[bisect_right(events, t - CARD_RETENTION_S, key=lambda e: e[0]) : hi]
    share_new = sum(e[4] for e in w7) / len(w7) if w7 else nan
    recent = [e[1] for e in events[max(0, hi - MEDIAN_WINDOW) : hi]]
    ratio = amount / float(np.median(recent)) if recent else nan

    seen = state["merchants"].get(str(mid))
    new_merchant = 1.0 if (seen is None or t - seen > NEW_MERCHANT_AFTER_S) else 0.0
    feats: dict[str, float] = {
        "amount": amount,
        "category": float(ev["category"]),
        "hour_local": (t / 3600.0 + float(ev["home_lon"]) / 15.0) % 24.0,
        "dist_home_km": haversine_km(float(ev["home_lat"]), float(ev["home_lon"]), float(ev["lat"]), float(ev["lon"])),
        "new_device": 0.0 if str(dev) in state["devices"] else 1.0,
        "new_merchant": new_merchant,
        "c_n_10m": float(len(w10)),
        "c_sum_10m": float(sum(e[1] for e in w10)),
        "c_n_1h": float(len(w1h)),
        "c_sum_1h": float(sum(e[1] for e in w1h)),
        "c_n_24h": float(len(w24)),
        "c_sum_24h": float(sum(e[1] for e in w24)),
        "c_since_last_s": since,
        "c_dist_last_km": dist,
        "c_speed_kmh": speed,
        "c_new_merchant_share_7d": share_new,
        "c_amount_ratio": ratio,
        **merchant_feats,
    }

    if not late:
        insort(events, [t, amount, float(ev["lat"]), float(ev["lon"]), new_merchant], key=lambda e: e[0])
        state["wm"] = max(state["wm"], t)
        state["devices"].setdefault(str(dev), t)
        state["merchants"][str(mid)] = max(t, state["merchants"].get(str(mid), t))
        cut = bisect_right(events, state["wm"] - CARD_RETENTION_S - grace, key=lambda e: e[0])
        del events[:cut]
        if len(state["merchants"]) > 200:
            horizon = state["wm"] - NEW_MERCHANT_AFTER_S
            state["merchants"] = {k: v for k, v in state["merchants"].items() if v >= horizon}
    return feats, late


def build_log(data: SimData) -> list[dict[str, Any]]:
    """The ingress log: payments (at arrival time) and chargeback reports (at report time), one order.

    On equal times a payment comes before a label, so a payment never sees a label reported at its own
    arrival instant.
    """
    p = data.stream
    merchant_of = dict(zip(p["payment_id"].to_numpy(), p["merchant_id"].to_numpy(), strict=True))
    recs: list[tuple[float, int, int, dict[str, Any]]] = []
    for rec_in in p.to_dict("records"):
        row: dict[str, Any] = {str(k): v for k, v in rec_in.items()}
        row["kind"] = KIND_PAYMENT
        recs.append((float(row["arrival_time"]), 0, int(row["offset"]), row))
    for pid, rt in zip(data.labels["payment_id"].to_numpy(), data.labels["report_time"].to_numpy(), strict=True):
        rec = {
            "kind": KIND_LABEL,
            "payment_id": int(pid),
            "merchant_id": int(merchant_of[pid]),
            "report_time": float(rt),
        }
        recs.append((float(rt), 1, int(pid), rec))
    recs.sort(key=lambda r: (r[0], r[1], r[2]))
    return [r[3] for r in recs]


class FeatureEngine:
    """Applies the shared step functions over a log. The stream app wraps the same functions with its own
    state store; this class keeps the state in memory for offline replay and tests."""

    def __init__(self, grace: float = GRACE_S) -> None:
        self.grace = grace
        self.cards: dict[int, dict[str, Any]] = {}
        self.merchants: dict[int, dict[str, Any]] = {}

    def process(self, rec: dict[str, Any]) -> tuple[dict[str, float], bool] | None:
        mid = int(rec["merchant_id"])
        mstate = self.merchants.setdefault(mid, new_merchant_state())
        if rec["kind"] == KIND_LABEL:
            merchant_label(mstate)
            return None
        mfeats, mlate = merchant_step(mstate, rec, self.grace)
        cstate = self.cards.setdefault(int(rec["card_id"]), new_card_state())
        feats, clate = card_step(cstate, rec, mfeats, self.grace)
        return feats, (clate or mlate)


def replay(data: SimData, grace: float = GRACE_S) -> pd.DataFrame:
    """Offline feature table, one row per payment, indexed by payment_id, in ingress order."""
    eng = FeatureEngine(grace)
    ids: list[int] = []
    rows: list[dict[str, float]] = []
    late: list[bool] = []
    for rec in build_log(data):
        out = eng.process(rec)
        if out is not None:
            ids.append(int(rec["payment_id"]))
            rows.append(out[0])
            late.append(out[1])
    df = pd.DataFrame(rows, index=pd.Index(ids, name="payment_id"), columns=FEATURE_NAMES)
    df["late"] = late
    return df
