"""Seeded card-payment simulator with scheduled, changing fraud patterns.

Time is in seconds from the simulation start. Everything is a pure function of `SimConfig`.
See docs/simulator.md for every parameter and what it models.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DAY = 86_400.0

CATEGORIES = ["grocery", "restaurant", "fuel", "travel", "electronics", "jewelry", "online", "pharmacy"]
# Typical amount multiplier per category.
CATEGORY_SCALE = np.array([1.0, 0.8, 1.1, 4.0, 5.0, 8.0, 1.5, 0.7])
RISKY = [CATEGORIES.index(c) for c in ("electronics", "jewelry", "online")]
ONLINE = CATEGORIES.index("online")

PATTERNS = ("card_testing", "account_takeover", "merchant_compromise")

# (name, lat, lon): twenty cities; customers and most merchants live in one city.
CITIES = np.array(
    [
        (40.7, -74.0),
        (34.1, -118.2),
        (41.9, -87.6),
        (29.8, -95.4),
        (33.4, -112.1),
        (39.9, -75.2),
        (29.4, -98.5),
        (32.7, -117.2),
        (32.8, -96.8),
        (37.3, -121.9),
        (47.6, -122.3),
        (39.7, -105.0),
        (42.4, -71.1),
        (33.7, -84.4),
        (25.8, -80.2),
        (44.9, -93.3),
        (36.2, -86.8),
        (38.9, -77.0),
        (45.5, -122.7),
        (35.2, -80.8),
    ]
)


@dataclass(frozen=True)
class PatternWindow:
    """Fraud pattern `name` runs from `start_day` to `end_day` (exclusive) at `rate` per 1000
    cards per day (for merchant_compromise: breached merchants per 100 merchants over the window)."""

    name: str
    start_day: float
    end_day: float
    rate: float


def baseline_schedule(days: int) -> tuple[PatternWindow, ...]:
    return (
        PatternWindow("card_testing", 0, days, 0.6),
        PatternWindow("account_takeover", 0, days, 0.4),
        PatternWindow("merchant_compromise", 0, days, 3.0),
    )


def drift_schedule(days: int, change_day: float) -> tuple[PatternWindow, ...]:
    """Card testing stops and account takeover jumps at `change_day`; the model must adapt."""
    return (
        PatternWindow("card_testing", 0, change_day, 1.2),
        PatternWindow("account_takeover", 0, change_day, 0.1),
        PatternWindow("account_takeover", change_day, days, 1.6),
        PatternWindow("merchant_compromise", 0, days, 2.0),
    )


@dataclass(frozen=True)
class SimConfig:
    seed: int = 7
    n_customers: int = 2000
    n_merchants: int = 400
    days: int = 60
    tx_per_card_day: float = 1.2
    schedule: tuple[PatternWindow, ...] = ()
    # labels
    label_delay_median_days: float = 3.0
    label_delay_sigma: float = 0.9
    label_delay_max_days: float = 60.0
    unreported_fraud_share: float = 0.10
    false_dispute_rate: float = 0.0004
    # event timing
    network_delay_mean_s: float = 2.0
    late_share: float = 0.03  # delayed 1 to 30 minutes
    very_late_share: float = 0.002  # delayed 1 to 6 hours
    # share of legit payments that look unusual (new device, far from home)
    legit_new_device_share: float = 0.02
    legit_travel_share: float = 0.02
    extra: dict[str, float] = field(default_factory=dict, hash=False, compare=False)

    def resolved_schedule(self) -> tuple[PatternWindow, ...]:
        return self.schedule or baseline_schedule(self.days)


@dataclass
class SimData:
    payments: pd.DataFrame  # one row per payment, in arrival order, with hidden truth columns
    labels: pd.DataFrame  # payment_id, report_time (what the issuer eventually learns)
    config: SimConfig

    @property
    def stream(self) -> pd.DataFrame:
        """Only what the issuer sees at payment time."""
        return self.payments[STREAM_COLUMNS]


STREAM_COLUMNS = [
    "offset",
    "payment_id",
    "card_id",
    "merchant_id",
    "event_time",
    "arrival_time",
    "amount",
    "lat",
    "lon",
    "category",
    "device_id",
    "home_lat",
    "home_lon",
]


def _haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return np.asarray(12742.0 * np.arcsin(np.sqrt(a)))


def generate(cfg: SimConfig) -> SimData:
    ss = np.random.SeedSequence(cfg.seed)
    r_world, r_legit, r_fraud, r_label, r_time = (np.random.default_rng(s) for s in ss.spawn(5))
    n_c, n_m = cfg.n_customers, cfg.n_merchants

    # ---- world -------------------------------------------------------------------------
    m_city = r_world.integers(0, len(CITIES), n_m)
    m_cat = r_world.choice(len(CATEGORIES), n_m, p=[0.28, 0.2, 0.1, 0.05, 0.07, 0.03, 0.2, 0.07])
    m_lat = CITIES[m_city, 0] + r_world.normal(0, 0.15, n_m)
    m_lon = CITIES[m_city, 1] + r_world.normal(0, 0.15, n_m)
    # online merchants are registered in a random city: location says little
    online = m_cat == ONLINE
    anywhere = r_world.integers(0, len(CITIES), n_m)
    m_lat = np.where(online, CITIES[anywhere, 0], m_lat)
    m_lon = np.where(online, CITIES[anywhere, 1], m_lon)

    c_city = r_world.integers(0, len(CITIES), n_c)
    c_lat = CITIES[c_city, 0] + r_world.normal(0, 0.1, n_c)
    c_lon = CITIES[c_city, 1] + r_world.normal(0, 0.1, n_c)
    c_rate = cfg.tx_per_card_day * r_world.lognormal(0, 0.6, n_c)
    c_amount = 25 * r_world.lognormal(0, 0.5, n_c)
    c_hour = r_world.uniform(10, 20, n_c)  # preferred hour of day
    # favourite merchants: local ones first
    local = [np.flatnonzero(m_city == c) for c in range(len(CITIES))]
    n_fav = 12
    favs = np.empty((n_c, n_fav), dtype=np.int64)
    for i in range(n_c):
        pool = local[c_city[i]]
        favs[i] = r_world.choice(pool if len(pool) else np.arange(n_m), n_fav)

    # ---- legitimate payments ------------------------------------------------------------
    counts = r_legit.poisson(c_rate * cfg.days)
    card = np.repeat(np.arange(n_c), counts)
    n = len(card)
    day = r_legit.integers(0, cfg.days, n)
    hour = np.clip(r_legit.normal(c_hour[card], 3.5), 0, 23.99)
    t = day * DAY + hour * 3600
    pick_fav = r_legit.random(n) < 0.88
    merch = np.where(pick_fav, favs[card, r_legit.integers(0, n_fav, n)], r_legit.integers(0, n_m, n))
    amount = np.round(np.maximum(1.0, c_amount[card] * CATEGORY_SCALE[m_cat[merch]] * r_legit.lognormal(0, 0.55, n)), 2)
    lat = m_lat[merch].copy()
    lon = m_lon[merch].copy()
    travel = r_legit.random(n) < cfg.legit_travel_share
    far = r_legit.integers(0, len(CITIES), n)
    lat = np.where(travel & ~online[merch], CITIES[far, 0], lat)
    lon = np.where(travel & ~online[merch], CITIES[far, 1], lon)
    new_dev = r_legit.random(n) < cfg.legit_new_device_share
    device = np.where(new_dev, card * 10 + 1 + r_legit.integers(1, 4, n), card * 10)
    legit = pd.DataFrame(
        {
            "card_id": card,
            "merchant_id": merch,
            "event_time": t,
            "amount": amount,
            "lat": lat,
            "lon": lon,
            "device_id": device,
            "is_fraud": False,
            "pattern": "",
        }
    )

    # ---- fraud ------------------------------------------------------------------------
    frames = [legit]
    for w in cfg.resolved_schedule():
        span = max(w.end_day - w.start_day, 0.0)
        if span <= 0:
            continue
        if w.name == "card_testing":
            frames.append(_card_testing(cfg, r_fraud, w, c_lat, c_lon, favs, m_cat, m_lat, m_lon))
        elif w.name == "account_takeover":
            frames.append(_account_takeover(cfg, r_fraud, w, c_amount, m_cat, m_lat, m_lon))
        elif w.name == "merchant_compromise":
            frames.append(_merchant_compromise(cfg, r_fraud, w, legit, m_cat, m_lat, m_lon, c_amount))
        else:
            raise ValueError(f"unknown pattern {w.name!r}")
    allp = pd.concat(frames, ignore_index=True)
    allp = allp[(allp["event_time"] >= 0) & (allp["event_time"] < cfg.days * DAY)]
    allp["category"] = m_cat[allp["merchant_id"].to_numpy()]
    allp["home_lat"] = c_lat[allp["card_id"].to_numpy()]
    allp["home_lon"] = c_lon[allp["card_id"].to_numpy()]

    # ---- arrival: network delay, some late, a few very late ---------------------------
    m = len(allp)
    delay = r_time.exponential(cfg.network_delay_mean_s, m)
    u = r_time.random(m)
    delay = np.where(u < cfg.very_late_share, r_time.uniform(3600, 6 * 3600, m), delay)
    delay = np.where(
        (u >= cfg.very_late_share) & (u < cfg.very_late_share + cfg.late_share),
        r_time.uniform(60, 1800, m),
        delay,
    )
    allp["arrival_time"] = allp["event_time"].to_numpy() + delay
    allp = allp.sort_values(["arrival_time", "card_id", "event_time"], kind="stable").reset_index(drop=True)
    allp["offset"] = np.arange(len(allp))
    allp["payment_id"] = allp["offset"]  # ids follow arrival order: simple, unique, deterministic

    # ---- labels: reported late, some never, some false ---------------------------------
    fraud_idx = allp.index[allp["is_fraud"]].to_numpy()
    reported = r_label.random(len(fraud_idx)) >= cfg.unreported_fraud_share
    false_idx = np.flatnonzero(~allp["is_fraud"].to_numpy())
    false_idx = false_idx[r_label.random(len(false_idx)) < cfg.false_dispute_rate]
    lab_idx = np.concatenate([fraud_idx[reported], false_idx])
    delay_days = np.minimum(
        r_label.lognormal(np.log(cfg.label_delay_median_days), cfg.label_delay_sigma, len(lab_idx)),
        cfg.label_delay_max_days,
    )
    labels = (
        pd.DataFrame(
            {
                "payment_id": allp.loc[lab_idx, "payment_id"].to_numpy(),
                "report_time": allp.loc[lab_idx, "arrival_time"].to_numpy() + delay_days * DAY,
            }
        )
        .sort_values("report_time", kind="stable")
        .reset_index(drop=True)
    )

    cols = STREAM_COLUMNS + ["is_fraud", "pattern"]
    return SimData(payments=allp[cols], labels=labels, config=cfg)


def _starts(rng: np.random.Generator, w: PatternWindow, cfg: SimConfig) -> np.ndarray:
    expected = w.rate * cfg.n_customers / 1000.0 * (w.end_day - w.start_day)
    k = rng.poisson(expected)
    return np.asarray(rng.uniform(w.start_day * DAY, w.end_day * DAY, k))


def _rows(
    card: np.ndarray,
    merch: np.ndarray,
    t: np.ndarray,
    amt: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    dev: np.ndarray,
    pattern: str,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "card_id": card.astype(np.int64),
            "merchant_id": merch.astype(np.int64),
            "event_time": t,
            "amount": np.round(amt, 2),
            "lat": lat,
            "lon": lon,
            "device_id": dev.astype(np.int64),
            "is_fraud": True,
            "pattern": pattern,
        }
    )


def _empty() -> pd.DataFrame:
    e = np.array([])
    return _rows(e, e, e, e, e, e, e, "")


def _card_testing(
    cfg: SimConfig,
    rng: np.random.Generator,
    w: PatternWindow,
    c_lat: np.ndarray,
    c_lon: np.ndarray,
    favs: np.ndarray,
    m_cat: np.ndarray,
    m_lat: np.ndarray,
    m_lon: np.ndarray,
) -> pd.DataFrame:
    """A burst of tiny online payments within minutes, then one large payment."""
    starts = _starts(rng, w, cfg)
    online_m = np.flatnonzero(m_cat == ONLINE)
    parts = []
    for s in starts:
        k = int(rng.integers(4, 11))
        cardid = int(rng.integers(0, cfg.n_customers))
        t = s + np.sort(rng.uniform(0, 300, k + 1))
        merch = rng.choice(online_m, k + 1)
        amt = np.concatenate([rng.uniform(0.5, 3.0, k), [rng.uniform(150, 900)]])
        dev = np.full(k + 1, cardid * 10 + 9)
        parts.append(_rows(np.full(k + 1, cardid), merch, t, amt, m_lat[merch], m_lon[merch], dev, "card_testing"))
    return pd.concat(parts, ignore_index=True) if parts else _empty()


def _account_takeover(
    cfg: SimConfig,
    rng: np.random.Generator,
    w: PatternWindow,
    c_amount: np.ndarray,
    m_cat: np.ndarray,
    m_lat: np.ndarray,
    m_lon: np.ndarray,
) -> pd.DataFrame:
    """New device, far from home, a few large payments at risky merchant types within an hour."""
    starts = _starts(rng, w, cfg)
    risky_m = np.flatnonzero(np.isin(m_cat, RISKY))
    parts = []
    for s in starts:
        k = int(rng.integers(2, 6))
        cardid = int(rng.integers(0, cfg.n_customers))
        t = s + np.sort(rng.uniform(0, 3600, k))
        merch = rng.choice(risky_m, k)
        amt = c_amount[cardid] * rng.uniform(6, 30, k)
        dev = np.full(k, cardid * 10 + 8)
        parts.append(_rows(np.full(k, cardid), merch, t, amt, m_lat[merch], m_lon[merch], dev, "account_takeover"))
    return pd.concat(parts, ignore_index=True) if parts else _empty()


def _merchant_compromise(
    cfg: SimConfig,
    rng: np.random.Generator,
    w: PatternWindow,
    legit: pd.DataFrame,
    m_cat: np.ndarray,
    m_lat: np.ndarray,
    m_lon: np.ndarray,
    c_amount: np.ndarray,
) -> pd.DataFrame:
    """Cards used at a breached merchant are defrauded 3 to 10 days later with moderate online payments."""
    n_breached = max(1, int(round(w.rate * cfg.n_merchants / 100.0)))
    breached = rng.choice(cfg.n_merchants, n_breached, replace=False)
    online_m = np.flatnonzero(m_cat == ONLINE)
    parts = []
    for b in breached:
        b_start = rng.uniform(w.start_day, max(w.start_day + 1, w.end_day - 12)) * DAY
        b_end = b_start + rng.uniform(3, 10) * DAY
        hit = legit[(legit["merchant_id"] == b) & (legit["event_time"] >= b_start) & (legit["event_time"] < b_end)]
        victims = hit[rng.random(len(hit)) < 0.35]
        for cardid, t0 in zip(victims["card_id"], victims["event_time"], strict=True):
            k = int(rng.integers(1, 4))
            t = t0 + rng.uniform(3, 10) * DAY + np.sort(rng.uniform(0, 7200, k))
            merch = rng.choice(online_m, k)
            amt = c_amount[int(cardid)] * rng.uniform(2, 8, k)
            dev = np.full(k, int(cardid) * 10 + 7)
            parts.append(
                _rows(np.full(k, int(cardid)), merch, t, amt, m_lat[merch], m_lon[merch], dev, "merchant_compromise")
            )
    return pd.concat(parts, ignore_index=True) if parts else _empty()


def known_labels(data: SimData, at_time: float) -> pd.DataFrame:
    """Labels the issuer knows at `at_time`: reported (chargeback) by then."""
    lab = data.labels
    return lab[lab["report_time"] <= at_time]
