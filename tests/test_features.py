import json
import math

import pandas as pd
import pytest

from fraudrt import features as F
from fraudrt.simulator import SimConfig, SimData, generate


def pay(t, card=1, merch=5, amount=10.0, lat=40.0, lon=-74.0, dev=10, cat=0, home=(40.0, -74.0)):
    return {
        "kind": "payment", "payment_id": 0, "card_id": card, "merchant_id": merch, "event_time": t,
        "amount": amount, "lat": lat, "lon": lon, "device_id": dev, "category": cat,
        "home_lat": home[0], "home_lon": home[1],
    }  # fmt: skip


def run(events, grace=F.GRACE_S):
    eng = F.FeatureEngine(grace)
    return [eng.process(e) for e in events]


def test_first_payment_has_no_history():
    ((feats, late),) = run([pay(1000.0)])
    assert not late
    assert feats["c_n_10m"] == 0 and feats["c_sum_24h"] == 0
    assert math.isnan(feats["c_since_last_s"]) and math.isnan(feats["c_amount_ratio"])
    assert feats["new_device"] == 1.0 and feats["new_merchant"] == 1.0


def test_window_edges_are_open_on_the_old_side():
    # previous at t=0; the next at exactly 600s must NOT count it in the 10 minute window, 599.9 must
    a = run([pay(0.0), pay(600.0)])[1][0]
    b = run([pay(0.0), pay(599.9)])[1][0]
    assert a["c_n_10m"] == 0 and a["c_n_1h"] == 1
    assert b["c_n_10m"] == 1


def test_sums_and_counts_over_windows():
    ev = [pay(0, amount=5), pay(100, amount=7), pay(5000, amount=11), pay(5100, amount=1)]
    out = [o[0] for o in run(ev)]
    assert (out[3]["c_n_10m"], out[3]["c_sum_10m"]) == (1, 11)
    assert (out[3]["c_n_1h"], out[3]["c_sum_1h"]) == (1, 11)  # 5100-3600=1500 > 100
    assert (out[3]["c_n_24h"], out[3]["c_sum_24h"]) == (3, 23)


def test_equal_timestamps_count_earlier_arrivals_only():
    out = [o[0] for o in run([pay(100.0, amount=3), pay(100.0, amount=4), pay(100.0, amount=5)])]
    assert [o["c_n_10m"] for o in out] == [0, 1, 2]
    assert out[2]["c_sum_10m"] == 7


def test_distance_and_speed_from_last_payment():
    # New York -> Los Angeles in one hour
    out = run([pay(0, lat=40.7, lon=-74.0), pay(3600, lat=34.1, lon=-118.2)])[1][0]
    assert 3900 < out["c_dist_last_km"] < 4000
    assert out["c_speed_kmh"] == pytest.approx(out["c_dist_last_km"], rel=1e-9)
    # speed uses at least a minute as time, so simultaneous payments do not divide by zero
    same = run([pay(0, lat=40.7, lon=-74.0), pay(0, lat=34.1, lon=-118.2)])[1][0]
    assert math.isfinite(same["c_speed_kmh"])


def test_late_event_is_scored_but_not_added_to_state():
    eng = F.FeatureEngine(grace=300)
    eng.process(pay(10_000.0, amount=50))
    feats, late = eng.process(pay(9_000.0, amount=20)) or (None, None)
    assert late  # 1000s behind a watermark of 10000 > grace of 300
    assert feats["c_n_10m"] == 0  # looks only at state before it
    nxt, _ = eng.process(pay(10_100.0)) or (None, None)
    assert nxt["c_n_10m"] == 1  # the late payment was not added: only the 10_000 one is counted


def test_event_within_grace_is_added_and_ordered_by_event_time():
    eng = F.FeatureEngine(grace=300)
    eng.process(pay(10_000.0, amount=50))
    feats, late = eng.process(pay(9_800.0, amount=20)) or (None, None)
    assert not late
    assert feats["c_n_10m"] == 0  # the 10_000 event is in its future, not its window
    nxt, _ = eng.process(pay(10_050.0)) or (None, None)
    assert nxt["c_n_10m"] == 2 and nxt["c_sum_10m"] == 70


def test_new_merchant_and_new_device_flags():
    out = [o[0] for o in run([pay(0, merch=1, dev=10), pay(100, merch=1, dev=10), pay(200, merch=2, dev=11)])]
    assert out[1]["new_merchant"] == 0.0 and out[1]["new_device"] == 0.0
    assert out[2]["new_merchant"] == 1.0 and out[2]["new_device"] == 1.0
    assert out[2]["c_new_merchant_share_7d"] == pytest.approx(0.5)


def test_merchant_seen_long_ago_counts_as_new_again():
    out = [o[0] for o in run([pay(0, merch=1), pay(31 * 86400, merch=1)])]
    assert out[1]["new_merchant"] == 1.0


def test_amount_ratio_uses_running_median():
    out = [o[0] for o in run([pay(0, amount=10), pay(10, amount=20), pay(20, amount=30), pay(30, amount=40)])]
    assert out[3]["c_amount_ratio"] == pytest.approx(40 / 20)


def test_merchant_velocity_and_distinct_cards():
    ev = [pay(0, card=1, merch=9), pay(10, card=2, merch=9), pay(20, card=2, merch=9), pay(30, card=3, merch=9)]
    last = [o[0] for o in run(ev)][3]
    assert last["m_n_1h"] == 3 and last["m_cards_1h"] == 2


def test_chargeback_rate_only_counts_labels_already_reported():
    eng = F.FeatureEngine()
    before, _ = eng.process(pay(0, merch=7)) or (None, None)
    for _ in range(5):
        eng.process({"kind": "label", "payment_id": 0, "merchant_id": 7, "report_time": 1.0})
    after, _ = eng.process(pay(10, merch=7)) or (None, None)
    assert after["m_chargeback_rate"] > before["m_chargeback_rate"] * 5
    # a label for another merchant does not move this merchant
    eng.process({"kind": "label", "payment_id": 0, "merchant_id": 8, "report_time": 2.0})
    again, _ = eng.process(pay(20, merch=7)) or (None, None)
    assert again["m_chargeback_rate"] < after["m_chargeback_rate"]  # n grew, cb the same


def test_no_label_leakage_in_replay():
    """A payment's merchant chargeback rate must not change if labels reported after its arrival are removed."""
    d = generate(SimConfig(seed=11, n_customers=400, days=25))
    full = F.replay(d)
    # drop every label reported after day 10, recompute: rows arriving before day 10 must be identical
    cut = 10 * 86400.0
    trimmed = SimData(d.payments, d.labels[d.labels["report_time"] <= cut], d.config)
    part = F.replay(trimmed)
    early = d.payments.index[d.payments["arrival_time"] <= cut]
    ids = d.payments.loc[early, "payment_id"].to_numpy()
    pd.testing.assert_series_equal(full.loc[ids, "m_chargeback_rate"], part.loc[ids, "m_chargeback_rate"])
    assert (full["m_chargeback_rate"] != part["m_chargeback_rate"]).any()  # and it is not a vacuous check


def test_a_payment_never_sees_its_own_label():
    d = generate(SimConfig(seed=11, n_customers=200, days=15))
    p = d.payments.set_index("payment_id")
    lab = d.labels
    assert (lab["report_time"].to_numpy() > p.loc[lab["payment_id"], "arrival_time"].to_numpy()).all()


def test_state_is_json_serialisable_and_resumable():
    eng = F.FeatureEngine()
    ev = [pay(i * 50.0, amount=i + 1, merch=i % 3, dev=10 + i % 2) for i in range(30)]
    for e in ev[:15]:
        eng.process(e)
    restored = F.FeatureEngine()
    restored.cards = json.loads(json.dumps({str(k): v for k, v in eng.cards.items()}))
    restored.cards = {int(k): v for k, v in restored.cards.items()}
    restored.merchants = {
        int(k): v for k, v in json.loads(json.dumps({str(k): v for k, v in eng.merchants.items()})).items()
    }
    for e in ev[15:]:
        a = eng.process(e)
        b = restored.process(e)
        assert a is not None and b is not None
        pd.testing.assert_series_equal(pd.Series(a[0]), pd.Series(b[0]))


def test_replay_is_deterministic_and_has_one_row_per_payment():
    d = generate(SimConfig(seed=4, n_customers=300, days=15))
    a, b = F.replay(d), F.replay(d)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == len(d.payments) and a.index.is_unique
    assert list(a.columns) == F.FEATURE_NAMES + ["late"]


def test_state_stays_bounded():
    eng = F.FeatureEngine()
    for i in range(3000):
        eng.process(pay(i * 3600.0, merch=i))
    st = eng.cards[1]
    assert len(st["events"]) < 200  # 7 days of hourly events at most
    assert len(st["merchants"]) <= 30 * 24 + 201  # only the last 30 days are kept once past 200 entries
