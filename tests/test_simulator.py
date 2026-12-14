import numpy as np
import pandas as pd
import pytest

from fraudrt.simulator import DAY, SimConfig, drift_schedule, generate, known_labels


@pytest.fixture(scope="module")
def data():
    return generate(SimConfig(seed=3, n_customers=1500, days=50))


def test_deterministic_for_seed():
    a = generate(SimConfig(seed=5, n_customers=300, days=20))
    b = generate(SimConfig(seed=5, n_customers=300, days=20))
    pd.testing.assert_frame_equal(a.payments, b.payments)
    pd.testing.assert_frame_equal(a.labels, b.labels)
    c = generate(SimConfig(seed=6, n_customers=300, days=20))
    assert len(c.payments) != len(a.payments) or not a.payments.equals(c.payments)


def test_stream_is_in_arrival_order_with_unique_offsets(data):
    p = data.payments
    assert (np.diff(p["arrival_time"].to_numpy()) >= 0).all()
    assert (p["offset"].to_numpy() == np.arange(len(p))).all()
    assert p["payment_id"].is_unique
    assert (p["arrival_time"] >= p["event_time"]).all()


def test_stream_hides_truth(data):
    assert "is_fraud" not in data.stream.columns and "pattern" not in data.stream.columns


def test_fraud_rate_is_small_but_present(data):
    rate = data.payments["is_fraud"].mean()
    assert 0.002 < rate < 0.03


def test_all_three_patterns_present_in_baseline(data):
    assert set(data.payments["pattern"].unique()) >= {"card_testing", "account_takeover", "merchant_compromise"}


def test_out_of_order_share_matches_parameters(data):
    p = data.payments
    # a payment is out of order if an earlier-arrived payment has a later event time
    running_max = p["event_time"].cummax().shift(1)
    ooo = (p["event_time"] < running_max).mean()
    assert 0.02 < ooo < 0.5
    delay = p["arrival_time"] - p["event_time"]
    assert 0.001 < (delay > 3600).mean() < 0.006  # very late share is 0.002
    assert 0.02 < ((delay > 60) & (delay <= 1800)).mean() < 0.045  # late share is 0.03


def test_label_delay_distribution(data):
    p = data.payments.set_index("payment_id")
    lab = data.labels
    arr = p.loc[lab["payment_id"], "arrival_time"].to_numpy()
    days = (lab["report_time"].to_numpy() - arr) / DAY
    assert 2.0 < np.median(days) < 4.5  # configured median 3
    assert days.max() <= 60.0 + 1e-6


def test_unreported_and_false_labels(data):
    p = data.payments.set_index("payment_id")
    lab = data.labels
    fraud_ids = set(p.index[p["is_fraud"]])
    labelled = set(lab["payment_id"])
    reported_share = len(fraud_ids & labelled) / len(fraud_ids)
    assert 0.8 < reported_share < 0.97  # 10% unreported
    assert len(labelled - fraud_ids) > 0  # some false disputes


def test_known_labels_respect_report_time(data):
    cut = 20 * DAY
    k = known_labels(data, cut)
    assert (k["report_time"] <= cut).all()
    assert len(k) < len(data.labels)


def test_scheduled_pattern_change():
    d = generate(SimConfig(seed=2, n_customers=2000, days=60, schedule=drift_schedule(60, 30)))
    p = d.payments[d.payments["is_fraud"]]
    day = p["event_time"] / DAY
    ato_before = ((p["pattern"] == "account_takeover") & (day < 30)).sum()
    ato_after = ((p["pattern"] == "account_takeover") & (day >= 30)).sum()
    ct_after = ((p["pattern"] == "card_testing") & (day >= 31)).sum()
    assert ato_after > 5 * max(ato_before, 1)
    assert ct_after == 0


def test_merchant_compromise_hits_cards_that_used_the_merchant(data):
    p = data.payments
    mc = p[p["pattern"] == "merchant_compromise"]
    assert len(mc) > 0
    legit = p[~p["is_fraud"]]
    victims = set(mc["card_id"])
    assert victims <= set(legit["card_id"])


def test_unknown_pattern_rejected():
    from fraudrt.simulator import PatternWindow

    with pytest.raises(ValueError):
        generate(SimConfig(n_customers=50, days=5, schedule=(PatternWindow("nope", 0, 5, 1.0),)))
