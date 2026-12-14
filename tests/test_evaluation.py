import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from fraudrt import evaluation as E


def test_pr_auc_matches_sklearn():
    rng = np.random.default_rng(0)
    y = rng.random(2000) < 0.05
    s = rng.random(2000) + y * 0.5
    assert E.pr_auc(y, s) == pytest.approx(average_precision_score(y, s), abs=1e-9)


def test_pr_auc_ties_and_weights():
    y = np.array([1, 0, 1, 0], dtype=bool)
    s = np.array([0.5, 0.5, 0.5, 0.5])
    assert E.pr_auc(y, s) == pytest.approx(0.5)
    # weight 2 on row 0 equals duplicating it
    w = np.array([2.0, 1, 1, 1])
    dup = E.pr_auc(np.r_[y, y[:1]], np.r_[s, s[:1]])
    assert E.pr_auc(y, s, w) == pytest.approx(dup)


def test_perfect_and_worst_ranking():
    y = np.array([1, 1, 0, 0, 0, 0], dtype=bool)
    assert E.pr_auc(y, np.array([9, 8, 1, 1, 1, 1.0])) == pytest.approx(1.0)
    assert E.pr_auc(y, np.array([1, 1, 9, 8, 7, 6.0])) < 0.5


def test_budget_recall():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=bool)
    s = np.array([0.9, 0.8, 0.7, 0.1, 0, 0, 0, 0, 0, 0])
    r = E.at_budget(y, s, 0.2)
    assert (r.recall, r.precision, r.alerts) == (0.5, 0.5, 2.0)


def test_money_and_threshold():
    y = np.array([1, 1, 0, 0], dtype=bool)
    amt = np.array([100.0, 3.0, 50.0, 50.0])
    p = np.array([0.9, 0.8, 0.2, 0.1])
    # alerting the second fraud (3 USD) costs a 5 USD review: not worth it, so only one alert
    thr, loss = E.cost_threshold(y, amt, p, review_cost=5.0)
    assert thr == 0.9 and loss == pytest.approx(3.0 + 5.0)
    m = E.money(y, amt, p >= thr, 5.0)
    assert m["loss"] == pytest.approx(loss) and m["caught_fraud"] == 100.0


def test_threshold_respects_alert_budget():
    rng = np.random.default_rng(1)
    p = rng.random(1000)
    y = rng.random(1000) < p  # calibrated
    amt = np.full(1000, 100.0)
    thr, _ = E.cost_threshold(y, amt, p, 1.0, max_alert_rate=0.05)
    assert (p >= thr).mean() <= 0.05 + 1e-9


def test_cluster_bootstrap_interval_contains_estimate():
    rng = np.random.default_rng(2)
    groups = rng.integers(0, 100, 3000)
    y = rng.random(3000) < 0.1
    s = rng.random(3000) + 0.5 * y
    lo, hi = E.cluster_bootstrap(groups, lambda w: E.pr_auc(y, s, w), n=60)
    assert lo < E.pr_auc(y, s) < hi


def test_expected_cost_rule_is_amount_aware_and_minimises_loss_for_calibrated_scores():
    """Finding 4 of review 1: the alert decision can depend on the amount."""
    import numpy as np

    from fraudrt import evaluation as ev

    p = np.array([0.30, 0.30, 0.02, 0.02, 0.90])
    amount = np.array([2.0, 400.0, 2000.0, 20.0, 3.0])
    got = ev.expected_cost_alerts(p, amount, 5.0)
    assert got.tolist() == [False, True, True, False, False]  # 0.9 x 3 USD is not worth a 5 USD review
    # on calibrated scores it beats a single probability threshold in expected loss
    rng = np.random.default_rng(0)
    n = 200_000
    prob = rng.beta(0.3, 8, n)
    amt = rng.lognormal(3.5, 1.2, n)
    y = rng.random(n) < prob
    rule = ev.money(y, amt, ev.expected_cost_alerts(prob, amt, 5.0), 5.0)["loss"]
    thr, _ = ev.cost_threshold(y, amt, prob, 5.0)
    assert rule <= ev.money(y, amt, prob >= thr, 5.0)["loss"]


def test_expected_cost_rule_respects_an_alert_budget():
    import numpy as np

    from fraudrt import evaluation as ev

    rng = np.random.default_rng(1)
    p = rng.beta(0.5, 6, 10_000)
    amount = rng.lognormal(3.5, 1.2, 10_000)
    free = ev.expected_cost_alerts(p, amount, 5.0)
    capped = ev.expected_cost_alerts(p, amount, 5.0, max_alert_rate=0.005)
    assert free.sum() > 50 and capped.sum() <= 50 and capped.sum() >= 49
    assert not (capped & ~free).any()  # a subset of the unconstrained alerts
    assert (
        amount[capped].min() * p[capped].min() >= 0 and (p * amount)[capped].min() >= (p * amount)[free & ~capped].max()
    )
