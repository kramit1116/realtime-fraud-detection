# fraudrt: real-time card fraud scoring that keeps working as fraud changes

[![CI](https://github.com/kramit1116/realtime-fraud-detection/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/kramit1116/realtime-fraud-detection/actions/workflows/ci.yml)

A small, complete version of a card-fraud system: a stream of payments, features computed in the stream, a model
that scores each payment, an analyst queue, and the monitoring, retraining and release loop around the model.

Everything runs on one machine with Docker Compose and needs no keys. **The data is synthetic** (a documented
simulator, `docs/simulator.md`). Results show that the system works and how it behaves; they do not predict
performance on real card data.

![Analyst queue](docs/screenshots/queue-desktop.png)

## What it does

- **Streaming features.** Per-card windows (10 minutes, 1 hour, 24 hours), distance and implied speed from the last
  payment, new-merchant share, per-merchant velocity and chargeback rate. Late and out-of-order payments are handled.
- **One feature definition.** The stream processor and the offline training-set builder call the same functions
  (`src/fraudrt/features.py`). A test replays 100,000+ payments through Kafka and checks every feature value and score
  against the offline replay.
- **Exactly-once effects.** Quix Streams with Kafka transactions, and an idempotent Postgres sink. A test kills the
  processor with `kill -9` and checks that every payment still has exactly one decision.
- **Model.** LightGBM against a rules baseline whose thresholds are tuned on the training period, isotonic calibration, a
  probability threshold chosen by cost under an alert budget, MLflow tracking and registry (the trainer in the compose
  stack logs to it and registers the first model as `champion`; the processor loads the model files from a shared
  volume). Labels are chargebacks, which arrive days late; training only uses labels known at the cut-off.
- **Operations.** Drift and delayed-label monitoring, a retrain trigger, shadow and canary releases with guards that
  need no labels, automatic rollback, an audit trail. Prometheus, a provisioned Grafana dashboard, JSON logs, health
  endpoints.
- **Analyst UI.** Alert queue sorted by expected loss, reasons in plain words, fraud / not fraud feedback stored
  separately from chargebacks. Works without JavaScript and by keyboard.

## Run it

```
docker compose up --build        # Kafka, Postgres, MLflow, trainer, simulator, processor, sink, UI, monitor, Prometheus, Grafana
# Safe to stop and start again: the simulator only publishes what the topic does not hold, and the sink keeps the
# first decision stored for each payment. To start from nothing: docker compose down -v
```

| What | Where |
|---|---|
| Analyst queue | http://localhost:8000 |
| Grafana dashboard "Fraud scoring overview" (no login) | http://localhost:3000 |
| Processor metrics, monitor report | http://localhost:9101/metrics, http://localhost:9102/report |

The trainer builds the first model (about a minute), then the simulator publishes 60 simulated days as fast as the
processor can take them. CI builds and starts this stack and checks every service; [a run on main](https://github.com/kramit1116/realtime-fraud-detection/actions/runs/49738117665) is green.

Without Docker, for development (needs Python 3.11+, a Kafka broker on `localhost:9092` and Postgres with user, password
and database `fraud`; tests that need them skip when they are absent):

```
make install     # pip install -e '.[dev]'
make check       # ruff, mypy (strict), pytest
make scenario    # the drift, retrain and rollback run below (about a minute, no Kafka needed)
make train       # model against the rules baseline -> results/train_baseline.json (no Kafka)
make bench       # scoring and stream benchmarks -> results/bench_*.json (the stream one needs Kafka up)
```

## Architecture

```
 simulator --> events (1 partition: payments and chargeback reports in arrival order)
                  |
                  v  Quix Streams, exactly-once
        stage 1  merchant features (state per merchant)
                  |  re-keyed by card
        stage 2  card features -> router (champion / canary / shadow) -> decision
                  |                                                       |
                  +--> late-events topic                       decisions topic
                                                                          |
   Postgres <-- sink (read_committed, upsert by payment_id) <-------------+
   decisions, labels, release_audit
        |            |
        |            +--> monitor: PSI, alert rate, matured recall --> Prometheus --> Grafana
        v
   analyst UI (FastAPI, server-rendered)

   offline: replay(log) -> same feature functions -> training set -> LightGBM -> MLflow registry
```

Point in time means arrival order, not event time: a feature for a payment uses exactly what the processor had seen
when the payment was scored, so offline replay follows the recorded arrival order. The cost is that the merchant stage
reads one ordered partition and does not scale out. `docs/design.md` explains this and the other choices.

## Results

All numbers come from files in `results/` (date, commit and hardware are inside each file). Synthetic data, seed 7
unless stated. Intervals are 95% cluster bootstrap by card.

### Model against the rules baseline (`results/train_baseline.json`, 84,738 test payments, 697 fraud, time-split)

| | PR-AUC | Recall at 0.5% alert budget | Precision at that budget | Alerts | Loss, USD (missed fraud + 5 USD per alert) |
|---|---|---|---|---|---|
| Rules (thresholds tuned on the training period) | 0.19 (0.14 to 0.23) | 0.19 | 0.32 | 815 | 46,888 (38,262 to 56,872) |
| LightGBM, calibrated, probability threshold (deployed) | 0.81 (0.76 to 0.85) | 0.59 (0.51 to 0.65) | 0.97 | 649 | 24,806 (19,764 to 31,662) |

Money saved against the rules on the test period: 22,082 USD (17,135 to 27,316). With no alerts at all the loss would
be 97,324 USD. These metrics use the simulator's true fraud flag; scored only against chargebacks that had been reported
by the end of the run, the model's PR-AUC is 0.70, because about 10% of simulated fraud is never reported.

**The alert rule ignores the amount, and that has a cost.** The deployed decision is one probability threshold (chosen
on a validation period to minimise loss, and held to a 0.5% alert budget), so a 2 USD and a 2,000 USD payment with the
same score are treated alike. The same model with an amount-aware rule (alert when probability times amount is at
least the 5 USD review cost; `evaluation.expected_cost_alerts`) gives, on the same test period:

| Rule on the same scores | Alerts | Fraud caught (USD) | Loss, USD |
|---|---|---|---|
| Probability threshold (deployed) | 649 | 75,763 | 24,806 (19,764 to 31,662) |
| Amount-aware, same alert budget (0.5% of payments) | 423 | 77,199 | 22,240 (17,628 to 27,456) |
| Amount-aware, no budget | 1,254 | 90,031 | 13,563 (11,257 to 15,647) |

Under the same budget the amount-aware rule uses fewer alerts and loses a little less, but the intervals overlap, so
this test does not show a difference. Without a budget the loss is nearly halved, at about twice the alerts of the
deployed rule, so the saving depends on analyst capacity, which the money metric does not price. The threshold
rule is kept because it is the one the monitoring, the release guards and the screenshots were built on; switching is a small
change in `scoring.decide`, and these numbers are the reason to consider it. A cheap alert can also be worth raising
for card testing (blocking the card protects later, larger payments); the metric above does not count that, and it
has not been measured.

### Throughput and latency (`results/bench_stream_2026-12-14_*.json`)

One processor, one partition, 87,022 payments, 4 vCPU shared with the Kafka broker and the load generator.

| Mode | Events per second | Latency p50 / p95 / p99 at 300 events per second |
|---|---|---|
| Exactly-once, commit interval 1 s | 3,012 | 530 / 995 / 1,236 ms |
| Exactly-once, commit interval 0.2 s | 2,655 | 114 / 209 / 219 ms |
| At-least-once, commit interval 1 s | 2,938 | 5.6 / 11 / 49 ms |

Latency is the time from the producer's timestamp on the payment to a `read_committed` consumer receiving the decision.
With exactly-once a decision is only visible after its transaction commits, so the commit interval sets the latency: this
is the price of exactly-once, and a shorter interval buys latency with a little throughput. Throughput differences
between modes are within run-to-run noise (the first run gave 2,691, 2,654 and 3,059 events per second). Scoring alone
(feature dict to decision, in process, `results/bench_scoring_2026-12-14.json`): p50 0.04 ms, p99 0.18 ms; alerts take
about 2.6 ms because they also compute per-feature reasons. Python limits throughput; more partitions and processes
would scale the card stage, not the merchant stage.

### Drift, retrain, release and rollback (`results/scenario_2026-12-14.json`)

![Scenario timeline](docs/scenario.png)

On simulated day 36 card testing stops and account takeover rises. The champion was trained before that. What happened:

| Day | Event |
|---|---|
| 36 | the fraud mix changes; the champion's alert rate falls from about 0.6% to 0 and it catches none of the new fraud |
| 39 | **detected**: alert rate below 60% of the reference for 3 days in a row (3 days after the change) |
| 49 | retrained, on labels known by then (the wait is for chargebacks of the new fraud to mature) |
| 49 to 51 | shadow: the new model scores everything, acts on nothing |
| 51 to 54 | canary on 20% of cards, chosen by a stable hash; guards pass three days in a row |
| 54 | promoted |
| 60 to 61 | a model that alerts on everything is pushed: **rolled back in shadow**, no customer exposure |
| 67 to 70 | a model that became 20 ms slower is pushed: shadow passes (it behaves), **rolled back in canary** after one day on p99 scoring time |

Loss from the change to the end of the run (80 days): 171,122 USD with this release process, against 396,311 USD if the
model had never been retrained. Roughly 159,000 USD of the loss is in the 18 days before the new model was promoted: labels
for new fraud take days to arrive, so a retrained model cannot be trusted earlier. Shortening that is the main lever,
and the design explains why it is hard.

### Quality guards in tests

Monitoring and release logic is covered by tests that assert behaviour: PSI on stable and shifted streams, drift on a
planned fraud change, label-maturity maths, each guard breach, the trigger's consecutive-day rule, release order and
rollback, and the full scenario on a smaller world (`tests/test_monitoring*.py`, `tests/test_release.py`,
`tests/test_scenario.py`).

## What was learned, and what does not work

- **PSI did not see this drift.** Fraud is under 1% of payments, so a change in fraud tactics hardly moves any feature or
  score distribution (PSI stayed below 0.03). The alert rate and, once chargebacks mature, recall at the threshold are
  the signals that work. PSI stays as a warning for changes in the payment mix. Two history-length features are left
  out of the alarm because they grow with the age of a short simulation (`docs/design.md`, section 10).
- **The canary alert-rate guard needed a statistics fix.** With about 700 payments in a canary, a 0.3% alert rate gives
  two alerts, so a band on the rate alarms by chance. Breaches now need the count to be unlikely under a Poisson model.
- **The first stream run had a duplicate-metrics crash** when started with `python -m`, found by the integration test and
  fixed by moving scoring into its own module.

## Limitations

- Synthetic data only. Fraud patterns, label delays and noise are parameters chosen for the simulator; real fraud is harder.
- The scenario run replays the release policy offline over cached scores (`scenario.py` explains why). The real-time
  router, the state file it follows and the processor are tested separately, but a promotion made by the release manager
  has not been exercised against a live Kafka run.
- One broker, one processor, one partition for the merchant stage. Not a bank's volume.
- Retraining is triggered and run in the scenario; in the compose stack nothing starts a retrain automatically yet. The
  pieces (`release.py`, the state file the processor polls, the registry aliases) are there, the scheduler is not.
- No authentication on the UI or the metrics endpoints, and the feedback form has no CSRF protection; they are for a
  trusted network only.
- Reasons in the UI come from the largest positive contributions of the model and are worded by whether the value is
  above or below the training median, with the value shown. They explain the model, not the fraud.
- The compose stack is verified by CI ([run](https://github.com/kramit1116/realtime-fraud-detection/actions/runs/49738117665)), and its smoke check looks for stored decisions, alerts and healthy services, not for correct values.

## Layout

```
src/fraudrt/   simulator, features, training, model, scoring, stream, sink, db, ui, monitoring, monitor, release, scenario
tests/         unit, property and integration tests (Kafka and Postgres ones skip when absent)
bench/         scoring and stream benchmarks
deploy/        Prometheus config, Grafana provisioning and dashboard
docs/          design.md (choices, rejected options, what failed), simulator.md, screenshots
results/       raw result files
```

## Licence

MIT, Amit Kumar Verma.
