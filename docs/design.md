# Design

Status: written before any code (2026-12-14). The build updates it when a decision changes, and section 10
records what failed.

## 1. The problem

A card issuer must decide, for every payment, whether to raise a fraud alert, within a fraction of a second.
Three things make it hard:

1. **Features depend on history.** "Five payments on this card in the last ten minutes, 800 km from the last
   one, at a merchant that has had chargebacks this week" needs state per card and per merchant, kept up to date
   from a stream that arrives out of order.
2. **Labels arrive late.** A payment is known to be fraud only when the cardholder disputes it, days or weeks
   later. Training and monitoring must respect that delay, or they look better than reality.
3. **Fraud changes.** When fraudsters change tactics the model degrades, and the team needs to notice, retrain
   and release a new model without making things worse.

This project is a complete, small version of that system: a payment stream, streaming features, a model scored
in the stream, an analyst queue, and the monitoring, retraining and release loop around it.

Fixed assumptions:

- Runs on one machine with docker compose. Target throughput: a few thousand events per second on a laptop-class
  CPU. Not a bank's full volume, and the README says so.
- No keys, no paid services, no GPU. Everything runs from a fresh clone.
- The data is synthetic (section 3.1). Every result says so.

## 2. The rules that shape everything

1. **Split by time, never randomly.** Train, validation and test are consecutive time ranges, and the training
   set only contains labels that would have been known at the training cut-off (labels mature after a delay).
2. **One feature definition.** Features are written once, as pure functions that update per-key state and read
   from it. The stream processor and the offline training-set builder both call those functions. A test proves
   that the values match, event by event.
3. **Point in time means arrival order.** A feature for payment `p` uses exactly the events the processor had
   seen when `p` was scored. Offline replay therefore follows the recorded arrival order (broker offset), not the
   event timestamp. Late events are processed in arrival order and placed into windows by event time.
4. **Every effect happens exactly once.** Each payment produces one decision record and at most one alert, even
   if the processor crashes and restarts at any point. Proven by a crash test, not by configuration alone.
5. **A release cannot wait for labels, so guards do.** Canary checks use signals available now (errors,
   latency, alert rate, score distribution); label-based evaluation confirms or reverses the decision later.

## 3. Architecture

```
 simulator --> topic payments --(Quix Streams app, exactly-once)--> topic decisions --> sink --> Postgres
 (time-       (keyed by card)    features.update/read (shared)    topic late-events          (decisions,
  accelerated)                    champion model (+ canary/shadow)                             alerts, labels)
     |                                       |                                                   |
     +--> topic labels (delayed chargebacks) +--> /metrics --> Prometheus --> Grafana            v
                                                                                          analyst UI (FastAPI
 offline: replay(payments, arrival order) --> features (same code) --> training set        + Jinja + HTMX)
 monitor job: drift (PSI) + matured-label metrics --> retrain trigger --> trainer --> MLflow registry
                                                                                      (aliases: champion,
                                                                                       challenger)
```

### 3.1 Data: a documented simulator

Public data was considered first (section 4). None has all of: card and merchant ids, locations, true event
times, a licence that allows use in a public repo, and fraud patterns that change at a known time. A drift,
retrain and rollback run needs the last one. So the main data comes from our own simulator, documented in
`docs/simulator.md` with every parameter:

- Customers with a home location, spending profile and daily rhythm; cards per customer; merchants with
  category, location and a hidden compromise state.
- Fraud patterns: card testing (bursts of tiny payments, then a large one), account takeover (new device and a
  distant location, high amounts), merchant compromise (cards seen at a breached merchant are defrauded days
  later). Each pattern has a schedule; a scenario can switch the mix or introduce a new pattern at a set time.
- Labels: fraud is reported after a random delay (days, long-tailed); some fraud is never reported; some
  legitimate payments are disputed (label noise). Delays and rates are parameters.
- Event timing: events carry an event time and are emitted with a random network delay, so a share arrives out
  of order and a small share very late.
- Seeded and deterministic; time runs accelerated (for example, one simulated day per minute).

If, during the build, a public dataset with a verified licence and per-card timestamps is found, the model
milestone also reports on it, as a second table. The simulator stays the main source.

### 3.2 Features

Per card: number and sum of payments in 10 min / 1 h / 24 h (event-time windows), time since last payment,
distance and implied speed from the last payment's location, share of new merchants in 7 days, amount relative
to the card's running median. Per merchant: payments in 1 h, distinct cards in 1 h, chargeback rate known so far
(from matured labels only). Plus static fields (category, amount, hour of day in the card's zone).

- Windows allow lateness of a set grace period (default 5 minutes of event time). An event later than that is
  still scored with the state as it is, but is not added to windows that already closed; it is also written to
  `late-events` and counted. The rule is identical offline.
- Merchant features need state keyed by merchant while payments are keyed by card. The app repartitions a
  stream by merchant, keeps merchant state there, and joins it back by publishing merchant-feature updates that
  the card stage reads. Offline replay follows the same two stages. This is the trickiest part and is tested
  directly.

### 3.3 Model and decisions

- **Baseline:** hand-written rules a fraud team would start with (amount and velocity limits, distance jump,
  new merchant at night), tuned on the training period.
- **Model:** LightGBM with early stopping on the validation period. Calibrated with isotonic regression on a
  later slice so that scores are probabilities.
- **Threshold by cost:** a missed fraud costs its amount; an alert costs a fixed review cost (default 5 USD,
  parameter). The threshold minimises expected cost on validation, optionally capped by an alert budget
  (alerts per day an analyst team can handle).
- **Reasons:** LightGBM per-feature contributions (`pred_contrib`) give the top reasons for each alert, shown in
  the UI in plain words.
- **MLflow:** every training run logs parameters, the training-set definition (time range, label cut-off,
  simulator seed and scenario), metrics and the model; the registry uses aliases `champion` and `challenger`.

### 3.4 Streaming and exactly-once

- **Broker:** Apache Kafka in KRaft mode (single node in compose). Only the Kafka protocol is used, so a
  Kafka-compatible broker works too.
- **Processor:** Quix Streams with `processing_guarantee="exactly-once"`. State lives in its RocksDB store,
  backed by changelog topics, and committed in the same Kafka transaction as the output and the input offsets.
  Our feature functions run inside its stateful `apply`.
- **Sinks:** the Postgres sink reads `decisions` with `read_committed` isolation and writes with an upsert on
  `payment_id`, so a replay cannot create a second row or a second alert.
- **Proof:** a test runs a fixed stream, kills the processor at random points several times, restarts it, and
  checks that (a) every payment has exactly one decision, (b) no alert is duplicated, and (c) feature values
  and scores equal those of an uninterrupted run and of the offline replay.

### 3.5 Monitoring, retraining and release

- **Drift:** PSI of each feature and of the score distribution, per hour of event time, against the training
  reference. Alert rate compared with its expected value.
- **Delayed labels:** as labels mature, the monitor computes PR-AUC, recall at the alert budget and cost on
  payments old enough to have most of their labels (the label-maturity curve from the simulator settings is
  shown, and immature windows are marked as such).
- **Retraining trigger:** retrain when drift stays above a threshold for a set time, or when matured-label
  recall falls below a floor. The trainer uses the newest data whose labels are mature enough.
- **Canary and rollback:** the new model starts in shadow (scored, compared, not acting), then as canary on a
  share of cards chosen by a stable hash of the card id. Automatic rollback when the canary's error rate,
  latency, alert rate or score distribution leaves a stated band compared with the champion. Promotion after a
  set period without a breach. Every change goes into an audit table and MLflow aliases.
- **Scenario run:** `make scenario` runs simulated weeks: a fraud pattern changes, drift is detected, a
  retrain happens, the new model goes through shadow and canary and is promoted; then a deliberately broken
  model is pushed and rolled back automatically. The timeline (events, metrics, decisions) is saved to
  `results/` and shown as a chart in the README.

### 3.6 Analyst UI

Alert queue sorted by expected loss (score times amount), with filters; an alert page with the payment, the
card's recent history, the top reasons and the score; buttons "fraud" and "not fraud" with a note. Feedback is
written as an early label (marked as analyst label, kept separate from chargebacks so the two can be compared).
Server-rendered with Jinja and HTMX, keyboard usable, with empty, loading and error states.

### 3.2.1 Decision made in M2: one ordered ingress log

A multi-partition merchant repartition cannot give the same feature values on every run: messages from
different partitions interleave differently each time, and late/not-late depends on that order. So the
ingress topic `events` has a single partition and carries payments and chargeback reports together in the
order the simulator produced them (payments at arrival time, labels at report time, a payment before a label on
a tie). Stage 1 (merchant features) reads it in that order; stage 2 (card features, scoring) is keyed by card and
may have several partitions, because per-card order is preserved by the key. The cost: stage 1 does not scale
out. Sharding it needs an ordered merge, which is out of scope and said so in the README.

## 4. Choices and rejected options

| Decision | Chosen | Rejected and why |
|---|---|---|
| Data | own simulator, documented | ULB credit-card dataset: PCA features, no card ids or locations, two days only, so no velocity or distance features; IEEE-CIS: competition terms limit reuse and the time field is relative; Sparkov-based Kaggle set: synthetic anyway and fixed patterns, so it cannot show a planned drift (kept as an optional second table if its licence checks out) |
| Broker | Apache Kafka (KRaft) | Redpanda: lighter, but its licence is BSL; the code is broker-agnostic so it can be swapped |
| Stream processor | Quix Streams (Python) | Flink / Kafka Streams: JVM, so the feature code could not be shared with Python training; Faust: unmaintained; hand-written consumer with own transactions and state: possible but re-implements what Quix already tests |
| Feature store | shared pure functions + stream state | Feast: adds a service and a second definition language; online/offline equality would still need its own test |
| Model | LightGBM | deep sequence models: harder to explain, slower to score on CPU, and gradient boosting is the usual strong baseline for tabular fraud data |
| Calibration | isotonic on a later time slice | Platt scaling: underfits when the score curve is not sigmoid-shaped; no calibration: then cost thresholds are meaningless |
| Release | shadow, then canary by card hash, guard-based auto rollback | waiting for labels before rollback: weeks of exposure; A/B by payment: one card's payments would be scored by both models |
| UI | Jinja + HTMX | single-page React app: more code and build tooling for a list and a detail page |

## 5. Measurements (all into `results/` with date, hardware, commit, simulator seed and scenario)

- **Quality on the test time range:** PR-AUC, recall at the fixed alert budget, precision at that budget, for
  rules and for LightGBM, with bootstrap confidence intervals.
- **Money:** fraud amount caught minus review cost, LightGBM against rules, at the cost-chosen threshold.
- **Latency:** p50/p95/p99 from the payment entering the broker to its decision being committed, and model
  scoring time alone, at a stated load.
- **Throughput:** sustained events per second with exactly-once on, and with at-least-once for comparison.
- **Scenario:** detection delay after the pattern change, time to retrain and promote, and money lost during the
  degraded period, before and after the new model.

## 6. Risks

| Risk | Effect | What we do |
|---|---|---|
| A synthetic world is easy to learn | unrealistic high scores | label noise, unreported fraud and overlap between fraud and normal behaviour are parameters; README states plainly that results are on synthetic data and do not transfer |
| Offline replay differs from the stream in an edge case (ties, late events, restarts, merchant join) | training/serving skew | equality test on a large stream with lots of late events; property tests on window code |
| Exactly-once misconfigured | duplicates | crash test (3.4) in CI |
| Kafka in compose is heavy for CI | slow CI | small single-node broker, short streams in CI; full load test only in the session |
| Quix Streams API changes between versions | broken build | pin the version; check the official docs at build time |
| Label leakage via merchant chargeback rate | inflated scores | that feature uses only labels whose report time is before the payment's arrival; tested |
| Throughput limited by Python | lower numbers than JVM systems | report the measured numbers honestly; partitions and processes scale it; explain in the README |

## 7. Milestones, each with a check

| # | Milestone | Check that proves it |
|---|---|---|
| M0 | Scaffold: package, pyproject with pinned tools, ruff, mypy, pytest, Makefile; compose with Kafka, Postgres, MLflow | `make check` passes; `docker compose up` brings all services healthy |
| M1 | Simulator and `docs/simulator.md` | deterministic for a seed (test); tests that fraud rate, label-delay distribution, out-of-order share and the scheduled pattern change match the parameters |
| M2 | Feature functions and offline replay | unit tests for window edges, late events beyond grace, ties, distance/speed; leakage test for merchant chargeback rate |
| M3 | Training: time split with label cut-off, rules baseline, LightGBM, calibration, cost threshold, MLflow logging and registry | `results/train_<date>.json` with both models' metrics and intervals; reliability curve saved; model registered under `champion` |
| M4 | Streaming app with exactly-once, late-event topic, scoring, sink | offline/online equality on at least 100,000 events; crash test (3.4) passes |
| M5 | Analyst UI and feedback | Playwright: open queue, open alert, mark fraud, label appears; layout checked at 390/820/1440 px and keyboard only |
| M6 | Monitoring: drift, matured-label metrics, Prometheus metrics, Grafana dashboard, health endpoints, JSON logs | tests on a shifted and an unshifted stream; dashboard provisioned from files |
| M7 | Retraining trigger, shadow, canary, auto rollback, scenario run | `make scenario` finishes and its saved timeline shows detection, retrain, promotion and an automatic rollback of the broken model |
| M8 | Latency and throughput benchmarks, README with screenshot and diagram, CI | every README number traceable to a `results/` file; CI green on `claude/ci` in under 10 minutes |

## 8. Interview angles the design must support

Why arrival order and not event time defines point in time; how exactly-once works in Kafka transactions and
where it stops (external sinks need idempotence); why labels mature and how that shapes the split; why
calibration matters for a cost threshold; why rollback uses guards and not labels; what the merchant
repartition costs; what results on synthetic data can and cannot show.

## 9. Open questions (decided during the build, recorded here)

- Whether a public dataset with a usable licence is added as a second table (M3).
- Exact grace period and window sizes after the first equality and latency runs (M4).

## 10. What failed

- **PSI on a short simulation.** The first drift test compared the validation period with a later period of the same
  world and got PSI above 4 for `m_chargeback_rate` and 0.78 for `c_new_merchant_share_7d`. Both are history-length
  features: merchants collect chargebacks and cards collect merchants as the run ages, so they never reach a steady
  state in 40 to 60 simulated days. They are still reported, but `monitoring.HISTORY_FEATURES` leaves them out of
  `max_psi`, the number that alarms.
- **PSI does not see this drift.** With the planned change (card testing stops, account takeover rises) feature PSI
  stays below 0.01 and score PSI below 0.03: fraud is under 1% of payments, so it hardly moves any distribution. What
  does move is the alert rate (0.0073 in the reference, about 0.0029 afterwards, `tests/test_monitoring_sim.py`) and,
  once chargebacks mature, recall at the threshold. So the retraining trigger uses the alert rate and the matured recall
  first, and PSI is an early warning for changes in the payment mix, not for fraud tactics.
- **An ALTER TABLE blocked the sink.** `ALTER TABLE ... ADD COLUMN IF NOT EXISTS` takes a table lock even when it does
  nothing, and waited for an open read transaction. The schema script now checks `information_schema` first.
