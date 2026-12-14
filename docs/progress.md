# Progress

## Done
- Design (docs/design.md).
- M0 scaffold: package, pyproject, ruff/mypy/pytest via `make check`, compose file (Kafka KRaft, Postgres, MLflow).
- M1 simulator (src/fraudrt/simulator.py, tests, docs/simulator.md).

- M5 done: db.py, sink.py (offsets after DB commit, replay-safe), ui.py (FastAPI + Jinja, plain forms, no HTMX: every action works without JS), demo.py, `e2e/ui_check.mjs` (keyboard flow, no overflow at 390/820/1440, empty state; screenshots in docs/screenshots). Needs Postgres and Kafka locally for tests (they skip when absent).

- M6 done: `monitoring.py` (PSI, matured-label metrics, label completeness), `monitor.py` (service: gauges, /healthz, /metrics, /report), stream counters and scoring histogram, JSON logs (`logs.py`), chargebacks stored by the sink (`labels.reported_at`), Prometheus + Grafana provisioned from `deploy/` (a test checks every dashboard metric exists).

## Next
- M7: `release.py` (router with shadow and canary by card hash, guards, retrain trigger, audit table), `scenario.py` + `make scenario` (drift world: card testing stops and account takeover jumps on day 36; champion trained before it; detection, retrain ~10 days later because labels mature, shadow, canary, promotion; then a broken model that alerts on everything is rolled back). Measured so far (3000 customers, seed 7): model trained before the change drops from 0.67 recall at the alert budget... see docs/design.md section 10.
- M8: benchmarks (latency, throughput, exactly-once vs at-least-once), README with screenshot, diagram and results, compose app services (processor, sink, ui, monitor, prometheus, grafana), CI on `claude/ci`, interview notes (control repo).
- M4 done: stream.py, ingest.py; integration tests (equality on >=100k events, kill -9 crash test with changelog recovery) pass locally against Kafka.
- M2 done: feature functions, offline replay, leakage tests.
- M3 done: training, rules baseline, calibration, cost threshold, MLflow registry; results/train_baseline.json.

## Known problems
- ghcr.io is blocked in the session, so the MLflow image cannot be pulled here; compose is verified on `claude/ci`.
