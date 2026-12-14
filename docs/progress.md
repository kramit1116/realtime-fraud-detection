# Progress

## Done
- Design (docs/design.md).
- M0 scaffold: package, pyproject, ruff/mypy/pytest via `make check`, compose file (Kafka KRaft, Postgres, MLflow).
- M1 simulator (src/fraudrt/simulator.py, tests, docs/simulator.md).

- M5 done: db.py, sink.py (offsets after DB commit, replay-safe), ui.py (FastAPI + Jinja, plain forms, no HTMX: every action works without JS), demo.py, `e2e/ui_check.mjs` (keyboard flow, no overflow at 390/820/1440, empty state; screenshots in docs/screenshots). Needs Postgres and Kafka locally for tests (they skip when absent).

## Next
- M6 monitoring (drift PSI, matured-label metrics, Prometheus metrics, Grafana provisioned from files, JSON logs), then M7 retrain/shadow/canary/rollback + `make scenario`, M8 benchmarks, README, CI, docker-compose app services, LICENSE check, interview notes.
- Chargeback label source in the sink is not wired yet (table supports it).
- M4 done: stream.py, ingest.py; integration tests (equality on >=100k events, kill -9 crash test with changelog recovery) pass locally against Kafka.
- M2 done: feature functions, offline replay, leakage tests.
- M3 done: training, rules baseline, calibration, cost threshold, MLflow registry; results/train_baseline.json.

## Known problems
- ghcr.io is blocked in the session, so the MLflow image cannot be pulled here; compose is verified on `claude/ci`.
