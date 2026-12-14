# Progress

## Done
- Design (docs/design.md), M0 scaffold, M1 simulator, M2 features and offline replay, M3 training and registry.
- M4 stream processor and ingest: exactly-once, online/offline equality on 100k events, kill -9 crash test (both pass locally against Kafka).
- M5 analyst UI, db, sink, browser check (`e2e/ui_check.mjs`, screenshots in docs/screenshots).
- M6 monitoring: `monitoring.py`, `monitor.py`, stream counters, JSON logs, chargebacks in the sink, Prometheus and Grafana from `deploy/`.
- M7 release: `release.py` (router, guards, trigger, manager, audit), `scenario.py`, `make scenario`, `results/scenario_*.json`, `docs/scenario.png`.
- M8: `bench/` and `results/bench_*`, README, Dockerfile, compose app services, `.github/workflows/ci.yml`.

## Next
- Run CI on `claude/ci` once (compose job has never run) and fix what it finds; then update README Limitations.
- Interview notes in the control repo (`interview-notes/realtime-fraud-detection.md`).
- Wire a scheduler that starts a retrain from the trigger in the compose stack (only the scenario does it today).
- Chargeback labels reach Postgres; the UI does not show them yet.

## Known problems
- ghcr.io is blocked in the session, so the MLflow image cannot be pulled here; compose is verified on `claude/ci`.
- Throughput numbers vary by about 10% between runs on a shared 4 vCPU machine.
