# Progress

## Done
- Design (docs/design.md), M0 scaffold, M1 simulator, M2 features and offline replay, M3 training and registry.
- M4 stream processor and ingest: exactly-once, online/offline equality on 100k events, kill -9 crash test (both pass locally against Kafka).
- M5 analyst UI, db, sink, browser check (`e2e/ui_check.mjs`, screenshots in docs/screenshots).
- M6 monitoring: `monitoring.py`, `monitor.py`, stream counters, JSON logs, chargebacks in the sink, Prometheus and Grafana from `deploy/`.
- M7 release: `release.py` (router, guards, trigger, manager, audit), `scenario.py`, `make scenario`, `results/scenario_*.json`, `docs/scenario.png`.
- M8: `bench/` and `results/bench_*`, README, Dockerfile, compose app services, `.github/workflows/ci.yml`.

## Review round 1 (fix stage)
- 1 (high): Router.reload never raises; bad candidate, champion or state file keeps the current models, is counted
  (`fraud_model_load_failures_total`), retried every 5 s, reported to the manager (`.health` file); the manager refuses
  to start shadow for a candidate that does not load. `tests/test_release_load_failures.py`.
- 2: ingest resumes or skips (`plan_start`), `ensure_topics` no longer fails on a second start, the sink keeps the
  first decision (`DO NOTHING`), CI checks a second start leaves decisions unchanged.
- 3: reasons follow the value against training medians (`model.reason_text`).
- 4: amount-aware rule evaluated and reported next to the threshold rule (README, `results/train_baseline.json`);
  the threshold rule stays deployed, with the reason.
- 5: trainer logs to MLflow in compose, MLflow serves artifacts, CI asserts the `champion` alias.
- 6, 7, 8, 9: poison messages skipped, monitor loop survives any error, 503 page when the database is down, README wording.

## Next
- CI on claude/ci: green after the fix round (run 49418120003: checks, compose with MLflow alias and second-start check). Three pushes used on 2026-12-14.
- Wire a scheduler that starts a retrain from the trigger in the compose stack (only the scenario does it today).
- Chargeback labels reach Postgres; the UI does not show them yet.

## Known problems
- ghcr.io is blocked in the session, so the MLflow image cannot be pulled here; the MLflow flags were checked with a
  local `mlflow server`, the compose file is verified on `claude/ci`.
- Throughput numbers vary by about 10% between runs on a shared 4 vCPU machine.

## Measure stage (2026-12-15)
- No Kaggle or paid evaluation is pending: every README number comes from `results/` (bench, scenario, baseline), none says pending.
- Review notes 10 to 12 fixed with tests (`tests/test_review_notes.py`). 109 passed, 21 skipped; ruff and mypy clean.
