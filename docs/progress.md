# Progress

## Done
- Design (docs/design.md).
- M0 scaffold: package, pyproject, ruff/mypy/pytest via `make check`, compose file (Kafka KRaft, Postgres, MLflow).
- M1 simulator (src/fraudrt/simulator.py, tests, docs/simulator.md).

## Next
- M4: streaming app (Quix Streams, exactly-once), equality and crash tests.
- M2 done: feature functions, offline replay, leakage tests.
- M3 done: training, rules baseline, calibration, cost threshold, MLflow registry; results/train_baseline.json.

## Known problems
- ghcr.io is blocked in the session, so the MLflow image cannot be pulled here; compose is verified on `claude/ci`.
