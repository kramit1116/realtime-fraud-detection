# Progress

## Done
- Design (docs/design.md).
- M0 scaffold: package, pyproject, ruff/mypy/pytest via `make check`, compose file (Kafka KRaft, Postgres, MLflow).
- M1 simulator (src/fraudrt/simulator.py, tests, docs/simulator.md).

## Next
- M2 done: feature functions, offline replay, leakage tests.
- M3: training (time split, rules baseline, LightGBM, calibration, cost threshold, MLflow).

## Known problems
- ghcr.io is blocked in the session, so the MLflow image cannot be pulled here; compose is verified on `claude/ci`.
