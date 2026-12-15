.PHONY: install lint type test check scenario train bench
install:
	pip install -e '.[dev]'
lint:
	ruff check src tests bench
type:
	mypy
test:
	pytest -q
check: lint type test

# Full drift, retrain, release and rollback run (about a minute); writes results/scenario_<date>.json and docs/scenario.png
scenario:
	python -m fraudrt.scenario --out results
	python -m fraudrt.plot_scenario $$(ls -t results/scenario_*.json | head -1) --out docs/scenario.png

# The model against the rules baseline; writes results/train_baseline.json (deterministic, no Kafka)
train:
	python -m fraudrt.training --out results

# Scoring time alone (no Kafka), then the end-to-end stream benchmark (needs Kafka: `docker compose up -d kafka`)
bench:
	python bench/scoring_bench.py --out results
	python bench/stream_bench.py --out results
