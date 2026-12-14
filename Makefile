.PHONY: install lint type test check scenario train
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
