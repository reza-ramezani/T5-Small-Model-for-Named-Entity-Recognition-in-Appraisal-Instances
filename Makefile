.PHONY: install lint format test analysis

install:
	pip install -e ".[train,dev]"

lint:
	ruff check src tests

format:
	ruff check --fix src tests

test:
	pytest -q

analysis:
	python scripts/cross_layer_analysis.py --data-root data/processed --results-root results

.PHONY: hf-release hf-verify
hf-verify:
	python scripts/hf_release.py verify

hf-release:
	python scripts/hf_release.py analyze --data-root data/processed
	python scripts/hf_release.py cards
	python scripts/hf_release.py manifest
