.PHONY: install lint format test

install:
	pip install -e ".[train,dev]"

lint:
	ruff check src tests

format:
	ruff check --fix src tests

test:
	pytest -q
