.PHONY: install lint format typecheck test cov check build clean

install:
	pip install -e ".[dev]"

lint:
	ruff check tether tests
	ruff format --check tether tests

format:
	ruff check --fix tether tests
	ruff format tether tests

typecheck:
	mypy tether

test:
	pytest

cov:
	pytest --cov=tether --cov-report=term-missing --cov-report=html

check: lint typecheck test

build:
	python -m build

clean:
	rm -rf dist build .pytest_cache .mypy_cache .ruff_cache htmlcov coverage.xml
