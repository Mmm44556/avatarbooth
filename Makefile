.PHONY: check lint format test test-fast test-cuda licenses bench

check: lint licenses test

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

test:
	uv run pytest -q

test-fast:
	uv run pytest -q -m "not slow"

test-cuda:
	uv run pytest -q -m cuda

licenses:
	uv run python tools/check_licenses.py

bench:
	uv run python tools/bench.py
