.PHONY: check lint format test test-fast test-cuda licenses bench fixtures models venv-fix

check: venv-fix lint licenses test

# macOS: older uv can leave .pth files in .venv with the UF_HIDDEN flag, which recent
# Python patch releases skip (then `import avb` fails). No-op on other platforms.
venv-fix:
	uv run python tools/venv_fix.py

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

models: venv-fix
	uv run python tools/fetch_models.py

fixtures: venv-fix
	uv run python tools/make_synthetic_fixtures.py

bench: venv-fix
	uv run python tools/bench.py
