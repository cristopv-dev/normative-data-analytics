.PHONY: sync test test-unit test-integration lint format typecheck clean

sync:
	uv sync --group dev

test:
	uv run pytest

test-unit:
	uv run pytest tests/unit

test-integration:
	uv run pytest tests/integration

lint:
	uv run ruff check .

format:
	uv run ruff format .

typecheck:
	uv run mypy

clean:
	uv run python -c "import shutil, pathlib; fixed=('build','dist','.venv','.pytest_cache','.mypy_cache','.ruff_cache'); [shutil.rmtree(path, ignore_errors=True) for path in fixed]; [shutil.rmtree(str(path), ignore_errors=True) for path in pathlib.Path('.').rglob('__pycache__')]; [shutil.rmtree(str(path), ignore_errors=True) for path in pathlib.Path('.').rglob('*.egg-info')]"

