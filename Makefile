PY ?= .venv/bin/python

.PHONY: dev check lint test examples

dev:
	python3 -m venv --system-site-packages .venv
	$(PY) -m pip install -q -e '.[dev]'

lint:
	$(PY) -m ruff check src tests examples audit problems study
	$(PY) -m ruff format --check src tests examples audit problems study

test:
	$(PY) -m pytest -q

check: lint test

examples:
	.venv/bin/kassay run examples/rmsnorm.py examples/softmax.py --grad || true
