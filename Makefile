PY ?= .venv/bin/python

.PHONY: dev check lint test examples package

dev:
	python3 -m venv --system-site-packages .venv
	$(PY) -m pip install -q -e '.[dev]'

lint:
	$(PY) -m ruff check src tests examples audit problems study
	$(PY) -m ruff format --check src tests examples audit problems study

test:
	$(PY) -m pytest -q

check: lint test

package:  # build it, install it in a clean venv, use it there; needs pip install -e '.[release]'
	$(PY) tests/package_check.py

examples:
	.venv/bin/kassay run examples/rmsnorm.py examples/softmax.py --grad || true
