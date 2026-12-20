# BIN is where the tools live; CI installs into the system Python and passes BIN= .
BIN ?= .venv/bin/
YS := $(BIN)yardstick
FAKE := --fake --cache off

.PHONY: install lint format typecheck test check examples sample screenshot clean

install:
	python3 -m venv .venv
	.venv/bin/pip install -e ".[dev]"

lint:
	$(BIN)ruff check .
	$(BIN)ruff format --check .

format:
	$(BIN)ruff check --fix .
	$(BIN)ruff format .

typecheck:
	$(BIN)mypy

test:
	$(BIN)pytest

check: lint typecheck test

# Each example suite, offline. The fake scripts sleep for their simulated latencies, so
# this takes a couple of minutes, as a real run would.
examples:
	$(YS) run examples/extraction/suite.yaml $(FAKE) -o runs/extraction.json
	$(YS) run examples/coding/suite.yaml $(FAKE) -o runs/coding.json
	$(YS) run examples/translation/suite-v1.yaml $(FAKE) -o runs/translation-v1.json
	$(YS) run examples/translation/suite.yaml $(FAKE) -o runs/translation-v2.json
	# haiku is scripted to miss the suite's pass-rate threshold, which exits 1.
	$(YS) run examples/safety/suite.yaml $(FAKE) -o runs/safety.json || test $$? -eq 1

# The report in docs/ is the translation suite's v2 prompt against v1, from fake runs.
sample:
	$(YS) run examples/translation/suite-v1.yaml $(FAKE) -o runs/translation-v1.json
	$(YS) run examples/translation/suite.yaml $(FAKE) -o runs/translation-v2.json
	$(YS) report runs/translation-v2.json --baseline runs/translation-v1.json \
		-o docs/sample-report.html

# Needs Node and a global Playwright install with Chromium.
screenshot:
	NODE_PATH="$$(npm root -g)" node scripts/screenshot.cjs docs/sample-report.html docs/sample-report.png 1200 1640

clean:
	rm -rf runs .yardstick-cache .mypy_cache .ruff_cache .pytest_cache build dist
