.PHONY: verify eval eval-offline test lint

PYTHON := $(shell if [ -x ./venv/bin/python ]; then echo ./venv/bin/python; elif [ -x ./.venv/bin/python ]; then echo ./.venv/bin/python; else command -v python3 || command -v python; fi)

verify:
	./scripts/verify.sh

eval: eval-offline

eval-offline:
	./scripts/eval-offline.sh

test:
	$(PYTHON) -m pytest test/

lint:
	$(PYTHON) -m flake8
