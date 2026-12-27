PYTHON ?= .venv/bin/python
REPO_ID := srishtiii28/metal-gated-delta-net
SHA := $(shell git rev-parse --short HEAD)

.PHONY: build test test-ci clean

# Python-only build: kernel-builder writes _ops.py and metadata-metal.json, setup.py copies them into build/torch-metal
build:
	kernel-builder create-pyproject --force --unique-id $(SHA)
	$(PYTHON) setup.py -q build_kernel

test: build
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 LOCAL_KERNELS=$(REPO_ID)=$(CURDIR) $(PYTHON) -m pytest -q tests

test-ci: build
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 LOCAL_KERNELS=$(REPO_ID)=$(CURDIR) $(PYTHON) -m pytest -q -m kernels_ci tests

clean:
	kernel-builder clean-pyproject --force
	rm -rf build
