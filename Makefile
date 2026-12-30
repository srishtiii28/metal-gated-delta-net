PYTHON ?= .venv/bin/python
REPO_ID := srishtiii28/metal-gated-delta-net
SHA := $(shell git rev-parse --short HEAD)
TEST = PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 LOCAL_KERNELS=$(REPO_ID)=$(CURDIR) $(PYTHON) -m pytest -q

.PHONY: build dev-build test test-ci test-dev clean

# The build to publish: kernel-builder's Nix build (digest, symbols.json, provenance), copied into build/.
# Builds from the committed tree; uncommitted changes mark it dirty.
build:
	kernel-builder build-and-copy -L

# Quick build for iterating: kernel-builder writes _ops.py and metadata, setup.py copies the package into build/.
# Kernel-builder's docs say not to publish this one.
dev-build:
	kernel-builder create-pyproject --force --unique-id $(SHA)
	$(PYTHON) setup.py -q build_kernel

test: build
	$(TEST) tests

test-ci: build
	$(TEST) -m kernels_ci tests

test-dev: dev-build
	$(TEST) tests

clean:
	kernel-builder clean-pyproject --force
	rm -rf build result
