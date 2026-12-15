PYTHON ?= python
OUT ?= .artifacts/paper

.PHONY: help paper tables figures pipelines identity test test-fast lint models-list models-verify

help:
	@echo "make paper          regenerate every paper figure, table and macro into $(OUT)"
	@echo "make tables         tables and macros only"
	@echo "make figures        figures only"
	@echo "make pipelines      the four TikZ pipeline figures (needs tectonic)"
	@echo "make identity       compare $(OUT) with the manuscript copies in paper/expected"
	@echo "make test           full CPU test suite; make test-fast skips figures"
	@echo "make lint           ruff check and ruff format --check"
	@echo "make models-list    released checkpoints with size and SHA-256"
	@echo "make models-verify  check local copies (MODEL_CACHE / MODEL_SEARCH_PATH)"

paper:
	$(PYTHON) paper/assets.py --out $(OUT)

tables:
	$(PYTHON) paper/assets.py --out $(OUT) --only tables

figures:
	$(PYTHON) paper/assets.py --out $(OUT) --only figures

pipelines:
	bash paper/figscripts/architecture/build.sh $(OUT)/architecture

identity:
	$(PYTHON) paper/figscripts/utils/paper_asset_identity.py --generated $(OUT)

test:
	$(PYTHON) -m pytest

test-fast:
	$(PYTHON) -m pytest -m "not slow"

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

models-list:
	$(PYTHON) scripts/models.py list

models-verify:
	$(PYTHON) scripts/models.py verify --all
