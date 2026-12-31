# ============================= recipes.mk =============================
# = The recipes tree: its checks, composed configs and conformance bundles =
# ========================================================================

RECIPES_DEFAULT_PYTHON := $(if $(filter undefined,$(origin AGENT_PYTHON)),$(CURDIR)/.venv-agent/bin/python,$(AGENT_PYTHON))
RECIPES_PYTHON ?= $(if $(wildcard $(RECIPES_DEFAULT_PYTHON)),$(RECIPES_DEFAULT_PYTHON),python3)
export RECIPES_PYTHON
RECIPES_CONFIG_DIR ?= $(CURDIR)/.agent-harness/recipes/configs

##@ Recipes

recipes-check: build-sr-dsl ## Check the recipes tree: schemas, references, probes, compositions, leaks and recipe.dsl
	@$(LOG_TARGET)
	@$(RECIPES_PYTHON) recipes/tools/check.py
	@$(RECIPES_PYTHON) recipes/tools/build.py dsl --check
	@$(RECIPES_PYTHON) recipes/tools/build.py support-matrix --check
	@$(RECIPES_PYTHON) -m pytest -q -p no:cacheprovider recipes/tools

recipes-validate: build-router vllm-sr-install-cli ## Validate every recipe with every style it supports, with the CLI and the Router
	@$(LOG_TARGET)
	@rm -rf "$(RECIPES_CONFIG_DIR)"
	@$(RECIPES_PYTHON) recipes/tools/compose.py --all --out "$(RECIPES_CONFIG_DIR)"
	@set -e; count=0; for config in "$(RECIPES_CONFIG_DIR)"/*/*.yaml; do \
		vllm-sr config validate --config "$$config" --router-binary bin/router > /dev/null \
			|| { echo "invalid: $$config"; exit 1; }; \
		count=$$((count + 1)); \
	done; echo "$$count composed recipe configs are valid"

recipes-bundles: ## Compose the bundles recipe conformance runs, in .agent-harness/recipes/bundles
	@$(LOG_TARGET)
	@rm -rf "$(CURDIR)/.agent-harness/recipes/bundles"
	@$(RECIPES_PYTHON) recipes/tools/build.py bundles

recipes-multiturn-check: ## Check multi-turn session routing with the shipped Software Engineering recipe
	@$(LOG_TARGET)
	@cd src/semantic-router && go test -count=1 ./pkg/extproc -run '^TestSoftwareEngineering'
