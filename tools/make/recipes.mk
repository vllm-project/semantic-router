# ============================= recipes.mk =============================
# = The recipes tree: its checks, composed configs and conformance bundles =
# ========================================================================

RECIPES_PYTHON ?= $(if $(wildcard $(CURDIR)/.venv-agent/bin/python),$(CURDIR)/.venv-agent/bin/python,python3)
RECIPES_CONFIG_DIR ?= $(CURDIR)/.agent-harness/recipes/configs

##@ Recipes

recipes-check: build-sr-dsl ## Check the recipes tree: schemas, references, probes, compositions, leaks and recipe.dsl
	@$(LOG_TARGET)
	@$(RECIPES_PYTHON) recipes/tools/check.py
	@$(RECIPES_PYTHON) recipes/tools/build.py dsl --check
	@$(RECIPES_PYTHON) recipes/tools/build.py support-matrix --check
	@$(RECIPES_PYTHON) -m pytest -q -p no:cacheprovider recipes/tools \
		tools/ci/tests/test_recipe_conformance_workflow.py::RecipeConformanceWorkflowTests::test_only_files_the_bundles_read_start_the_live_previews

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
