# ======================= recipes-site.mk ======================
# = recipes.vllm-sr.ai: build the site, validate its configs   =
# ==============================================================

##@ Recipes site

RECIPES_SITE_DIR ?= recipes/site

recipes-site-build: harness-node-bootstrap ## Build recipes.vllm-sr.ai into recipes/site/out and check its internal links
	@$(LOG_TARGET)
	@NODE_PATH="$$PATH"; \
	if ! command -v npm >/dev/null 2>&1; then NODE_PATH="$(AGENT_NODEENV)/bin:$$NODE_PATH"; fi; \
	cd $(RECIPES_SITE_DIR) && \
		PATH="$$NODE_PATH" npm ci --no-audit --no-fund --loglevel=error && \
		PATH="$$NODE_PATH" npm test && \
		NEXT_TELEMETRY_DISABLED=1 PYTHON="$(AGENT_PYTHON)" PATH="$$NODE_PATH" npm run build

recipes-site-test: recipes-site-build build-router ## Build the site, then validate every config its links compose with vllm-sr config validate and the Router binary
	@$(LOG_TARGET)
	@"$(AGENT_PYTHON)" -m pip install -e src/vllm-sr
	@VLLM_SR_ROUTER_BINARY="$(CURDIR)/bin/router" PATH="$(AGENT_VENV)/bin:$$PATH" \
		"$(AGENT_PYTHON)" -m pytest -q -n auto $(RECIPES_SITE_DIR)/tests

.PHONY: recipes-site-build recipes-site-test
