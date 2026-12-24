# ============== client-matrix.mk ==============
# = Pinned clients through this checkout's Router =
# ============== client-matrix.mk ==============

##@ Client Matrix

CLIENT_MATRIX_DIR := tools/test/clients
CLIENT_MATRIX_VENV ?= $(CURDIR)/.agent-harness/client-matrix
CLIENT_MATRIX_PYTHON := $(CLIENT_MATRIX_VENV)/bin/python
CLIENT_MATRIX_BOOTSTRAP_PYTHON ?= $(AGENT_PYTHON)
# The Router binary the clients reach; the default is this checkout's build.
CLIENT_MATRIX_ROUTER ?= $(CURDIR)/bin/router
# A Router image to run instead, through its entrypoint in a container.
CLIENT_MATRIX_ROUTER_IMAGE ?=
# Run only this row, such as openai-node/openrouter/streamed-tool-call.
CLIENT_MATRIX_ROW ?=
# Where test-client-matrix also writes its JSON report, for CI evidence.
CLIENT_MATRIX_REPORT ?=
# The pinned openai package needs Node 22 or newer: the host's when it has one,
# otherwise the repository's pinned Node.
CLIENT_MATRIX_HOST_NODE = $(shell node -e 'process.exit(Number(process.versions.node.split(".")[0]) < 22 ? 1 : 0)' >/dev/null 2>&1 && dirname "$$(command -v node)")
CLIENT_MATRIX_NODE_BIN = $(or $(CLIENT_MATRIX_HOST_NODE),$(AGENT_NODEENV)/bin)

$(CLIENT_MATRIX_VENV)/.requirements: $(CLIENT_MATRIX_DIR)/requirements.txt | $(HARNESS_VENV_DEPS)
	@"$(CLIENT_MATRIX_BOOTSTRAP_PYTHON)" -m venv "$(CLIENT_MATRIX_VENV)"
	@"$(CLIENT_MATRIX_PYTHON)" -m pip install --quiet -r $(CLIENT_MATRIX_DIR)/requirements.txt
	@touch "$@"

client-matrix-install: $(CLIENT_MATRIX_VENV)/.requirements ## Install the client matrix's pinned OpenAI Python and JavaScript clients
	@if [ "$(CLIENT_MATRIX_NODE_BIN)" = "$(AGENT_NODEENV)/bin" ] && \
		[ "$$("$(AGENT_NODEENV)/bin/node" --version 2>/dev/null)" != "v$(AGENT_NODE_VERSION)" ]; then \
		echo "Installing repo-local Node.js v$(AGENT_NODE_VERSION)..."; \
		"$(AGENT_PYTHON)" -m nodeenv --force --node="$(AGENT_NODE_VERSION)" --prebuilt "$(AGENT_NODEENV)"; \
	fi
	@cd $(CLIENT_MATRIX_DIR) && PATH="$(CLIENT_MATRIX_NODE_BIN):$$PATH" npm ci --no-audit --no-fund --loglevel=error

test-client-matrix: $(if $(CLIENT_MATRIX_ROUTER_IMAGE),,build-router) client-matrix-install ## Run the pinned OpenAI clients through this checkout's Router, or CLIENT_MATRIX_ROUTER_IMAGE, on replayed Ollama and OpenRouter captures
	@$(LOG_TARGET)
	@cd $(CLIENT_MATRIX_DIR) && \
		CLIENT_MATRIX_ROUTER="$(abspath $(CLIENT_MATRIX_ROUTER))" \
		CLIENT_MATRIX_ROUTER_IMAGE="$(CLIENT_MATRIX_ROUTER_IMAGE)" \
		CLIENT_MATRIX_NODE="$(CLIENT_MATRIX_NODE_BIN)/node" \
		CLIENT_MATRIX_REPORT="$(if $(CLIENT_MATRIX_REPORT),$(abspath $(CLIENT_MATRIX_REPORT)))" \
		"$(CLIENT_MATRIX_PYTHON)" -m pytest -v -p no:cacheprovider test_client_matrix.py \
		$(if $(CLIENT_MATRIX_ROW),-k '$(CLIENT_MATRIX_ROW)')

.PHONY: client-matrix-install test-client-matrix
