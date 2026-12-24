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
# The staged vllm-sr wheel test-client-matrix-release checks, the tag its
# Router image was built for (v<wheel version> by default), the release it
# compares with (auto: the last stable one on PyPI, a version, or none), and
# where it writes the reports and the comparison.
CLIENT_MATRIX_WHEEL ?=
CLIENT_MATRIX_RELEASE_TAG ?=
CLIENT_MATRIX_BASELINE ?= auto
CLIENT_MATRIX_RELEASE_DIR ?= $(CURDIR)/.agent-harness/client-matrix-release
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
		"$(CLIENT_MATRIX_PYTHON)" -m pytest -v -p no:cacheprovider test_client_matrix.py test_release_matrix.py \
		$(if $(CLIENT_MATRIX_ROW),-k '$(CLIENT_MATRIX_ROW)')

test-client-matrix-release: client-matrix-install ## Run the client matrix against the Router image a staged vllm-sr wheel starts and against the last stable release's
	@$(LOG_TARGET)
	@test -n "$(CLIENT_MATRIX_WHEEL)" || { echo "Set CLIENT_MATRIX_WHEEL to the staged vllm-sr wheel" >&2; exit 2; }
	@cd $(CLIENT_MATRIX_DIR) && \
		CLIENT_MATRIX_NODE="$(CLIENT_MATRIX_NODE_BIN)/node" \
		"$(CLIENT_MATRIX_PYTHON)" release_matrix.py \
		--wheel "$(abspath $(CLIENT_MATRIX_WHEEL))" \
		$(if $(CLIENT_MATRIX_ROUTER_IMAGE),--image "$(CLIENT_MATRIX_ROUTER_IMAGE)") \
		$(if $(CLIENT_MATRIX_RELEASE_TAG),--tag "$(CLIENT_MATRIX_RELEASE_TAG)") \
		$(if $(CLIENT_MATRIX_ROW),--row '$(CLIENT_MATRIX_ROW)') \
		--baseline "$(CLIENT_MATRIX_BASELINE)" \
		--output "$(abspath $(CLIENT_MATRIX_RELEASE_DIR))"

.PHONY: client-matrix-install test-client-matrix test-client-matrix-release
