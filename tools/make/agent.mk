# ========================== agent.mk ==========================
# = Changed-file checks and explicit integration verification  =
# ============================================================

##@ Development checks

ENV ?= cpu
DOMAIN ?=
PROFILE ?=
CHANGED_FILES ?=
CHANGED_FILES_PATH ?=
BASE_REF ?=
HARNESS_BOOTSTRAP_DONE ?=
CI_STATIC_ONLY ?= false

AGENT_GOLANGCI_LINT_VERSION ?= $(shell cat $(CURDIR)/tools/linter/go/golangci-lint.version)
AGENT_MARKDOWNLINT_VERSION ?= 0.43.0
# The Claude Code release whose plugin test engine runs the vSR plugin's tests.
AGENT_CLAUDE_CODE_VERSION ?= 2.1.325
# Where agent-plugins-test also writes the engine report, for CI evidence.
AGENT_PLUGINS_TEST_REPORT ?=
AGENT_NODE_VERSION ?= 22.17.0

# Share the tooling environment across linked worktrees. The worktree symlink
# keeps existing pre-commit entries portable without installing dependencies
# more than once.
AGENT_GIT_COMMON_DIR ?= $(shell git rev-parse --path-format=absolute --git-common-dir 2>/dev/null)
AGENT_PRIMARY_WORKTREE ?= $(if $(filter %/.git,$(AGENT_GIT_COMMON_DIR)),$(patsubst %/.git,%,$(AGENT_GIT_COMMON_DIR)),$(CURDIR))
AGENT_WORKTREE_VENV ?= $(CURDIR)/.venv-agent
AGENT_VENV ?= $(AGENT_PRIMARY_WORKTREE)/.venv-agent
AGENT_PYTHON ?= $(AGENT_VENV)/bin/python
AGENT_BOOTSTRAP_PYTHON ?= python3
AGENT_PRE_COMMIT ?= $(AGENT_VENV)/bin/pre-commit
AGENT_REQUIREMENTS_STAMP ?= $(AGENT_VENV)/.agent-requirements.txt
AGENT_DOCS_REQUIREMENTS_STAMP ?= $(AGENT_VENV)/.docs-requirements.txt
AGENT_NODEENV ?= $(AGENT_VENV)/nodeenv
AGENT_NODE_TOOLS ?= $(AGENT_VENV)/node-tools
AGENT_MARKDOWNLINT ?= $(AGENT_NODE_TOOLS)/node_modules/.bin/markdownlint
AGENT_CLAUDE ?= $(AGENT_NODE_TOOLS)/node_modules/.bin/claude

ifeq ($(HARNESS_BOOTSTRAP_DONE),1)
HARNESS_BOOTSTRAP_DEPS :=
HARNESS_VENV_DEPS :=
else
HARNESS_BOOTSTRAP_DEPS := harness-bootstrap
HARNESS_VENV_DEPS := harness-venv-install
endif

impact: $(HARNESS_VENV_DEPS) ## Show changed files, owners, checks, candidate CI, and available tools
	@$(LOG_TARGET)
	@"$(AGENT_PYTHON)" tools/agent/scripts/harness.py impact --env "$(ENV)" --base-ref "$(BASE_REF)" --changed-files "$(CHANGED_FILES)" --changed-files-path "$(CHANGED_FILES_PATH)"

check: $(HARNESS_BOOTSTRAP_DEPS) ## Lint changed files and run their owning domains' unit/contract checks
	@$(LOG_TARGET)
	@"$(AGENT_PYTHON)" tools/agent/scripts/harness.py check $(if $(filter true,$(CI_STATIC_ONLY)),--ci-static-only) --base-ref "$(BASE_REF)" --changed-files "$(CHANGED_FILES)" --changed-files-path "$(CHANGED_FILES_PATH)"

verify: $(HARNESS_VENV_DEPS) ## Run explicitly selected integration checks (DOMAIN=... and/or PROFILE=...)
	@$(LOG_TARGET)
	@"$(AGENT_PYTHON)" tools/agent/scripts/harness.py verify --domains "$(DOMAIN)" --profiles "$(PROFILE)"

ci-full: ## Reproduce the complete baseline PR checks locally
	@$(LOG_TARGET)
	@$(MAKE) precommit-local BASE_REF="$(BASE_REF)"
	@$(MAKE) test-and-build-local

harness-check: $(HARNESS_BOOTSTRAP_DEPS) test-tiny-model ## Validate the domain registry, workflows, and harness tests
	@$(LOG_TARGET)
	@"$(AGENT_PYTHON)" tools/agent/scripts/harness.py validate
	@"$(AGENT_PYTHON)" tools/agent/scripts/check_skill_catalog.py
	@"$(AGENT_PYTHON)" tools/agent/scripts/sync_public_skill.py --check
	@"$(AGENT_PYTHON)" tools/ci/validate_workflows.py
	@"$(AGENT_PYTHON)" -m unittest discover -s tools/ci/tests -p "test_*.py"
	@"$(AGENT_PYTHON)" -m unittest discover -s tools/agent/scripts/tests -p "test_*.py"
	@if command -v actionlint >/dev/null 2>&1; then \
		actionlint -shellcheck=; \
	elif command -v go >/dev/null 2>&1; then \
		go run github.com/rhysd/actionlint/cmd/actionlint@v1.7.12 -shellcheck=; \
	else \
		echo "actionlint or Go is required for workflow validation"; \
		exit 1; \
	fi

# Pip treats a wheel whose bytes do not match the index hash as fatal and does
# not retry it. A hosted runner can receive one bad copy, so try the download
# again before failing the job.
harness-venv-install: ## Install the repository check dependencies
	@if ! "$(AGENT_PYTHON)" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then \
		"$(AGENT_BOOTSTRAP_PYTHON)" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else "Error: %s needs Python 3.10 or newer, but %s is Python %d.%d.%d at %s. Set AGENT_BOOTSTRAP_PYTHON to a newer interpreter, for example AGENT_BOOTSTRAP_PYTHON=python3.12." % (tuple(sys.argv[1:]) + sys.version_info[:3] + (sys.executable,)))' "$(AGENT_VENV)" "$(AGENT_BOOTSTRAP_PYTHON)" || exit 1; \
		echo "Creating $(AGENT_VENV)..."; \
		"$(AGENT_BOOTSTRAP_PYTHON)" -m venv --clear "$(AGENT_VENV)"; \
	fi
	@if [ ! -f "$(AGENT_REQUIREMENTS_STAMP)" ] || \
		! cmp -s tools/agent/requirements.txt "$(AGENT_REQUIREMENTS_STAMP)" || \
		! cmp -s tools/docs/requirements.txt "$(AGENT_DOCS_REQUIREMENTS_STAMP)"; then \
		attempt=1; \
		while ! "$(AGENT_PYTHON)" -m pip install -r tools/agent/requirements.txt; do \
			if [ "$$attempt" -ge 3 ]; then \
				exit 1; \
			fi; \
			attempt=$$((attempt + 1)); \
			echo "Harness dependency install failed; retrying ($$attempt/3)..."; \
			"$(AGENT_PYTHON)" -m pip cache remove virtualenv >/dev/null 2>&1 || true; \
			sleep $$((attempt * 2)); \
		done; \
		cp tools/agent/requirements.txt "$(AGENT_REQUIREMENTS_STAMP)" && \
		cp tools/docs/requirements.txt "$(AGENT_DOCS_REQUIREMENTS_STAMP)"; \
	fi
	@if [ "$(abspath $(AGENT_WORKTREE_VENV))" != "$(abspath $(AGENT_VENV))" ]; then \
		if [ -e "$(AGENT_WORKTREE_VENV)" ] && [ ! -L "$(AGENT_WORKTREE_VENV)" ]; then \
			echo "Error: $(AGENT_WORKTREE_VENV) is a local directory; move or remove it so this worktree can use $(AGENT_VENV)." >&2; \
			exit 1; \
		fi; \
		ln -sfn "$(AGENT_VENV)" "$(AGENT_WORKTREE_VENV)"; \
	fi

harness-bootstrap: harness-venv-install ## Prepare the shared Python environment
	@$(LOG_TARGET)
	@echo "Harness Python tooling ready"

# uv 0.13.1 accepts the committed training lockfiles (revision 3) without
# rewriting them. Keep this pin until a newer uv is shown to do the same.
TRAINING_LOCK_UV_VERSION ?= 0.13.1

.PHONY: check-training-uv-lock
check-training-uv-lock: harness-venv-install ## Fail when a training uv.lock is missing or stale
	@"$(AGENT_PYTHON)" -c "import importlib.metadata as metadata; raise SystemExit(metadata.version('uv') != '$(TRAINING_LOCK_UV_VERSION)')" 2>/dev/null \
		|| "$(AGENT_PYTHON)" -m pip install --quiet "uv==$(TRAINING_LOCK_UV_VERSION)"
	@PATH="$(dir $(AGENT_PYTHON)):$$PATH" "$(AGENT_PYTHON)" -m unittest tools.ci.training_lock_contracts

harness-node-bootstrap: $(HARNESS_VENV_DEPS) ## Provide cached Node when the host has none
	@if ! command -v node >/dev/null 2>&1 || ! command -v npm >/dev/null 2>&1; then \
		if [ ! -x "$(AGENT_NODEENV)/bin/node" ] || [ ! -x "$(AGENT_NODEENV)/bin/npm" ]; then \
			echo "Installing repo-local Node.js v$(AGENT_NODE_VERSION)..."; \
			"$(AGENT_PYTHON)" -m nodeenv --node="$(AGENT_NODE_VERSION)" --prebuilt "$(AGENT_NODEENV)"; \
		elif [ "$$($(AGENT_NODEENV)/bin/node --version 2>/dev/null)" != "v$(AGENT_NODE_VERSION)" ]; then \
			echo "Updating repo-local Node.js to v$(AGENT_NODE_VERSION)..."; \
			"$(AGENT_PYTHON)" -m nodeenv --force --node="$(AGENT_NODE_VERSION)" --prebuilt "$(AGENT_NODEENV)"; \
		fi; \
	fi

harness-markdown-bootstrap: harness-node-bootstrap ## Install repo-local markdownlint when needed
	@if [ ! -x "$(AGENT_MARKDOWNLINT)" ] || \
		[ "$$(PATH="$(AGENT_NODEENV)/bin:$$PATH" "$(AGENT_MARKDOWNLINT)" --version 2>/dev/null)" != "$(AGENT_MARKDOWNLINT_VERSION)" ]; then \
		NODE_PATH="$$PATH"; \
		if ! command -v npm >/dev/null 2>&1; then NODE_PATH="$(AGENT_NODEENV)/bin:$$NODE_PATH"; fi; \
		PATH="$$NODE_PATH" npm install --prefix "$(AGENT_NODE_TOOLS)" --no-audit --no-fund --loglevel=error markdownlint-cli@$(AGENT_MARKDOWNLINT_VERSION); \
	fi

agent-vscode-test: harness-node-bootstrap ## Run the VS Code extension's tests against a fake gateway
	@$(LOG_TARGET)
	@NODE_PATH="$$PATH"; \
	if ! command -v npm >/dev/null 2>&1; then NODE_PATH="$(AGENT_NODEENV)/bin:$$NODE_PATH"; fi; \
	cd src/agent-harness/vscode && \
		PATH="$$NODE_PATH" npm ci --no-audit --no-fund --loglevel=error && \
		PATH="$$NODE_PATH" npm test

agent-plugins-test: harness-node-bootstrap agent-vscode-test ## Run the agent plugins' tests: Claude Code's engine tests, all three vSR plugins' Python tests and the VS Code extension's tests
	@$(LOG_TARGET)
	@"$(AGENT_PYTHON)" -m unittest discover -s src/agent-harness/claude-code/skills/setup/scripts
	@"$(AGENT_PYTHON)" -m unittest discover -s src/agent-harness/claude-code/skills/calibrate/scripts
	@"$(AGENT_PYTHON)" -m unittest discover -s src/agent-harness/codex/hooks
	@"$(AGENT_PYTHON)" -m unittest discover -s src/agent-harness/copilot-cli/hooks
	@NODE_PATH="$$PATH"; \
	if ! command -v npm >/dev/null 2>&1; then NODE_PATH="$(AGENT_NODEENV)/bin:$$NODE_PATH"; fi; \
	pinned() { [ "$$(PATH="$$NODE_PATH" "$(AGENT_CLAUDE)" --version 2>/dev/null | cut -d' ' -f1)" = "$(AGENT_CLAUDE_CODE_VERSION)" ]; }; \
	if ! pinned; then \
		PATH="$$NODE_PATH" npm install --prefix "$(AGENT_NODE_TOOLS)" --no-audit --no-fund --loglevel=error @anthropic-ai/claude-code@$(AGENT_CLAUDE_CODE_VERSION) || exit 1; \
		pinned || { echo "Claude Code $(AGENT_CLAUDE_CODE_VERSION) is not what $(AGENT_CLAUDE) runs"; exit 1; }; \
	fi; \
	cd src/agent-harness/claude-code && \
		PATH="$$NODE_PATH" DISABLE_AUTOUPDATER=1 "$(AGENT_CLAUDE)" plugin validate . || exit 1; \
	if [ -n "$(AGENT_PLUGINS_TEST_REPORT)" ]; then \
		PATH="$$NODE_PATH" DISABLE_AUTOUPDATER=1 "$(AGENT_CLAUDE)" plugin test . > "$(AGENT_PLUGINS_TEST_REPORT)" 2>&1; status=$$?; \
		cat "$(AGENT_PLUGINS_TEST_REPORT)"; exit $$status; \
	fi; \
	PATH="$$NODE_PATH" DISABLE_AUTOUPDATER=1 "$(AGENT_CLAUDE)" plugin test .

# golangci-lint cannot type-check a standard library newer than the Go that
# built it, so rebuild it after a Go release upgrade such as 1.26 to 1.27.
harness-go-bootstrap: ## Install Go lint tooling only when Go changed
	@if command -v go >/dev/null 2>&1; then \
		GOLANGCI_BIN="$$(go env GOPATH)/bin/golangci-lint"; \
		GO_MINOR='s/.*go1\.\([0-9][0-9]*\).*/\1/p'; \
		if [ ! -x "$$GOLANGCI_BIN" ] || ! "$$GOLANGCI_BIN" version 2>/dev/null | grep -q " $(AGENT_GOLANGCI_LINT_VERSION) " || \
			[ "$$(go version "$$GOLANGCI_BIN" | sed -n "$$GO_MINOR")" -lt "$$(go env GOVERSION | sed -n "$$GO_MINOR")" ]; then \
			go install github.com/golangci/golangci-lint/v2/cmd/golangci-lint@v$(AGENT_GOLANGCI_LINT_VERSION); \
		fi; \
	fi

test-and-build-local: ## Reproduce the CI Test And Build job locally
	@$(LOG_TARGET)
	@set -e; \
	trap '$(MAKE) clean-redis >/dev/null 2>&1 || true; $(MAKE) clean-valkey >/dev/null 2>&1 || true; $(MAKE) stop-milvus >/dev/null 2>&1 || true; $(MAKE) stop-qdrant >/dev/null 2>&1 || true' EXIT; \
	$(MAKE) check-go-mod-tidy; \
	$(MAKE) helm-ci-validate HELM_NAMESPACE=test-namespace; \
	python3 -m pip install -U "huggingface_hub[cli]" hf_transfer; \
	$(MAKE) start-milvus; \
	$(MAKE) start-qdrant; \
	$(MAKE) start-redis; \
	$(MAKE) start-valkey; \
	CI=true CGO_ENABLED=1 MILVUS_URI=localhost:19530 SKIP_MILVUS_TESTS=false SKIP_QDRANT_TESTS=false SKIP_REDIS_TESTS=false SKIP_VALKEY_TESTS=false VALKEY_HOST=localhost VALKEY_PORT=6380 HF_TOKEN="$(HF_TOKEN)" HUGGINGFACE_HUB_TOKEN="$(HUGGINGFACE_HUB_TOKEN)" $(MAKE) test

.PHONY: impact check verify ci-full harness-check harness-venv-install harness-bootstrap \
	harness-node-bootstrap harness-markdown-bootstrap harness-go-bootstrap \
	test-and-build-local

agent-skill-sync: ## Regenerate the public install skill from its repository source
	@python3 tools/agent/scripts/sync_public_skill.py

agent-skill-check: ## Check the skill catalog and generated public skill without writing
	@python3 tools/agent/scripts/check_skill_catalog.py
	@python3 tools/agent/scripts/sync_public_skill.py --check

.PHONY: agent-skill-sync agent-skill-check
