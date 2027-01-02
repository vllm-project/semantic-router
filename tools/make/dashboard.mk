# ========================== dashboard.mk ==========================
# = Everything For Dashboard, include Frontend and Backend          =
# ========================== dashboard.mk ==========================

DASHBOARD_DIR := dashboard
DASHBOARD_FRONTEND_DIR := $(DASHBOARD_DIR)/frontend
DASHBOARD_BACKEND_DIR := $(DASHBOARD_DIR)/backend
DASHBOARD_WASM_DIR := $(DASHBOARD_DIR)/wasm
DASHBOARD_TEST_REPORT_DIR ?= $(CURDIR)/.agent-harness/dashboard

##@ Dashboard

## Install and Development

dashboard-frontend-deps: ## Install the locked frontend dependencies once per make invocation
	@cd $(DASHBOARD_FRONTEND_DIR) && npm ci --no-audit --no-fund

dashboard-install: dashboard-frontend-deps ## Install locked Dashboard dependencies
	@cd $(DASHBOARD_BACKEND_DIR) && go mod download

dashboard-build-wasm: ## Build dashboard DSL compiler WASM assets
	@$(LOG_TARGET)
	@echo "Building dashboard WASM assets..."
	@$(MAKE) -C $(DASHBOARD_WASM_DIR) build
	@echo "dashboard WASM assets completed"

dashboard-test-wasm: dashboard-build-wasm ## Test the dashboard DSL compiler in the Go and Node WASM runtimes
	@$(MAKE) -C $(DASHBOARD_WASM_DIR) test-built WASM_REPORT_DIR="$(DASHBOARD_TEST_REPORT_DIR)/wasm"

dashboard-dev-frontend: dashboard-install dashboard-build-wasm ## Start dashboard frontend in dev mode
	@$(LOG_TARGET)
	cd $(DASHBOARD_FRONTEND_DIR) && npm run dev

dashboard-dev-backend: ## Start dashboard backend in dev mode
	@$(LOG_TARGET)
	cd $(DASHBOARD_BACKEND_DIR) && VLLM_SR_CONFIG_BASE_DIR="$${VLLM_SR_CONFIG_BASE_DIR:-$(CURDIR)}" go run main.go


## Build

dashboard-build-frontend: dashboard-install dashboard-build-wasm ## Build dashboard frontend for production
	@$(LOG_TARGET)
	cd $(DASHBOARD_FRONTEND_DIR) && npm run build
	@echo "dashboard/frontend build completed"

dashboard-build-backend: ## Build dashboard backend binary
	@$(LOG_TARGET)
	@echo "Building dashboard backend..."
	@PROJECT_VERSION=$$(sed -n 's/^version = "\(.*\)"/\1/p' src/vllm-sr/pyproject.toml | head -n1); \
		GIT_REVISION=$$(git rev-parse --short=7 HEAD 2>/dev/null || echo local); \
		if [ -z "$${DASHBOARD_VERSION:-}" ]; then \
			DASHBOARD_VERSION="$${PROJECT_VERSION}-dev.$${GIT_REVISION}"; \
			if [ -n "$$(git status --porcelain -- dashboard/backend dashboard/frontend src/vllm-sr/pyproject.toml 2>/dev/null)" ]; then DASHBOARD_VERSION="$${DASHBOARD_VERSION}.dirty"; fi; \
		fi; \
		cd $(DASHBOARD_BACKEND_DIR) && go build \
			-ldflags "-X github.com/vllm-project/semantic-router/dashboard/backend/handlers.dashboardStatusVersion=$$DASHBOARD_VERSION" \
			-o bin/dashboard-server ./main.go
	@echo "dashboard/backend build completed"

dashboard-build: dashboard-build-frontend dashboard-build-backend ## Build dashboard (frontend + backend)
	@$(LOG_TARGET)
	@echo "dashboard build completed (frontend + backend)"

## Lint and Type Check

decision-runtime-catalog-check: ## Check the Dashboard projection of canonical decision runtimes
	@python3 $(DASHBOARD_FRONTEND_DIR)/scripts/generate-decision-runtime-catalog.py --check

decision-runtime-catalog-generate: ## Regenerate the Dashboard decision runtime catalog
	@python3 $(DASHBOARD_FRONTEND_DIR)/scripts/generate-decision-runtime-catalog.py

dashboard-lint: dashboard-frontend-deps ## Lint dashboard frontend and backend
	@$(LOG_TARGET)
	@echo "Running ESLint for dashboard frontend..."
	cd $(DASHBOARD_FRONTEND_DIR) && npm run lint
	@echo "dashboard/frontend lint passed"
	@echo "Running golangci-lint for dashboard backend..."
	@cd $(DASHBOARD_BACKEND_DIR) && \
		export GOROOT=$$(dirname $$(dirname $$(readlink -f $$(which go)))) && \
		export GOPATH=$$(go env GOPATH 2>/dev/null || echo "$$HOME/go") && \
		export PATH="$$GOPATH/bin:$$PATH" && \
		golangci-lint run ./... --config $(GOLANGCI_LINT_CONFIG)
	@echo "dashboard/backend lint passed"

dashboard-lint-fix: dashboard-frontend-deps ## Auto-fix lint issues in dashboard (frontend + backend)
	@$(LOG_TARGET)
	@echo "Running ESLint fix for dashboard frontend..."
	cd $(DASHBOARD_FRONTEND_DIR) && npm run lint -- --fix || true
	@echo "dashboard/frontend lint fix applied"
	@echo "Running golangci-lint fix for dashboard backend..."
	@cd $(DASHBOARD_BACKEND_DIR) && \
		export GOROOT=$$(dirname $$(dirname $$(readlink -f $$(which go)))) && \
		export GOPATH=$$(go env GOPATH 2>/dev/null || echo "$$HOME/go") && \
		export PATH="$$GOPATH/bin:$$PATH" && \
		golangci-lint run ./... --fix --config $(GOLANGCI_LINT_CONFIG)
	@echo "dashboard/backend lint fix applied"

dashboard-type-check: dashboard-frontend-deps ## Type-check the frontend
	@$(LOG_TARGET)
	cd $(DASHBOARD_FRONTEND_DIR) && npm run type-check
	@echo "dashboard/frontend type-check passed"

dashboard-test-frontend: dashboard-frontend-deps ## Run dashboard frontend unit tests
	@$(LOG_TARGET)
	@mkdir -p "$(DASHBOARD_TEST_REPORT_DIR)"
	cd $(DASHBOARD_FRONTEND_DIR) && VITEST_EVIDENCE_PATH="$(DASHBOARD_TEST_REPORT_DIR)/frontend.json" \
		npm run test:unit -- --reporter=default --reporter=junit --reporter=../../tools/ci/vitest_evidence_reporter.mjs --outputFile.junit="$(DASHBOARD_TEST_REPORT_DIR)/frontend.xml"
	@echo "dashboard/frontend unit tests passed"

dashboard-test-e2e-fixture: dashboard-frontend-deps ## Run all fixture-based Dashboard browser acceptance specs in Chromium (requires Go for Builder DSL compiler specs)
	@$(LOG_TARGET)
	@mkdir -p "$(DASHBOARD_TEST_REPORT_DIR)"
	cd $(DASHBOARD_FRONTEND_DIR) && \
		npx playwright install --with-deps chromium && \
		PLAYWRIGHT_JUNIT_OUTPUT_FILE="$(DASHBOARD_TEST_REPORT_DIR)/browser.xml" npm run test:e2e:fixture -- --reporter=html,junit
	@echo "dashboard/frontend fixture browser acceptance passed"

dashboard-test-e2e-evaluation: dashboard-frontend-deps ## Run sr-bench and shell navigation browser acceptance in Chromium
	@$(LOG_TARGET)
	@mkdir -p "$(DASHBOARD_TEST_REPORT_DIR)"
	cd $(DASHBOARD_FRONTEND_DIR) && \
		npx playwright install --with-deps chromium && \
		PLAYWRIGHT_JUNIT_OUTPUT_FILE="$(DASHBOARD_TEST_REPORT_DIR)/browser.xml" npm run test:e2e:evaluation -- --reporter=html,junit
	@echo "dashboard/frontend sr-bench and shell navigation browser acceptance passed"

dashboard-go-mod-tidy: ## Check go mod tidy for dashboard backend
	@$(LOG_TARGET)
	@echo "Checking dashboard/backend..."
	@cd $(DASHBOARD_BACKEND_DIR) && go mod tidy && \
		if ! git diff --exit-code go.mod go.sum 2>/dev/null; then \
			echo "ERROR: go.mod or go.sum files are not tidy in dashboard/backend. Please run 'go mod tidy' in dashboard/backend directory and commit the changes."; \
			git diff go.mod go.sum; \
			exit 1; \
		fi
	@echo "dashboard/backend go mod tidy check passed"

# A loaded runner can trip the MCP lifecycle tests' fixed deadlines; under CI
# one failed attempt is retried once and keeps its evidence as
# backend-attempt-N.jsonl.
dashboard-test-backend: vllm-sr-install-cli ## Run dashboard backend Go tests (run from repo root: make dashboard-test-backend)
	@$(LOG_TARGET)
	@mkdir -p "$(DASHBOARD_TEST_REPORT_DIR)"
	cd $(DASHBOARD_BACKEND_DIR) && \
		go test -json -list '^(Test|Fuzz|Example)' ./... > "$(DASHBOARD_TEST_REPORT_DIR)/inventory.jsonl" && \
		if [ -n "$$CI" ]; then \
			for attempt in 1 2; do \
				if go test -json -count=1 ./... > "$(DASHBOARD_TEST_REPORT_DIR)/backend.jsonl"; then \
					break; \
				fi; \
				cp "$(DASHBOARD_TEST_REPORT_DIR)/backend.jsonl" "$(DASHBOARD_TEST_REPORT_DIR)/backend-attempt-$$attempt.jsonl"; \
				if [ "$$attempt" -eq 2 ]; then \
					exit 1; \
				fi; \
				echo "::warning::Dashboard backend tests failed on attempt $$attempt; retrying in 30s"; \
				sleep 30; \
			done; \
		else \
			go test -json -count=1 ./... > "$(DASHBOARD_TEST_REPORT_DIR)/backend.jsonl"; \
		fi

# dashboard-test-backend fails when dashboard/backend/router/dashboard.openapi.json
# drifts from the route registration; this target rewrites it.
dashboard-openapi-generate: ## Regenerate the Dashboard OpenAPI document from the route registration
	@$(LOG_TARGET)
	@cd $(DASHBOARD_BACKEND_DIR) && \
		UPDATE_DASHBOARD_OPENAPI=1 go test -count=1 -run '^TestDashboardOpenAPIArtifactIsCurrent$$' ./router
	@echo "Wrote dashboard/backend/router/dashboard.openapi.json"

dashboard-check: dashboard-lint dashboard-type-check dashboard-test-frontend dashboard-test-backend dashboard-go-mod-tidy ## Run all dashboard checks (lint, type-check, frontend + backend tests, go mod tidy)
	@$(LOG_TARGET)
	@echo "All dashboard checks passed"

## Clean

dashboard-clean: ## Clean dashboard build artifacts (frontend dist + backend bin)
	@$(LOG_TARGET)
	rm -rf $(DASHBOARD_FRONTEND_DIR)/dist
	rm -rf $(DASHBOARD_FRONTEND_DIR)/node_modules
	rm -f $(DASHBOARD_FRONTEND_DIR)/public/signal-compiler.wasm
	rm -f $(DASHBOARD_FRONTEND_DIR)/public/wasm_exec.js
	rm -rf $(DASHBOARD_BACKEND_DIR)/bin
	@echo "dashboard cleaned"

.PHONY: dashboard-frontend-deps dashboard-install dashboard-dev-frontend dashboard-dev-backend \
	dashboard-build dashboard-build-wasm dashboard-test-wasm dashboard-build-frontend dashboard-build-backend \
	dashboard-test-backend dashboard-openapi-generate dashboard-test-frontend dashboard-test-e2e-fixture dashboard-test-e2e-evaluation \
	dashboard-lint dashboard-lint-fix dashboard-type-check dashboard-go-mod-tidy \
	dashboard-check dashboard-clean decision-runtime-catalog-check decision-runtime-catalog-generate
