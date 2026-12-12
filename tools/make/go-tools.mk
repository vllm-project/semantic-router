# Repository Go tools reuse the Router module's dependency versions. Keeping
# their sources outside the runtime module also means builds, tests and lint
# must select them explicitly; `go test ./...` cannot discover these commands.
# These commands have no build-tag variants. The Dashboard WASM adapter
# selects its js/wasm sources separately in dashboard/wasm/Makefile.

ROUTER_GO_TOOLS := runtime-metrics-collect sr-dsl classifier-operating-point fusioneval memory-coldstart systemone-judge-requests shadow-dataset

runtime-metrics-collect_DIR := bench/runtime_metrics

sr-dsl_DIR := tools/dev/dsl
classifier-operating-point_DIR := tools/models/classifier-operating-point
fusioneval_DIR := bench/grounded_fusion/fusioneval
memory-coldstart_DIR := bench/memory_coldstart
systemone-judge-requests_DIR := tools/calibration/systemone_auto/judge_requests
shadow-dataset_DIR := tools/calibration/shadow-dataset
$(foreach tool,$(ROUTER_GO_TOOLS),$(eval $(tool)_TEST_EXCLUDE ?=))
$(foreach tool,$(ROUTER_GO_TOOLS),$(eval $(tool)_TEST_FLAGS ?=))

GO_TOOL_BUILD_FLAGS ?=
GO_TOOL_TEST_FLAGS ?=
GO_TOOL_ARGS ?=

go_tool_sources = $(addprefix ../../,$(filter-out %_test.go,$(wildcard $($(1)_DIR)/*.go)))
go_tool_test_sources = $(addprefix ../../,$(filter-out $($(1)_TEST_EXCLUDE),$(wildcard $($(1)_DIR)/*.go)))

define router_go_tool
.PHONY: build-$(1) run-$(1) test-$(1) vet-$(1) lint-$(1)

build-$(1):
	@mkdir -p bin
	@cd src/semantic-router && go build $(GO_TOOL_BUILD_FLAGS) -o ../../bin/$(1) $(call go_tool_sources,$(1))

run-$(1):
	@cd src/semantic-router && go run $(GO_TOOL_BUILD_FLAGS) $(call go_tool_sources,$(1)) $(GO_TOOL_ARGS)

test-$(1):
	@cd src/semantic-router && go test $($(1)_TEST_FLAGS) $(GO_TOOL_TEST_FLAGS) $(call go_tool_test_sources,$(1))

vet-$(1):
	@cd src/semantic-router && go vet $(call go_tool_test_sources,$(1))

lint-$(1):
	@cd src/semantic-router && golangci-lint run --config $$(GOLANGCI_LINT_CONFIG) $(call go_tool_test_sources,$(1))
endef

$(foreach tool,$(ROUTER_GO_TOOLS),$(eval $(call router_go_tool,$(tool))))

go-tools-build: $(addprefix build-,$(ROUTER_GO_TOOLS)) ## Build repository Go tools with Router module dependencies
go-tools-test: $(addprefix test-,$(ROUTER_GO_TOOLS)) ## Test repository Go tools, including offline calibration logic
go-tools-vet: $(addprefix vet-,$(ROUTER_GO_TOOLS)) ## Vet repository Go tools
go-tools-lint: $(addprefix lint-,$(ROUTER_GO_TOOLS)) ## Lint repository Go tools

.PHONY: go-tools-build go-tools-test go-tools-vet go-tools-lint

# The search MCP server is its own module (tools/mcp/websearch/go.mod): the
# Router module carries no MCP SDK, so the server imports Router packages
# through a replace directive instead of building inside the Router module.
WEBSEARCH_MCP_DIR := tools/mcp/websearch

build-websearch-mcp: ## Build the web search MCP server
	@mkdir -p bin
	@cd $(WEBSEARCH_MCP_DIR) && go build $(GO_TOOL_BUILD_FLAGS) -o ../../../bin/websearch-mcp .

test-websearch-mcp: ## Test the web search MCP server
	@cd $(WEBSEARCH_MCP_DIR) && go test $(GO_TOOL_TEST_FLAGS) ./...

vet-websearch-mcp:
	@cd $(WEBSEARCH_MCP_DIR) && go vet ./...

lint-websearch-mcp:
	@cd $(WEBSEARCH_MCP_DIR) && golangci-lint run --config $(GOLANGCI_LINT_CONFIG) ./...

go-tools-build: build-websearch-mcp
go-tools-test: test-websearch-mcp
go-tools-vet: vet-websearch-mcp
go-tools-lint: lint-websearch-mcp

.PHONY: build-websearch-mcp test-websearch-mcp vet-websearch-mcp lint-websearch-mcp

# The collector consumes exactly the same test sources and flags as Make.
go-tools-inventory:
	@printf '%s\t%s\t%s\n' $(foreach tool,$(ROUTER_GO_TOOLS),'$(tool)' '$($(tool)_TEST_FLAGS)' '$(call go_tool_test_sources,$(tool))')

.PHONY: go-tools-inventory
