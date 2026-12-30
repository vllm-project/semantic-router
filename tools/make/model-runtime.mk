# ======== model-runtime.mk ========
# = Built-in model runtime (src/model-runtime) =
# ======== model-runtime.mk ========

MODEL_RUNTIME_DIR := src/model-runtime
MODEL_RUNTIME_OPENAPI := $(MODEL_RUNTIME_DIR)/vllm_srun/api/openapi.yaml
MODEL_RUNTIME_PYTHON ?= $(AGENT_PYTHON)
MODEL_RUNTIME_FRESH_PYTHON ?= $(AGENT_BOOTSTRAP_PYTHON)
MODEL_RUNTIME_TORCH ?= torch==2.14.1
MODEL_RUNTIME_TORCH_INDEX ?= https://download.pytorch.org/whl/cpu
MODEL_RUNTIME_CLIENT_DIR := src/semantic-router/pkg/modelservice/api
OAPI_CODEGEN_VERSION ?= v2.4.1
SYSTEMONE_SCHEMAS_GENERATOR := tools/codegen/systemone/generate_schemas.py
SYSTEMONE_PUBLISHED_SPEC ?=

##@ Model runtime

# The lock is compiled for the image's Python. test-local.yml installs the
# runtime on 3.11 through vllm-sr-test-integration, so the constraint is gated
# on the interpreter it was compiled for; any other version installs without
# pins it cannot resolve.
model-runtime-install: ## Install the model runtime with CPU PyTorch, every engine and its test extras
	@$(LOG_TARGET)
	@"$(MODEL_RUNTIME_PYTHON)" -m pip install "$(MODEL_RUNTIME_TORCH)" --index-url "$(MODEL_RUNTIME_TORCH_INDEX)"
	@if "$(MODEL_RUNTIME_PYTHON)" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'; then \
		"$(MODEL_RUNTIME_PYTHON)" -m pip install -c "$(MODEL_RUNTIME_DIR)/requirements-lock.txt" -e "$(MODEL_RUNTIME_DIR)[test,reference,onnx,multimodal]"; \
	else \
		"$(MODEL_RUNTIME_PYTHON)" -m pip install -e "$(MODEL_RUNTIME_DIR)[test,reference,onnx,multimodal]"; \
	fi

model-runtime-test: ## Type-check the runtime, its engines and families, and run the model runtime tests on CPU (tiny fixtures; GPU, NPU and full-weight cases are deselected)
	@$(LOG_TARGET)
	@cd $(MODEL_RUNTIME_DIR) && "$(MODEL_RUNTIME_PYTHON)" -m mypy
	@cd $(MODEL_RUNTIME_DIR) && HF_HUB_OFFLINE=1 "$(MODEL_RUNTIME_PYTHON)" -m pytest -q -p no:cacheprovider -m "not gpu and not npu and not prod_weights" tests

# A user's install resolves the newest releases the pyproject allows, while model-runtime-install's Transformers
# reference caps tokenizers below its newest release; this check installs the runtime the user's way.
model-runtime-fresh-check: ## Run the model runtime CPU tests in a new venv resolved like a user's install (no lock, no Transformers), then check that the newest tokenizers is used or refused by name
	@$(LOG_TARGET)
	@scratch=$$(mktemp -d) && trap 'rm -rf "$$scratch"' EXIT && venv="$$scratch/venv" && \
		"$(MODEL_RUNTIME_FRESH_PYTHON)" -m venv "$$venv" && \
		"$$venv/bin/python" -m pip install -q "$(MODEL_RUNTIME_TORCH)" --index-url "$(MODEL_RUNTIME_TORCH_INDEX)" && \
		"$$venv/bin/python" -m pip install -q "./$(MODEL_RUNTIME_DIR)[test,onnx,multimodal]" && \
		"$$venv/bin/python" -c 'import tokenizers; print("resolved tokenizers", tokenizers.__version__)' && \
		cd $(MODEL_RUNTIME_DIR) && \
		env -u PYTEST_PLUGINS -u PYTHONPATH -u CI_PYTHON_TEST_EVENTS HF_HUB_OFFLINE=1 \
			"$$venv/bin/python" -m pytest -q -p no:cacheprovider -m "not gpu and not npu and not prod_weights" tests && \
		"$$venv/bin/python" -m pip install -q --upgrade --no-deps tokenizers && \
		"$$venv/bin/python" -c 'import tokenizers; print("newest tokenizers", tokenizers.__version__)' && \
		env -u PYTEST_PLUGINS -u PYTHONPATH -u CI_PYTHON_TEST_EVENTS HF_HUB_OFFLINE=1 \
			"$$venv/bin/python" -m pytest -q -p no:cacheprovider \
			tests/test_tokenizers_api.py::test_the_installed_tokenizers_is_used_or_refused_by_name

model-runtime-test-gpu: ## Run the model runtime GPU tests on a CUDA or ROCm host
	@$(LOG_TARGET)
	@cd $(MODEL_RUNTIME_DIR) && HF_HUB_OFFLINE=1 "$(MODEL_RUNTIME_PYTHON)" -m pytest -q -p no:cacheprovider -m gpu tests

model-runtime-client-generate: ## Regenerate the router's Go client from the runtime OpenAPI contract
	@$(LOG_TARGET)
	@cd $(MODEL_RUNTIME_CLIENT_DIR) && go run github.com/oapi-codegen/oapi-codegen/v2/cmd/oapi-codegen@$(OAPI_CODEGEN_VERSION) \
		-config oapi-codegen.yaml $(CURDIR)/$(MODEL_RUNTIME_OPENAPI)

model-runtime-client-check: ## Fail when the generated Go client differs from the OpenAPI contract
	@$(LOG_TARGET)
	@tmp=$$(mktemp -d) && trap 'rm -rf "$$tmp"' EXIT && \
		cp $(MODEL_RUNTIME_CLIENT_DIR)/openapi.gen.go "$$tmp/openapi.gen.go" && \
		$(MAKE) --no-print-directory -f tools/make/common.mk -f tools/make/model-runtime.mk model-runtime-client-generate && \
		if ! diff -u "$$tmp/openapi.gen.go" $(MODEL_RUNTIME_CLIENT_DIR)/openapi.gen.go; then \
			cp "$$tmp/openapi.gen.go" $(MODEL_RUNTIME_CLIENT_DIR)/openapi.gen.go; \
			echo "the generated model runtime client is stale; run make model-runtime-client-generate"; exit 1; \
		fi

systemone-schemas-generate: ## Regenerate the System One field tables, spec table, corpora and reference pages from config/schemas/systemone
	@$(LOG_TARGET)
	@python3 $(SYSTEMONE_SCHEMAS_GENERATOR)

systemone-schemas-check: ## Fail when a generated System One output is stale or when the standard and the extension set define a field differently
	@python3 $(SYSTEMONE_SCHEMAS_GENERATOR) --check

systemone-schemas-drift: ## Compare our description of the System One standard with the published document (SYSTEMONE_PUBLISHED_SPEC=file skips the download)
	@python3 $(SYSTEMONE_SCHEMAS_GENERATOR) --drift $(if $(SYSTEMONE_PUBLISHED_SPEC),--spec-file "$(SYSTEMONE_PUBLISHED_SPEC)")

.PHONY: model-runtime-install model-runtime-test model-runtime-fresh-check model-runtime-test-gpu model-runtime-client-generate model-runtime-client-check \
	systemone-schemas-generate systemone-schemas-check systemone-schemas-drift
