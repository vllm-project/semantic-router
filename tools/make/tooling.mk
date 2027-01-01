# Repository tooling tests that do not require a running Router.

# Without numpy, the tests of the live RSI loop skip themselves.
CALIBRATION_PYTHON_DEPS ?= numpy==2.2.6 scipy==1.15.3

test-calibration: $(HARNESS_VENV_DEPS) ## Test recipe probes and offline tuning tools
	@"$(AGENT_PYTHON)" -c "import numpy, scipy" 2>/dev/null || "$(AGENT_PYTHON)" -m pip install --quiet $(CALIBRATION_PYTHON_DEPS)
	@if [ ! -x "$(AGENT_VENV)/bin/vllm-sr" ]; then \
		"$(AGENT_PYTHON)" -m pip install -q -e "$(CURDIR)/src/vllm-sr"; \
	fi
	@PYTHONPATH="$(CURDIR)/tools/calibration:$(CURDIR)/tools/calibration/recipe$${PYTHONPATH:+:$${PYTHONPATH}}" \
		RECIPE_LAB_VLLM_SR_BIN="$(AGENT_VENV)/bin/vllm-sr" \
		"$(AGENT_PYTHON)" -m pytest tools/calibration/recipe tools/calibration/tuning/tests tools/calibration/systemone_auto/tests tools/recipe-lab/tests --ignore=tools/recipe-lab/tests/integration

PROVIDER_MOCKER_VENV ?= $(CURDIR)/.agent-harness/provider-mocker
PROVIDER_MOCKER_PYTHON := $(PROVIDER_MOCKER_VENV)/bin/python
PROVIDER_MOCKER_BOOTSTRAP_PYTHON ?= $(AGENT_PYTHON)

# Keep service dependencies separate from the harness and CLI environments.
$(PROVIDER_MOCKER_VENV)/.requirements: tools/test/services/provider-mocker/requirements.txt tools/test/services/provider-mocker/requirements-dev.txt | $(HARNESS_VENV_DEPS)
	@"$(PROVIDER_MOCKER_BOOTSTRAP_PYTHON)" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else "provider-mocker requires Python 3.11+; set PROVIDER_MOCKER_BOOTSTRAP_PYTHON")'
	@"$(PROVIDER_MOCKER_BOOTSTRAP_PYTHON)" -m venv "$(PROVIDER_MOCKER_VENV)"
	@"$(PROVIDER_MOCKER_PYTHON)" -m pip install -r tools/test/services/provider-mocker/requirements-dev.txt
	@touch "$@"

test-provider-mocker: $(PROVIDER_MOCKER_VENV)/.requirements ## Test the provider mocker's protocol contracts
	@cd tools/test/services/provider-mocker && "$(PROVIDER_MOCKER_PYTHON)" -m pytest tests

.PHONY: test-calibration test-provider-mocker

TINY_MODEL_PORT ?= 8000

tiny-model-serve: ## Serve the pinned Qwen3-0.6B with the upstream CPU image
	@CONTAINER_RUNTIME=$(CONTAINER_RUNTIME) python3 tools/test/services/tiny-model/run.py serve --port $(TINY_MODEL_PORT)

tiny-model-smoke: ## Download the pinned tiny model and check real generation, SSE and stopping
	@CONTAINER_RUNTIME=$(CONTAINER_RUNTIME) python3 tools/test/services/tiny-model/run.py smoke --port 0

test-tiny-model: ## Test real-model smoke acceptance criteria without downloading weights
	@python3 -m unittest discover -s tools/test/services/tiny-model -p 'test_*.py'

.PHONY: tiny-model-serve tiny-model-smoke test-tiny-model

provider-mocker-install: $(PROVIDER_MOCKER_VENV)/.requirements ## Install the isolated provider mocker test environment

start-provider-mocker: provider-mocker-install ## Run the deterministic test backend in the foreground
	@cd tools/test/services/provider-mocker && PROVIDER_MOCKER_MODEL="$(PROVIDER_MOCKER_MODEL)" PROVIDER_MOCKER_SCENARIO="$(PROVIDER_MOCKER_SCENARIO)" "$(PROVIDER_MOCKER_PYTHON)" -m provider_mocker --host 127.0.0.1 --port $(PROVIDER_MOCKER_PORT)

.PHONY: provider-mocker-install start-provider-mocker

bench-test-deps: $(HARNESS_VENV_DEPS) ## Install the bench package dependencies its reasoning and agent crew tests import
	@"$(AGENT_PYTHON)" -m pip install --quiet -r bench/requirements.txt

test-grounded-fusion-bench: $(HARNESS_VENV_DEPS) vllm-sr-install-cli ## Test the grounded fusion DRACO loader, rubric judge and arm comparison offline
	@"$(AGENT_PYTHON)" -m pytest -q bench/grounded_fusion

# The real-tokenizer case downloads a Hugging Face tokenizer, so it stays a manual run.
test-hallucination-bench: $(HARNESS_VENV_DEPS) ## Test hallucination trajectory loading and scoring without models
	@"$(AGENT_PYTHON)" -m pytest -q bench/hallucination -k "not real_tokenizer"

test-reasoning-bench: bench-test-deps test-sr-bench-legacy-reasoning ## Test native reasoning diagnostics, config patches and Router accounting offline
	@"$(AGENT_PYTHON)" -m pytest -q bench/reasoning

LEGACY_REASONING_HOME ?= $(CURDIR)/.agent-harness/legacy-reasoning

test-sr-bench-legacy-reasoning: vllm-sr-install-cli ## Test the pinned native catalog through the real subprocess bridge and local HTTP
	@"$(AGENT_PYTHON)" -m pip install --quiet uv==0.12.5
	@PATH="$(AGENT_VENV)/bin:$$PATH" SR_BENCH_HOME="$(LEGACY_REASONING_HOME)" "$(AGENT_PYTHON)" -c \
		'from cli.sr_bench.setup import setup; setup(benchmark="legacy-reasoning", install=True)'
	@SR_BENCH_HOME="$(LEGACY_REASONING_HOME)" SR_BENCH_NATIVE_REASONING_TESTS=1 \
		"$(AGENT_PYTHON)" -m pytest -q -s src/vllm-sr/tests/sr_bench_legacy_reasoning_native_checks.py

test-router-flow-bench: $(HARNESS_VENV_DEPS) ## Test the Router Flow EvalScope helpers without a remote host
	@"$(AGENT_PYTHON)" -m pytest -q bench/router_flow --ignore=bench/router_flow/real_eval/test_evalscope_gpqa_contracts.py

ROUTER_FLOW_EVALSCOPE_ROOT := $(CURDIR)/.venv/sr-bench/harnesses/router-flow-gpqa-evalscope
ROUTER_FLOW_EVALSCOPE_PYTHON := $(ROUTER_FLOW_EVALSCOPE_ROOT)/.venv/bin/python

router-flow-evalscope-deps: $(HARNESS_VENV_DEPS)
	@PATH="$(AGENT_VENV)/bin:$$PATH" PYTHONPATH="$(CURDIR)/src/vllm-sr" SR_BENCH_HOME="$(CURDIR)/.venv/sr-bench" \
		"$(AGENT_PYTHON)" -c 'from cli.sr_bench.setup import setup; setup(benchmark="router-flow-gpqa-evalscope", install=True)'
	@PATH="$(AGENT_VENV)/bin:$$PATH" uv pip install --quiet --python "$(ROUTER_FLOW_EVALSCOPE_PYTHON)" \
		-r tools/agent/requirements.txt -r src/vllm-sr/requirements.txt
	@PATH="$(AGENT_VENV)/bin:$$PATH" uv pip freeze --python "$(ROUTER_FLOW_EVALSCOPE_PYTHON)" \
		> "$(ROUTER_FLOW_EVALSCOPE_ROOT)/.sr-bench-dependencies.txt"

test-router-flow-evalscope: router-flow-evalscope-deps ## Exercise native GPQA through the real sr-bench bridge without models or datasets
	@PYTHONPATH="$(CURDIR):$(CURDIR)/src/vllm-sr$${PYTHONPATH:+:$${PYTHONPATH}}" SR_BENCH_HOME="$(CURDIR)/.venv/sr-bench" \
		SR_BENCH_TEST_BASE_PYTHON="$(AGENT_PYTHON)" \
		"$(ROUTER_FLOW_EVALSCOPE_PYTHON)" -m pytest -q -s bench/router_flow/real_eval/test_evalscope_gpqa_contracts.py

test-agent-crew: bench-test-deps ## Test the agent crew harness against its stub router
	@"$(AGENT_PYTHON)" -m pytest -q bench/agent_crew

test-agent-task-bench: $(HARNESS_VENV_DEPS) vllm-sr-install-cli ## Test native agent tasks and their sr-bench CLI against local HTTP
	@"$(AGENT_PYTHON)" -m pytest -q bench/test_agent_task_live_benchmark.py src/vllm-sr/tests/test_sr_bench_agent_task.py

test-looper-tts: $(HARNESS_VENV_DEPS) ## Test the offline Looper experiment and evidence contracts
	@"$(AGENT_PYTHON)" -m unittest discover -s bench/looper_tts -t . -p 'test_*.py'

test-agent-kv-tier-bench: $(HARNESS_VENV_DEPS) ## Test the agent KV tier placement rules and report arithmetic offline
	@"$(AGENT_PYTHON)" -m pytest -q bench/agent_kv_tier

test-coding-agent-live: $(HARNESS_VENV_DEPS) ## Test the Claude Code lane's command, alias mapping and report without Harbor
	@"$(AGENT_PYTHON)" -m pytest -q bench/coding_agent_live

test-agent-run-replay-bench: $(HARNESS_VENV_DEPS) ## Test the agent run replay against a stand-in Router
	@"$(AGENT_PYTHON)" -m pytest -q bench/agent_run_replay

DURABLE_AGENT_RUN_VENV ?= $(CURDIR)/.agent-harness/durable-agent-run
DURABLE_AGENT_RUN_PYTHON := $(DURABLE_AGENT_RUN_VENV)/bin/python
DURABLE_AGENT_RUN_PYTHON_VERSION ?= 3.12

$(DURABLE_AGENT_RUN_VENV)/.requirements: bench/durable_agent_run/requirements.txt src/vllm-sr/requirements.txt tools/agent/requirements.txt | $(HARNESS_VENV_DEPS)
	@"$(AGENT_VENV)/bin/uv" venv --clear --python "$(DURABLE_AGENT_RUN_PYTHON_VERSION)" "$(DURABLE_AGENT_RUN_VENV)"
	@"$(AGENT_VENV)/bin/uv" pip install --quiet --python "$(DURABLE_AGENT_RUN_PYTHON)" \
		-r tools/agent/requirements.txt \
		-r src/vllm-sr/requirements.txt \
		-r bench/durable_agent_run/requirements.txt
	@touch "$@"

test-durable-agent-run: $(DURABLE_AGENT_RUN_VENV)/.requirements ## Correlate Temporal + Deep Agents across Replay, OTel traces and sr-bench offline
	@if [ ! -x "$(CURDIR)/bin/router" ]; then \
		$(MAKE) build-router; \
	fi
	@PYTHONPATH="$(CURDIR):$(CURDIR)/src/vllm-sr$${PYTHONPATH:+:$${PYTHONPATH}}" \
		"$(DURABLE_AGENT_RUN_PYTHON)" -m pytest -q bench/durable_agent_run

test-bench-tools: test-grounded-fusion-bench test-hallucination-bench test-reasoning-bench test-router-flow-bench test-router-flow-evalscope test-agent-crew test-looper-tts test-agent-kv-tier-bench test-agent-task-bench test-coding-agent-live test-agent-run-replay-bench test-durable-agent-run ## Test every registered bench/ research tool

.PHONY: bench-test-deps test-grounded-fusion-bench test-hallucination-bench test-reasoning-bench test-sr-bench-legacy-reasoning test-router-flow-bench router-flow-evalscope-deps test-router-flow-evalscope test-agent-crew test-looper-tts test-agent-kv-tier-bench test-agent-task-bench test-coding-agent-live test-bench-tools test-agent-run-replay-bench test-durable-agent-run
