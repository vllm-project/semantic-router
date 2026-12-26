# Benchmark and Evaluation Tools

The `bench/` tree contains runnable evaluations for routing quality, reasoning
mode, session continuity, hallucination detection, Router Flow, and signal
runtime performance. It is a contributor workspace rather than a collection of
published benchmark results. Generated artifacts belong in an output directory
and are ignored by Git.

For an interpretation of maintained benchmark coverage, see the
[benchmarking overview](../website/docs/benchmarking/overview.md).

## Ownership and maintenance checks

These tools measure Router mechanisms or classifier quality, so
they stay outside sr-bench. The [domain registry](../tools/agent/domains.yaml)
defines their ownership and selects their checks.

| Harness | Owner | Deterministic check |
| --- | --- | --- |
| Router Learning scenarios and profiles | `router-core` | `make test-learning-tools` |
| Router Memory cold start | `developer-experience` (`router-tools`) | `make test-memory-coldstart`, included in `make go-tools-test` |
| Grounded fusion's Go `fusioneval` harness | `developer-experience` (`router-tools`) | `make test-fusioneval`, included in `make go-tools-test` |
| Fault proxy and soak harness | `e2e` (`soak-tools`) | `make test-fault-proxy` and `make soak-test` |
| Looper fixed-budget experiment contracts | `router-core` (`looper-bench-contracts`) | `make test-looper-tts`, included in `make test-bench-tools` |
| Hallucination-detector and trajectory evaluation | `evaluation-quality` (`hallucination-bench`) | `make test-hallucination-bench` |
| Native classifier and artifact evaluation in `src/training/model_eval/` | `training` | `make test-training-contracts` |

The checks above do not qualify live model performance. Router Learning's
architecture thresholds use `make bench-router-learning`; the
[production protection gate](../website/docs/benchmarking/agent-routing-protection.md)
exercises the Router's per-turn contracts.

The reasoning suite, Router Flow's EvalScope path, grounded fusion's Python
evaluators, and the agent-workflow runners remain available during the
[sr-bench migration](https://github.com/vllm-project/semantic-router/issues/4255).
Each moves only after a comparison against the same target demonstrates that
sr-bench reproduces its measurements. Classifier and artifact evaluation keeps
its domain-specific metrics and current owners; this migration does not add a
classifier target to sr-bench. This follows the
[Router Models](https://github.com/vllm-project/semantic-router/issues/2966) and
[Evaluation & Quality](https://github.com/vllm-project/semantic-router/issues/2969)
boundaries without moving another domain's tools.

## Find the right runner

| Question | Runner |
| --- | --- |
| Does the router improve reasoning-task selection over a direct backend? | `vllm-semantic-router-bench` |
| Does a model benefit from its reasoning mode, and what does that cost? | `reasoning-mode-eval` |
| Does session routing preserve continuity and tool-loop invariants? | `agentic_routing_experiment.py` and `agentic_routing_live_benchmark.py` |
| How does routing handle a recorded coding-agent session with a tool catalog? | `agent_session_replay.py` |
| Does a real Claude Code session finish its task through the router, and which models did its main agent and subagents get? | [`coding_agent_live/`](coding_agent_live/README.md) |
| What does the Router hold, switch and learn over many recorded agent runs, in text and tool-call form? | [`agent_run_replay/`](agent_run_replay/README.md) |
| Does production protection obey maintained per-turn contracts? | [`make bench-agent-routing-protection`](../website/docs/benchmarking/agent-routing-protection.md) |
| Does a routed model complete maintained multi-turn agent tasks? | [sr-bench Chat diagnostic](../website/docs/benchmarking/sr-bench/tasks-and-targets.md#scripted-agent-task-chat-diagnostic), or retained `agent_task_live_benchmark.py` for Chat and Responses |
| Does a backend report prompt-cache usage through the router? | `cache_token_probe.py` |
| How much agent load does a CPU KV tier or session-aware replica placement add at a fixed latency limit? | [`agent_kv_tier/`](agent_kv_tier/README.md) |
| How fast does Router Memory cover a new user, and how often is the retrieved memory wrong? | [`memory_coldstart/`](#router-memory-cold-start) |
| Do Router Flow arms improve answer quality? | [`router_flow/`](router_flow/README.md) |
| Does grounding-aware fusion help on DRACO? | [`grounded_fusion/`](grounded_fusion/README.md) |
| How do hallucination detectors compare? | [`hallucination/`](hallucination/README.md) |
| How fast does the built-in model runtime serve each model on CPU and GPU? | [model runtime records](../src/model-runtime/docs/records/) |

Start with the smallest dataset or `--dry-run` mode supported by the selected
runner. Run `python <script> --help` or the installed command's `--help` before
launching a full evaluation; the CLI is the source of truth for flags and
defaults.

## Install

From the repository root:

```bash
python3 -m venv .venv-bench
. .venv-bench/bin/activate
python -m pip install -e 'bench[dev]'
```

Router Flow's EvalScope runner has additional dependencies:

```bash
python -m pip install -e 'bench[real_eval]'
```

Most live evaluations require one or more OpenAI-compatible endpoints. Keep API
keys in environment variables; do not put credentials in commands, result
files, or committed configuration.

## Reasoning evaluations

List the datasets registered by the installed package, then run a small
comparison:

```bash
vllm-semantic-router-bench list-datasets
vllm-semantic-router-bench test \
  --dataset mmlu \
  --samples 5 \
  --mode both
```

`test` is a quick sample. `compare` accepts explicit router and direct-vLLM
endpoints, and `comprehensive` runs multiple registered datasets. Use
`vllm-semantic-router-bench <command> --help` for their endpoint and output
options.

The opt-in `legacy-*` sr-bench diagnostics run the remaining registered plain
reasoning configurations through the native formatters and graders in a pinned
optional environment. Each configuration has its own report entry. Use the
[local source export guide](../website/docs/benchmarking/sr-bench/tasks-and-targets.md#legacy-plain-reasoning-diagnostics)
to preserve source bytes, selection and reference meaning. The fixture gate is
`make test-sr-bench-legacy-reasoning`, also included in `make test-reasoning-bench`.
Fixture results do not qualify a full corpus or model quality. Existing commands,
explicit-CoT evaluation, reasoning-mode comparisons and plots remain supported.

### Compare a model's reasoning modes

`reasoning-mode-eval` sends the same dataset samples with reasoning disabled
and enabled. It reports accuracy, token use, response time, and time per output
token.

```bash
reasoning-mode-eval \
  --datasets mmlu gpqa \
  --model qwen3-14b \
  --reasoning-family qwen3 \
  --endpoint http://127.0.0.1:8000/v1 \
  --samples-per-category 10 \
  --output-dir results/reasoning-mode
```

The run writes `vsr_canonical_patch.yaml` and
`vsr_canonical_patch_recommendation.json` alongside its detailed results. The
patch is a review aid, not an automatically safe deployment change. Confirm the
model name, reasoning family, measured trade-offs, and existing config entries
before merging it.

A known-family patch uses the current v0.3 provider and Model Card fields:

```yaml
providers:
  defaults:
    reasoning_effort: medium
  models:
    - name: qwen3-14b
      reasoning:
        family: qwen3
```

Reasoning is enabled per decision reference, after the evaluated model has been
merged into the existing configuration:

```yaml
recipes:
  - name: default
    decisions:
      - name: math-reasoning
        rules:
          operator: AND
          conditions:
            - type: domain
              name: math
        modelRefs:
          - model: qwen3-14b
            use_reasoning: true
            reasoning_effort: high
```

Supported generated family mappings are `qwen3`, `deepseek`, and `gpt-oss`.
When `--reasoning-family` is omitted or unknown, the recommendation records a
manual follow-up instead of inventing a provider mapping.

## Session-routing evaluations

The session tools cover two distinct boundaries:

- `agentic_routing_experiment.py` is deterministic and does not call a live
  model. Use it for scenario matrices, policy ablations, replay input, and the
  Router Learning architecture gate.
- `agentic_routing_live_benchmark.py` calls a router and can compare it with a
  direct backend. It measures success, latency, selected diagnostic headers,
  continuity, context portability, and recovery behavior.

Run the deterministic gate with the maintained PR thresholds:

```bash
make bench-router-learning
```

Use `PROFILE=release` only when performing a release evaluation. Profile
semantics and output files are documented in
[`profiles/router_learning/`](profiles/router_learning/README.md).

Before sending traffic, inspect a live scenario without network calls:

```bash
python bench/agentic_routing_live_benchmark.py \
  --scenario balanced \
  --sessions 2 \
  --turns 3 \
  --dry-run \
  --output-dir results/session-routing-dry-run
```

For a live comparison, provide both endpoints and set explicit acceptance
thresholds. `--require-router-diagnostics` checks the maintained `x-vsr-*`
response-header contract.

The maintained task runner shares its standard-library task, prompt and grading
kernel with sr-bench. This source-only script and its tests require Python 3.10+
and the CLI installed in the same environment:

```bash
python -m pip install -e src/vllm-sr
```

This prerequisite does not change the bench distribution or Looper's requirements.
The retained runner has explicit protocol and continuation modes. Chat Completions
always uses full message history:

```bash
python bench/agent_task_live_benchmark.py \
  --protocol chat \
  --continuation-mode full-history \
  --dry-run \
  --output-dir results/agent-tasks-chat
```

Native Responses lineage sends only the current turn and chains the returned
response identifier. The runner resends stable instructions on each request:

```bash
python bench/agent_task_live_benchmark.py \
  --protocol responses \
  --continuation-mode previous-response-id \
  --dry-run \
  --output-dir results/agent-tasks-responses
```

`--continuation-mode previous-response-id` is rejected for Chat Completions,
so Responses-only fields cannot accidentally enter a Chat request. Each output
row records the protocol, continuation mode, effective turn identity, response
lineage, selected model, and normalized token usage. Both protocols, stateful
Responses continuation and plots remain available. The opt-in sr-bench diagnostic
covers scripted Chat full-history tasks only; it does not retire this runner.

The related tools are intentionally separate:

| Tool | Purpose |
| --- | --- |
| `agent_task_live_benchmark.py` | Score maintained smoke or long-horizon tasks and their tool transitions |
| `agent_session_replay.py` | Replay the coding-agent session in `data/coding_agent_session.v1.json`, with its tool catalog and tool result, and record the model chosen for each turn |
| `coding_agent_live/` | Run Claude Code on Harbor tasks through the router and report each trial's reward, API errors, subagents and the router's replay records |
| `agent_run_replay/` | Replay recorded leaderboard agent runs step by step in text or tool-call form, report holds, switches and ladder moves per run, and post run outcomes to Router Learning |
| `cache_token_probe.py` | Repeat a session prefix and classify cached-token reporting as missing, zero, or positive |
| `agent_kv_tier/` | Replay production agent sessions against a GPU prefix cache, an LMCache CPU tier, and two replicas under different placement policies |
| `openai_fault_proxy.py` | Inject controlled upstream failures, plus optional fixed and jittered response latency, for recovery tests |
| `session_routing_branch_image_probe.py` | Record diagnostics from a reviewed branch image |
| `session_routing_branch_image_benchmark.py` | Assemble the diagnostic, live, failure, task, and cache summaries |
| `session_routing_ga_report.py` | Apply release thresholds to the assembled machine-readable evidence |
| `plot_session_routing_figures.py` | Render figures from existing summaries without rerunning traffic |

The branch-image and GA tools validate evidence; they do not build, deploy, or
approve an image. Use immutable image tags or digests and record the reviewed
source ref whenever those artifacts are used for a release decision.

The opt-in sr-bench `cache-token-probe-v1` diagnostic runs the same repeated-prefix
workload through the shared worker. It retains every planned repeat and reports
cache-field evidence separately from answer quality. Streaming, strict stopping
and unqualified legacy aliases differ from the buffered native tool. The native
probe and its branch-image/GA consumers stay until runtime qualification and owner
review establish replacement compatibility. See the
[task guide](../website/docs/benchmarking/sr-bench/tasks-and-targets.md#repeated-prefix-cache-diagnostic)
and [result contract](../website/docs/benchmarking/sr-bench/cache-probe-results.md).
Its versioned `cache_probe_compatibility` report projection supplies the native
Router/baseline summary and turn fields to the existing release-report readers.
Extract that object as the `--cache-aggregate` input. Unknown or unqualified
observations carry validation failures, and the rest of the release evidence
remains required; a compatible cache report does not establish release readiness.

## Router Memory cold start

`memory_coldstart/` replays a month of conversations from one synthetic user
through Router Memory. Each session opens with questions about earlier sessions
and then stores its own turns. Writes go through the router's chunk store into
the in-memory backend, and reads go through `Store.Retrieve` and the default
memory filter. It needs no model or service.

```bash
make run-memory-coldstart
make run-memory-coldstart GO_TOOL_ARGS="-json /tmp/memory-coldstart.json"
make test-memory-coldstart
```

Questions are grouped by phase: `no_memory` (the fact was never stated),
`first_seen`, `recurring`, and `stale_or_conflicting` (the user has corrected
the fact). The table counts, per phase:

- `hit`: retrieval returned something, which is when the router records a
  `used` memory receipt;
- `right`: a retrieved memory holds the needed fact, and `top-1` when it ranks
  first;
- `stale`: a superseded fact was injected;
- `ungrounded`: the needed memory was not retrieved, so a small model would
  answer without it.

Receipts and metrics only show `hit`. Deterministic embeddings match words, not
meaning, so the rates depend on the scenario wording and the threshold, and
they don't predict production numbers. The in-memory backend also ignores
hybrid search and adaptive thresholds. Answer correctness and cost need a live
model; the JSON report records the memories each question would inject.

## Results and reproducibility

Use a new output directory for each run. At minimum, record:

- source revision and immutable image identity;
- endpoint implementation and served model name;
- dataset revision, sample count, seed, and filters;
- generation settings and concurrency;
- hardware and relevant runtime versions;
- every threshold used to produce a pass/fail verdict.

Do not present a smoke limit, synthetic fixture, or dry run as a full benchmark.
Do not commit raw prompts, responses, headers, or environment captures until
they have been checked for credentials and user data.

## Contributor checks

Run the lightweight benchmark tests without starting model servers:

```bash
python -m pytest \
  bench/test_*.py \
  bench/grounded_fusion/test_*.py \
  bench/router_flow/real_eval/test_*.py
```

`make test-bench-tools` runs the registered benchmark checks, including
`make test-agent-task-bench`. Evaluation & Quality owns the agent-task check.
It installs the CLI prerequisite and compares the retained runner with sr-bench
through a local HTTP endpoint, without models or credentials. Run
`make verify DOMAIN=agent-task-bench` for the same explicit integration check.

`make test-cache-probe-bench` compares native and sr-bench cache observations
against local HTTP fixtures, checks the shared usage receipts, and runs both
release-report cache readers against the resulting artifacts. Evaluation &
Quality owns this check through `cache-probe-bench`; `make test-bench-tools` and
the existing bench-tools CI job include it. `make verify DOMAIN=cache-probe-bench`
runs the same check without models or containers.

When changing a CLI, update its `--help`, tests, and this index only if the
reader's choice of runner or first command changes. Detailed experiment design
belongs with the runner that implements it.

### Fault proxy streaming checks

The fault proxy forwards SSE events as they arrive from upstream. Optional
`--stream-frames` shaping forwards the first requested content events live and
repeats them if needed before forwarding the terminal event. Events after the
terminal event, including usage and `[DONE]`, are preserved. `--stream-interval-ms`
adds pacing between forwarded events; it does not remove upstream delays.

Run `make soak-test` and `python -m pytest bench/test_openai_fault_proxy.py -q`
for buffered and streaming behavior coverage. The PR core-quality workflow runs
both commands in **Soak behavior (PR head)** on the exact PR head commit and
records that SHA in its job summary.
