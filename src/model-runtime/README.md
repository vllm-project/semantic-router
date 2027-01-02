# vLLM Semantic Router model runtime

`vllm-srun` serves the router's models (decision models, classifiers,
embedders and rerankers) behind one HTTP contract. One process can serve
several models. The router manages it for `model_runtime` deployments.
Use `vllm-sr serve ARTIFACT --engine` for a managed instance with a Dashboard
and public System One API. Use `vllm-srun serve` to operate a worker directly,
including its classify, embeddings, rerank and bundle APIs.

Every router image ships it; it is not published to PyPI. To run it on your
own machine, install it from a checkout of the repository, after PyTorch from
the [index that matches your hardware](https://pytorch.org/get-started/locally/)
(CPU, CUDA or ROCm). On ROCm, answers byte-identical to the released model
packages are guaranteed in the router images, which carry the release's own
PyTorch build.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install ./src/model-runtime
vllm-srun serve vllm-sr/Decision-2.0-Kai-0.6B --device cpu --port 8100
curl -s localhost:8100/v1/decisions -H 'content-type: application/json' -d '{
  "state": "Write a Python function that merges two sorted lists.",
  "questions": {
    "domain": {"type": "choice", "instructions": "Which domain is this?",
               "criteria": {"code": "Programming", "math": "Mathematics", "other": "Anything else"}},
    "reasoning": {"type": "noul", "instructions": "Does this need multi-step reasoning?"}
  }
}'
```

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/decisions`, `POST /v1/systemone` | Choice, Noul and Score answers, plus Box, Set and Span where a model declares them, and `images`, `assets` and `videos` for models that read them (Decision 3.0). `/v1/systemone` accepts System One requests as the official SDKs send them (assets, multipart and compressed bodies, the long-context header) and answers a request with a failed question as a whole; the differences from System One are listed in the [reference](../../website/docs/model-runtime/reference.md#system-one-compatibility) |
| `POST /v1/classify` | Fixed heads: label distributions, label scores and token spans over texts, pairs or grounded answers |
| `POST /v1/embeddings` | OpenAI-compatible embeddings with dimensions and layer exits |
| `POST /v1/rerank` | Pair scores of documents against a query |
| `POST /v1/bundle` | Several surface requests, for one or more models, in one call |
| `GET /v1/models` | Identity, surfaces, heads, limits, placement, engine arguments, numerics, plugins and golden-check status per model |
| `GET /health`, `GET /health/live` | Readiness (gated on golden answers) and liveness |
| `GET /metrics` | Prometheus metrics |

The contract is
[`vllm_srun/api/openapi.yaml`](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/vllm_srun/api/openapi.yaml)
and the design is
[`docs/design.md`](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/design.md).

## Complete input coverage

Native questions retain their model's ordinary input-fitting behavior by
default. An accepted request or its token usage does not prove that every
supplied part was read. Set `require_full_input: true` on a question when that
guarantee is required. It covers **all** supplied state parts, including context
outside `over`, and cannot be combined with `overflow: truncate`.

A strict question succeeds only when every part fits or its supported windows
cover all tokens and every scored word completely. Otherwise the question
returns `max_length_exceeded` (or `scan_budget_exceeded` beyond the scan limit).
Success includes `input_coverage: "complete"` on its answer. Native Set reports
the proof on `sets.<id>` and every `answers.<id>.<label>` answer; Span reports it
on `answers.<id>`. Errors and ordinary questions omit this proof.

Router tasks that require full input consume this proof before accepting an
answer. Missing proof, including from an older attached worker, is an unknown
result, never evidence that content is clean or grounded. Composed Set requires
the proof from every constituent Noul question. Complete coverage describes
what was read; it does not establish prediction accuracy.

## Built-in models

`vllm-srun models` lists the built-in models with their pinned
revisions. Every package is verified against its manifest or the pinned file
digests before load, and code shipped inside packages is never executed.

## External NLI models

Compatible ModernBERT NLI sequence classifiers also serve `/v1/decisions`
with `choice` and `noul` questions. Their label metadata must name
exactly `entailment` and `not_entailment`; label order and case do not matter.
Ternary NLI models keep their fixed heads on `/v1/classify`. Their decision
normalization contract is deferred to a follow-up.

For example, build the local image and serve the independent Apache-2.0
zero-shot model through an engine-mode listener:

```bash
make vllm-sr-build VLLM_SR_IMAGE=semantic-router-nli:local
python -m pip install -e src/vllm-sr
cat > nli-config.yaml <<'YAML'
version: v0.3
listeners:
  - name: nli
    address: 127.0.0.1
    port: 8899
    systemone:
      models: [nli]
global:
  model_catalog:
    system:
      decision_model:
        deployment: nli
    deployments:
      nli:
        provider: model_runtime
        artifact: MoritzLaurer/ModernBERT-base-zeroshot-v2.0
        revision: d421c4545a438fd006fb43f8b981c5d908faa1e1
        public_name: nli
        device: cpu
YAML
VLLM_SR_IMAGE=semantic-router-nli:local vllm-sr serve --engine \
  --config nli-config.yaml --platform cpu --minimal --image-pull-policy never
curl -s localhost:8899/v1/decisions -H 'content-type: application/json' -d '{
  "model": "nli",
  "state": "Write a Python function to sort a list.",
  "questions": {
    "domain": {
      "type": "choice", "instructions": "This request is about {label}.",
      "require_full_input": true,
      "criteria": {"code": "programming", "math": "mathematics", "travel": "travel planning"}
    },
    "code": {"type": "noul", "instructions": "This request is about programming."}
  }
}'
```

NLI Choice instructions are a hypothesis template with exactly one `{label}`
placeholder; descriptions fill it, and null descriptions use the option key.
Noul instructions are an affirmative hypothesis, not a question. A supplied
`true` description overrides that hypothesis; a non-null `false` description
is rejected because false is defined as non-entailment. Choice scores use
softmax over the candidates' entailment logits. Noul uses the entailment
probability against `not_entailment`.
These are model scores, not calibrated confidence. Score, Set and Span are
unsupported. Inspect `/v1/models` for the model's surfaces and question types.

Sequence classification also accepts `{text, text_pair}` inputs, framed by
the model tokenizer. Pairs reject overflow by default. `overflow: truncate`
keeps all of `text_pair` and truncates only `text`; pair windowing is
unsupported. Decision hypotheses always reject overflow. Each choice needs
one pair; the runtime batches and deduplicates pairs but does not turn NLI
into a joint multi-question forward. At most 2048 hypotheses fit one request.
Strict questions preserve `require_full_input: true` and return
`input_coverage: "complete"` only after every whole premise/hypothesis pair
has been accepted and scored successfully. Errors omit the proof.

Unregistered Hub models require a 40-character revision. Their package
digests are verified, but a ready model without recorded golden answers is
still reported as `unverified`.

Vela 3.1-fast's released `render31.py` fingerprint selects described yes/no
questions: `criteria: {"false": "can wait", "true": "needs immediate action"}`
renders descriptions on the `no` and `yes` options. Legacy Vela 3.0 packages
keep bare yes/no questions and reject descriptions. The renderer is hashed,
not imported; an unknown fingerprint is rejected rather than silently using
legacy semantics. Router-option schema expansion remains unchanged, matching
the published package's outer router path. This does not change the default
model or thresholds, or establish full-checkpoint parity.

## Plugins

Families, engines and accelerators are entry-point plugins; batching is the
runtime's own, set by the engine arguments (`--max-num-seqs`,
`--max-num-batched-tokens`, `--batch-window-ms`, `--dtype`,
`--enable-shared-context`).
[`examples/third_party_plugin`](https://github.com/vllm-project/semantic-router/tree/main/src/model-runtime/examples/third_party_plugin)
is a complete out-of-tree family and engine to start from.

## Optional CPU placement for a single NPU worker

On Linux, host threads that submit device work can land on different NUMA
nodes. To compare a worker's usual placement with a single-node CPU mask,
run the following from `src/model-runtime` in a job with one visible NPU.
Set `MODEL` to the local model directory.

```bash
python tools/npu_numa.py --cores 8 --dry-run
python tools/npu_numa.py --cores 8 -- vllm-srun serve "$MODEL" --device npu:0
```

The launcher chooses the lowest numbered NUMA node with enough allowed
physical cores. It takes one logical CPU per core within the inherited CPU
mask. Use `--node N` before `--` to select a node explicitly after checking
the machine's topology. The automatic choice makes no assumption about
which node is closest to the NPU. Missing topology or insufficient cores
stop the launch. The dry run prints the selection to stdout. A real launch
reports it on stderr, applies the mask and replaces itself with the command.

New worker threads inherit this initial affinity. The launcher leaves
memory policy, device selection and runtime defaults unchanged. CPU masks
do not reserve cores and libraries may set their own affinity. Compare
identical inputs with and without the launcher, recording thread counts,
throughput and tail latency. Some libraries size thread pools at startup.

## Development and tests

From a repository checkout, `make model-runtime-install` installs the runtime
in editable mode with CPU PyTorch, every engine and the test extras.

```bash
make model-runtime-install
make model-runtime-test
```

The tests generate tiny random-weight Qwen3 and Qwen3.5 packages, check the
native backbones bit for bit against the Transformers reference on CPU,
validate every response against the OpenAPI contract and run the server over
a Unix socket and TCP. GPU tests are marked `gpu` and skip on CPU hosts.
