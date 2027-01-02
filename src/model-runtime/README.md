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

Vela 3.1-fast's released `render31.py` fingerprint selects described yes/no
questions: `criteria: {"false": "can wait", "true": "needs immediate action"}`
renders descriptions on the `no` and `yes` options. Legacy Vela 3.0 packages
keep bare yes/no questions and reject descriptions. The renderer is hashed,
not imported; an unknown fingerprint is rejected rather than silently using
legacy semantics. Router-option schema expansion remains unchanged, matching
the published package's outer router path. This does not change the default
model or thresholds, or establish full-checkpoint parity.

## MOBIUS-1 text with tensor parallelism

One replica can span two CUDA GPUs (tested on NVIDIA L20) or two or four
Ascend 910B2 NPUs on one host. Use the complete pinned `vllm-sr/mobius-1`
package, including the vision files, even though TP serves text only.

For two GPUs with native BF16 support, use a CUDA build of PyTorch with NCCL.

```bash
vllm-srun serve vllm-sr/mobius-1 --engine native --dtype bfloat16 \
  --device cuda:0,1 --tensor-parallel-size 2
```

For Ascend, use compatible versions of PyTorch, `torch_npu`, CANN and HCCL.

```bash
vllm-srun serve vllm-sr/mobius-1 --engine native --dtype bfloat16 \
  --device npu:0,1 --tensor-parallel-size 2
```

For four NPUs use `--device npu:0,1,2,3 --tensor-parallel-size 4`. The list
gives visible device indices in rank order. The default size of 1 keeps
ordinary single-device placement. With `vllm-srun serve --models models.yaml`,
set the size per model. This example caps each NPU at 48 GiB.

```yaml
models:
  - model: vllm-sr/mobius-1
    device: "npu:0,npu:1"
    tensor_parallel_size: 2
    memory_budget_gib: 48
```

Check `GET /health` and the model's `device`, `modalities` and `golden.status`
in `GET /v1/models`. For the pinned BF16 release on Ascend 910B2, expect
`matched`, reference `npu:Ascend910B2`, and six matches (three questions
checked twice against a native single-device recording). A failed group
cannot fall back to a single device.

On L20, expect `unverified` with no reference and zero comparisons. One L20
cannot fit the BF16 backbone. The runtime requires complete, identical
answers on two startup runs. This checks repeatability only. A matching
CUDA reference, when available, must pass. For a short request without
starting HTTP, run `python examples/mobius_cuda_tp2.py`.

**Validate routing thresholds at each TP size.** On an Ascend 910B2 synthetic
4,096-token request, TP4 previously moved difficulty confidence from
0.2621 to 0.3006, crossing a 0.30 cutoff. With complete dot products,
one device, TP2 and TP4 all returned 0.2621 on that input. Passing the
startup check gives no error bound for other requests. Review the
[accuracy and memory measurements](docs/records/mobius-tp4-precision.md)
and [replay representative inputs](docs/records/mobius-tp4-precision.md#reproduce-a-comparison)
before switching a threshold-sensitive route.
See [placement and verification](docs/design.md#1011-tensor-parallel-placement)
for memory limits and recovery.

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

From `src/model-runtime`, run the configuration, tiny-weight and service
tests in an environment with the test dependencies. The second command
requires two assigned NPUs and a local copy of the pinned package. Set
`SR_TEST_TP_SIZE=4` to repeat it with four assigned NPUs.

```bash
python -m pytest -q -m 'not npu' tests/test_tp_config.py \
  tests/test_tp_mobius.py tests/test_tp_deployment.py
SR_TEST_NPU=1 SR_TEST_TP_SIZE=2 SR_MOBIUS_PATH=/path/to/mobius-1 \
  python -m pytest -q -m npu tests/test_tp_mobius.py tests/test_tp_deployment.py
```
