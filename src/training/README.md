# Model training

This tree is the canonical source for producing, evaluating, and packaging the
models maintained with Semantic Router. Public artifacts map to their local
owners in [`model_artifacts.json`](model_artifacts.json). The Vela collection
includes the shared Base, Embedding, Reranker, and eight classifiers. Historical
MOM artifacts retain their original training owners.

## Top-level ownership

| Directory | Responsibility |
| --- | --- |
| `control_plane/` | shared training-contract validation and classifier provenance binding |
| `model_classifier/` | intent, policy, feedback, modality, PII, and safety classifiers |
| `model_embeddings/` | text, reranking, and multimodal embedding families |
| `model_eval/` | cross-family evaluation utilities |
| `model_experiment/` | experiments that are not release owners |
| `model_selection/` | learned model-selection research |
| `kv_mapper/` | cross-model KV mapper artifacts, ridge fit and distillation (#2976) |

Each release-owning family has a focused directory with a README,
machine-readable configuration, explicit data/output paths, train and export
entrypoints, and lightweight contract tests. Model weights, datasets, caches,
checkpoints, and run logs stay outside Git.

## Legacy classifier launchers

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) before
running the legacy classifier shell scripts or the `train-mmbert32k-feedback`,
`train-mmbert32k-intent`, `train-mmbert32k-factcheck`, and
`train-mmbert32k-pii*` Make targets. These
launchers use each task's existing project with `uv run --locked --project`;
uv prepares its environment from the committed lockfile without a manual pip
install or virtual environment activation. Model and dataset downloads still
require network access, and GPU training requires a compatible driver.

From the repository root, run all four legacy classifier tasks on a smaller
sample with their existing model and LoRA settings:

```bash
TRAINING_WORK_DIR="$PWD/.cache/training-smoke" \
  EPOCHS=1 BATCH_SIZE=2 MAX_SAMPLES=200 \
  bash src/training/model_classifier/train_mmbert_gpu.sh
```

The default settings remain 10 epochs, batch size 64, and 10,000 samples.
`TRAINING_WORK_DIR` controls intermediate outputs; `MODEL_OUTPUT_DIR` defaults
to its `models` subdirectory. The modality-only launcher also uses its own
locked project for the GPU diagnostic, training, and inference demo:

```bash
EPOCHS=1 BATCH_SIZE=2 MAX_SAMPLES=200 \
  bash src/training/model_classifier/modality_routing_classifier/run_training.sh
```

The feedback target accepts local model and data directories, or remote inputs
at fixed revisions. For local inputs, the data directory must contain explicit,
isolated `train.jsonl` and `validation.jsonl` splits in the
[feedback trainer's format](model_classifier/user_feedback_classifier/README.md):

```bash
make train-mmbert32k-feedback \
  FEEDBACK_MODEL_NAME="/artifacts/feedback-base" \
  FEEDBACK_DATA_SOURCE="/artifacts/feedback-data" \
  FEEDBACK_EPOCHS=1 TRAIN_BATCH_SIZE=2 FEEDBACK_MAX_SAMPLES=200
```

For the default remote model (`vllm-sr/mmbert-32k-yarn`) and dataset
(`vllm-sr/feedback-detector-dataset`), supply `FEEDBACK_MODEL_REVISION` and
`FEEDBACK_DATASET_REVISION` as immutable commit IDs. Override
`FEEDBACK_MODEL_NAME` or `FEEDBACK_DATA_SOURCE` to use other reviewed inputs.
Missing remote revisions fail before creating outputs or preparing an
environment. `FEEDBACK_MAX_SAMPLES` is optional and limits each split; leaving
it unset preserves the trainer's full-data default. The existing defaults remain
10 epochs, LoRA rank 64, and alpha 128, with outputs under
`models/mmbert32k-feedback-detector*`.

`make train-mmbert32k-all` starts with feedback and forwards these same Make
overrides to its recursive targets. It stops if any trainer fails.

Start with the public [model training guide](../../website/docs/training/training-overview.md)
to choose a model family. Use the README beside a trainer for its environment,
data preparation, commands, evaluation, and artifact format.

## Environment setup

Install each area from its own directory. Where a lock exists, run
`uv sync --locked` there. Areas without a `uv.lock` still use the requirements
file named in that area's README. Optional dependency groups stay in the area
README. [`tests/test_uv_setup_table.py`](tests/test_uv_setup_table.py) compares
this table with every `uv.lock` under this tree.

| Area | Locked | Setup |
| --- | --- | --- |
| [`kv_mapper`](kv_mapper/) | yes | `uv sync --locked` |
| [`model_classifier/classifier_model_fine_tuning_lora`](model_classifier/classifier_model_fine_tuning_lora/) | yes | `uv sync --locked` |
| [`model_classifier/domain_classifier`](model_classifier/domain_classifier/) | yes | `uv sync --locked` |
| [`model_classifier/escalation_risk`](model_classifier/escalation_risk/) | yes | `uv sync --locked` |
| [`model_classifier/fact_check_fine_tuning_lora`](model_classifier/fact_check_fine_tuning_lora/) | yes | `uv sync --locked` |
| [`model_classifier/hallucination_detection_classifier`](model_classifier/hallucination_detection_classifier/) | yes | `uv sync --locked` |
| [`model_classifier/modality_routing_classifier`](model_classifier/modality_routing_classifier/) | yes | `uv sync --locked` |
| [`model_classifier/pii_model_fine_tuning_lora`](model_classifier/pii_model_fine_tuning_lora/) | yes | `uv sync --locked` |
| [`model_classifier/prompt_guard_fine_tuning_lora`](model_classifier/prompt_guard_fine_tuning_lora/) | yes | `uv sync --locked` |
| [`model_classifier/safety_classifier`](model_classifier/safety_classifier/) | no | no `uv.lock` yet |
| [`model_classifier/user_feedback_classifier`](model_classifier/user_feedback_classifier/) | yes | `uv sync --locked` |
| [`model_embeddings/domain_adapted_embeddings`](model_embeddings/domain_adapted_embeddings/) | no | no `uv.lock` yet |
| [`model_embeddings/mmbert_32k`](model_embeddings/mmbert_32k/) | yes | `uv sync --locked` |
| [`model_embeddings/multimodal/large`](model_embeddings/multimodal/large/) | yes | `uv sync --locked` |
| [`model_embeddings/multimodal/small`](model_embeddings/multimodal/small/) | yes | `uv sync --locked` |
| [`model_eval`](model_eval/) | yes | `uv sync --locked` |
| [`model_experiment/mmlu_pro_solver_lora`](model_experiment/mmlu_pro_solver_lora/) | yes | `uv sync --locked` |
| [`model_selection/rl_model_selection`](model_selection/rl_model_selection/) | yes | `uv sync --locked` |

## Torch build

Areas that train on a GPU choose the `torch` build with an extra.
[`model_embeddings/multimodal/small`](model_embeddings/multimodal/small/) is
the reference. Run one of these in the area's directory:

| Machine | Command |
| --- | --- |
| NVIDIA GPU | `uv sync --locked --extra cuda` |
| No GPU | `uv sync --locked --extra cpu` |
| AMD GPU (Linux) | `uv sync --locked --extra rocm` |

- `cuda` installs the default PyPI wheel, which is the CUDA build on Linux.
- `cpu` installs from `https://download.pytorch.org/whl/cpu`.
- `rocm` installs from `https://download.pytorch.org/whl/rocm7.1`, applies on
  Linux only, and also installs `triton-rocm` from that index.
- The three extras are declared as conflicts in `[tool.uv]`, so only one can be
  installed. Without an extra, `uv sync --locked` installs no `torch`.
- Areas that do not declare these extras install the default PyPI `torch` with
  `uv sync --locked`.

## Training control-plane contract

`semantic-router.training/v2` defines shared resources and messages for selector
training and neural fine-tuning. The contract package defines shared types;
[Go management](../../dashboard/backend/training/README.md) implements durable
resources, run/attempt state, events and the first management HTTP operations.
New runs remain `pending` until a coordinator dispatches work. Worker scheduling,
capability integration, qualification publication and Console training flows
remain follow-up work.

v2 replaced v1 when the Router's embedded Candle and ONNX Runtime runtimes were
removed. Classifiers qualify on the model runtime, and v1 documents are refused.

The canonical [Go contract](../semantic-router/pkg/trainingcontract/) generates
[JSON Schema](../semantic-router/pkg/trainingcontract/training-v2.schema.json) and
[Console types](../../dashboard/frontend/src/generated/trainingContract.ts).
[Python validation](control_plane/contracts.py) consumes that schema directly.
The [OpenAPI contract](../semantic-router/pkg/trainingcontract/training-v2.openapi.yaml)
defines management operations, ownership, output discovery, submission idempotency,
cancellation and retry semantics.

`APIError.code` is an open string. New codes may be added within v2 without a
contract-version bump; existing codes retain their meanings. Clients must accept
unknown codes and handle them as generic errors using HTTP status and `message`.
The OpenAPI error response lists the well-known codes and their HTTP statuses.

Starting from a run ID, clients follow `RunGraph.outputs` to artifacts and
evaluations. Artifact variants map logical relative file names to owned handles,
so clients can reconstruct a model's file layout. The contract also defines
qualification evidence and binding proposals; their management routes remain
planned. The OpenAPI operation descriptions specify output discovery.

### Profiles and provenance

Profiles describe the dataset and output shape; `target_contract` selects the
selector, label-scores or spans profile. These shapes are distinct, and declaring
one does not imply that a worker supports it. The optional pinned `base_model`
belongs to the frozen run spec, allowing different base models to use one snapshot.
Classifier label indices must be non-null integers forming a unique, contiguous
sequence starting at zero; Go and Python both reject `null` indices.
Trainer-specific parameter validation belongs to the capability planner.

Go management owns resource identity, ownership, profile compatibility and state
transitions. Python validates message structure. The provenance envelope links
outputs to their run, task, attempt, snapshot and trainer; its optional
`manifest_bundle` preserves the existing
[Router Model provenance contract](model_eval/provenance/README.md).
Before publishing classifier qualification evidence,
[validate_classifier_provenance](control_plane/provenance.py) validates that bundle
and binds its label mapping and base model to the profile and frozen run spec.
It also requires the variant's complete file names, digests and sizes to match an
evaluated artifact manifest, then verifies the actual bytes through a worker-owned
handle resolver. The resolver supplies immutable files for the variant being
qualified; local paths remain private to the adapter.
Structural acceptance of a worker result alone does not qualify an artifact.

### Worker lifecycle

Workers receive frozen inputs, resolved input variants and run/task/attempt IDs.
They execute tasks; Go management checks dependencies and derives run status.
The [worker integration boundary](../../dashboard/backend/training/README.md#connecting-a-worker)
defines dispatch, dependency-output resolution and restart recovery.
The allowed run transitions are:

```text
pending -> running -> succeeded | failed
pending | running -> cancelling -> cancelled
failed | cancelled -> pending  (explicit retry)
```

`skipped` is a task-only dependency outcome. Worker submit, inspect and cancel use
`attempt_id`; submit is idempotent by that ID, including after a lost response.
Management must persist attempt identity before dispatch and reconcile it after
restart. The worker job handle is an opaque acknowledgement.

Workers report running, succeeded, failed or cancelled. Only successful results
publish outputs. Management validates them, assigns resource IDs and publishes the
resources, run output IDs and task outcome together. Evaluation and qualification
reuse published variant IDs. A protocol-invalid final result becomes a failed
attempt with diagnostics.

### Capability catalog and planning

The capability layer resolves a requested training outcome across independently extensible
trainer, architecture, hardware, artifact, and runtime capabilities without central switch
statements or hard-coded UI enums. Capability IDs follow `<domain>/<name>@<version>`
(e.g. `trainer/hf-peft@v1`, `architecture/hf-modernbert@v1`, `hardware/rocm@v1`, `runtime/model-runtime@v1`).

Training hardware requirements remain distinct from inference qualification hardware requirements:
a neural model trained on CUDA/ROCm GPUs may be planned and qualified across multiple runtime targets
(such as `runtime/model-runtime@v1`, the model runtime's OpenAPI 2.x contract, on a CPU or an AMD GPU).
The built-in catalog qualifies ModernBERT label-score and span classifiers from Safetensors
checkpoints on the model runtime and selectors on the native runtime. When a registered runtime
accepts only another format, the planner schedules the conversion a registered rule provides.

Clients query `GET /capabilities` to discover supported descriptors and `POST /capabilities/plan`
to validate proposed combinations. Unsupported combinations return stable machine-readable reason
codes (such as `INCOMPATIBLE_HARDWARE`, `INCOMPATIBLE_ARCHITECTURE`, `UNSUPPORTED_TARGET`,
`MISSING_FORMAT_CONVERSION`) and actionable remediation messages.

### Generate and verify

From the repository root, run `make training-contract-generate` after changing Go
types or the default capability descriptors, then `make training-contract-check`
to check generated drift, Go semantics, Python schema validation and provenance
compatibility. In `dashboard/frontend`,
run `npx vitest run src/utils/trainingContract.test.ts` for Console consumption.

The shared [selector and neural fixtures](../semantic-router/pkg/trainingcontract/testdata/)
exercise management/worker exchanges and output discovery across Go, Python and
TypeScript. Their IDs and digests are examples, not downloadable model artifacts.
These checks need no trainer, GPU or running management service; they do not
replace the [management HTTP tests](../../dashboard/backend/router/training_routes_test.go),
which exercise authenticated API requests, restart recovery and mock-worker
publication. See the management README for their commands.
