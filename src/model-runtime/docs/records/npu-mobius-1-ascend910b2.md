# mobius family on Ascend 910B2 (`ascend910b`)

`vllm-sr/mobius-1` (pinned `e17c4ecd996d9f798a9ac6d5f3c2544ee79ea729`, BF16
text backbone + 4 text extension packages) runs on one 64 GB Ascend 910B2 NPU
(`--device npu`) with zero-copy shared-state FIA branch attention and fused
Gemma RMSNorm / QK-norm-RoPE head preparation. On real weights, the Ascend
910B2 approximate kernels deliver **1.15–2.92×** faster request latency and
throughput (**1.7–2.0×** on short core requests, **1.15–1.40×** on long-state
and multi-extension requests, and up to **2.92×** on high-fanout shared-state
batches, reaching **100.0 questions/s** at 1,024 questions with flat **54.1 GiB**
peak HBM), **100.0% decision agreement** against the exact NPU reference across
core questions, 100% matching extension labels, extracted values/texts/offsets,
and character spans across `verify`, `extract`, `relation`, and `span` (with
max numeric probability drift `0.0214`), and golden answers matching
`rocm:gfx942` within `0.0023` (max `0.002226`).

- **Date:** 2026-12-27.
- **Hardware:** one Ascend 910B2 (`soc_version`: `ascend910b`, 60.96 GiB usable
  HBM), aarch64 host.
- **Stack:** Python 3.10.12, CANN 9.1.0 (`V100R001C11SPC001B243`), PyTorch
  2.10.0, `torch_npu` 2.10.0.post7, `tokenizers` 0.23.3, `safetensors` 0.8.0.
- **Package:** `vllm-sr/mobius-1` at `e17c4ecd996d9f798a9ac6d5f3c2544ee79ea729`
  (verified identity `8e12d367605417b169cba87ae1ce36f107b81bfd8928e887c5c71f262a726424`).
  Because PyTorch 2.10 does not ship the Lanczos image resize (`images.lanczos_available()`
  is `False`), the 1.92B vision tower and `box`/`track` extensions stay
  unloaded; the 26.51B BF16 text backbone, FP32 readout, and all four text
  extension packages (`verify`, `extract`, `relation`, `span`) load onto a
  single 910B2 card.

## What changed

1. **Zero-copy shared-state branch attention** (`accel/npu_branch_attention.py`,
   registered as `branch_attention` / `torch-npu-fia`, `exact=False`, on
   `ascend910b`): replaces O(blocks) per-segment PyTorch SDPA calls
   (`SegmentAttention`) with `torch_npu.npu_fused_infer_attention_score`
   (`input_layout="TND"`, native 16× GQA, `softmax_lse_flag=True`). Full layers
   attend every block of a shared state to the state keys in place and merge
   with own-block attention via exact online-softmax LSE combination
   (`o2 + (o1 - o2) * sigmoid(l1 - l2)`). Sliding-window layers split short
   blocks (`<= window // 2`) into an unmasked shared-state suffix (zero-copy)
   plus a small right-aligned band (`sparse_mode=4`, `pre_tokens=max_b - 1,
   next_tokens=0`). On the last layer (`last=True`, unrouted forwards), only
   the readout rows compute queries.
2. **Fused centered RMSNorm & Q/K head prep** (`accel/npu_fused.py`, registered
   as `centered_rmsnorm` and `head_prep` / `torch-npu-fused`, `exact=False`, on
   `ascend910b`): `torch_npu.npu_gemma_rms_norm` for `CenteredRMSNorm` and
   `torch_npu.npu_rms_norm` (cached unit weights) + `torch_npu.npu_rotary_mul`
   for Q/K norm and RoPE.
3. **NPU placement, kept-context memory, and cache management**
   (`plugins/base.py`, `torch_accelerator.py`, `runtime.py`,
   `families/mobius/family.py`, `engines/native/contexts.py`,
   `engines/native/engine.py`, `scheduler/calibration.py`):
   - `ModelSpec.unloaded_parameters` subtracts the skipped 1.92B vision tower
     from the placement estimate (`60.26 GiB -> 56.32 GiB`), allowing
     `--device npu` to place `vllm-sr/mobius-1` cleanly within 60.59 GiB free
     HBM on a single 910B2.
   - `contexts.byte_limit`, `calibration.gpu_memory`, `engine._empty_cache`, and
     `runtime.release_device_cache` share `vllm_srun/torch_accelerator.py`,
     dispatching through `torch.accelerator` and falling back to
     `torch.<device>` only on recognized unsupported-allocator errors (such as
     `torch_npu` on PyTorch 2.10 or MPS on PyTorch 2.11) while propagating
     genuine device faults and OOMs; `MuseGlimmerBackbone.tiled` checks
     per-kernel shape eligibility (`supports_shape`) and excludes CPU tensors.
4. **Golden answers and default consent** (`registry/golden_answers_mobius.json`,
   `families/mobius/bases.py`, `families/mobius/family.py`): recorded
   `npu:Ascend910B2` golden answers via `tools/golden_answers.py`. Unquantized
   BF16 text-only (`not reads_images`) `muse_glimmer` packages consent to
   `branch_attention`, `centered_rmsnorm`, and `head_prep` on `npu:ascend910b`
   by default (vision-enabled packages, `qwen3_5` / MOBIUS-1 Flash, and
   quantized packages stay off unless explicitly opted in;
   `NPU_MOBIUS_APPROXIMATE=0` or `--batch-invariant` forces the exact reference
   path).

## Memory footprint on 1× Ascend 910B2

Measured on `vllm-sr/mobius-1` (`device="npu"`, `max_num_batched_tokens=8192`):

| Stage | Value |
| --- | --- |
| Loaded parameters (text backbone + readout) | 26,511,646,720 (vision 1,921,845,760 unloaded) |
| Placement estimate (`ModelSpec.unloaded_parameters`) | 56.32 GiB |
| Resident HBM after load (incl. 4 text extension adapters) | 52.13 GiB allocated / 52.31 GiB reserved (8.13 GiB free of 60.96 GiB) |
| Peak allocated HBM — 16 / 64 / 128 / 256 questions | 53.00 / 53.67 / 54.28 / 54.41 GiB |
| Peak allocated HBM — 512 / 1,024 questions (`context_split`) | 54.11 / 54.11 GiB |

Kept-state `context_split` bounds peak device memory cleanly under 54.5 GiB all
the way to 1,024 questions (48,050 input tokens) on a single 64 GB card.

## Golden answers

Recorded with `tools/golden_answers.py vllm-sr/mobius-1 --device npu:0 --offline`
and verified by `Runtime` readiness (`status: matched`, `6/6`, reference
`npu:Ascend910B2`):

| Arm | Run-to-run drift | vs `rocm:gfx942` (`GPU_TOLERANCE=0.02`) | Golden latency |
| --- | ---: | --- | ---: |
| Exact NPU reference (`NPU_MOBIUS_APPROXIMATE=0`) | 0.0 | 3/3 match, max drift `0.000761` | 226.1 ms |
| Default Ascend 910B kernels (`torch-npu-fia` + `torch-npu-fused`) | 0.0 | 3/3 match, max drift `0.002226` | **130.4 ms** (1.73×) |

Both arms pass startup readiness against the recorded `npu:Ascend910B2`
reference (`checked=6, matched=6`; exact vs default golden drift is `0.00146`).

## Accuracy & parity (default Ascend 910B vs exact NPU reference)

### Core questions (`noul`, `choice`, `score`, `set`)

1. **Diverse validation suite (507 questions):** 10 realistic core requests
   spanning billing, coding, math, security, medical triage, legal, finance,
   Chinese multilingual, and long states exceeding the 2,048-token sliding
   window (`2,676` and `5,146` tokens), plus `N=16 / 64 / 128 / 256`
   many-question requests (`~1,800`-token shared state):
   - **Identical decisions:** **507 / 507 (100.0%)** (`0` flips)
   - **Probability gap:** median **`0.000354`**, p99 **`0.016825`**, max **`0.018692`**
     (all 507 questions under `GPU_TOLERANCE = 0.02`, and median tighter than
     the MI300X BF16 self-consistency floor of `0.0004` in
     [`rocm-mobius-1-parity.md`](rocm-mobius-1-parity.md)).
2. **Large-scale `context_split` suite (`N=512` and `N=1,024`, 1,536 questions):**
   - `N=512`: **512 / 512 (100.0%)** identical decisions, median gap **`0.000296`**, p99 **`0.007595`**, max **`0.009505`**.
   - `N=1,024`: **1,024 / 1,024 (100.0%)** identical decisions, median gap **`0.000257`**, p99 **`0.007354`**, max **`0.009505`**.
   - Combined core total across all workloads: **2,043 / 2,043 (100.0%)** identical decisions (`0` flips, max gap `0.018692 < 0.02`).

### Text extensions (`verify`, `extract`, `relation`, `span`)

Three multi-extension requests exercising all four real text extension packages
(including forked `extract` v2 and forked `span` sharing one forward with
`verify`, `relation`, and core `choice`):

| Request | `verify` | `extract` (value, text, offsets) | `relation` (top label) | `span` (labels, texts, offsets) | Max numeric drift |
| --- | --- | --- | --- | --- | ---: |
| `ext_grounded_bad` | `0.00592` vs `0.00586` (same 2 unsupported spans) | 2/2 identical (`1999-03-03`, `1250`) | `none` / `none` | 3/3 identical (`Jane Roe`, `Acme`, `Paris`) | `0.0214` (`relation` prob) |
| `ext_grounded_good` | `0.98330` vs `0.98327` (0 unsupported spans) | 1/1 identical (`Tokyo`) | `capital_of` / `capital_of` | 3/3 identical (`Tokyo`, `of Japan`, `Greater Tokyo`) | `0.0076` |
| `ext_plain_text` | — | 2/2 identical (`1999-03-03`, `1250`) | `employer` / `employer` | 4/4 identical (`Jane Roe`, `Acme`, `Max Mustermann`, `Acme`) | `0.00035` |

All extension decisions, extracted values/texts/character offsets, and span
lists match 100% between the exact reference and the Ascend 910B approximate
kernels.

**Consent verdict:** 0 decision flips across core and extension workloads and
100% agreement per answer type meet the `DtypePolicy` consent bar, so
unquantized BF16 `mobius` packages consent to `branch_attention`,
`centered_rmsnorm`, and `head_prep` on `npu:ascend910b` by default.

## Latency & throughput on 1× Ascend 910B2

Single-card BF16 (`max_num_batched_tokens=8192`), exact NPU reference vs
default Ascend 910B kernels (`torch-npu-fia` + `torch-npu-fused`):

### Single requests (core & extensions)

| Request | Input tokens | Exact reference | Ascend 910B default | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Golden (3q) | — | 226.1 ms | **130.4 ms** | **1.73×** |
| Short core (3–4q, 7 tasks) | 347–472 | 243.8–279.8 ms | **132.3–152.8 ms** | **1.83–1.85×** |
| Billing refund (7q incl. `set`) | 900 | 478.0 ms | **239.2 ms** | **2.00×** |
| Medium state (> 2048 window, 4q) | 2,676 | 768.8 ms | **580.0 ms** | **1.33×** |
| Long state (> 2× window, 3q) | 5,146 | 1,408.0 ms | **1,123.7 ms** | **1.25×** |
| Multi-extension (`verify`+`extract`+`relation`+`span`) | 1,785–1,996 | 899.4–1,155.5 ms | **778.2–852.1 ms** | **1.15–1.36×** |

### Many questions over one shared state (~1,800-token state)

| Questions | Input tokens | Exact reference | Ascend 910B default | Speedup | Peak HBM |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 3,687 | 1,124.5 ms (14.2 q/s) | **804.1 ms (19.9 q/s)** | **1.40×** | 53.00 GiB |
| 64 | 6,445 | 2,498.8 ms (25.6 q/s) | **1,433.3 ms (44.7 q/s)** | **1.74×** | 53.67 GiB |
| 128 | 10,117 | 3,999.0 ms (32.0 q/s) | **1,369.4 ms (93.5 q/s)** | **2.92×** | 54.28 GiB |
| 256 | 14,078 | 7,488.0 ms (34.2 q/s) | **2,582.4 ms (99.1 q/s)** | **2.90×** | 54.41 GiB |
| 512 | 25,395 | 13,907.0 ms (36.8 q/s) | **5,162.1 ms (99.2 q/s)** | **2.69×** | 54.11 GiB |
| 1,024 | 48,050 | 26,343.4 ms (38.9 q/s) | **10,244.5 ms (100.0 q/s)** | **2.57×** | 54.11 GiB |

Note: at `N=128`, although `128 <= LISTED_QUESTIONS`, prepending the 128-item
question list exceeds the single-request token limit (`_fits(whole)` is
`False` in `families/mobius/family.py`), so the family omits the question list
and keeps the ~1,800-token state within the 2,048-token sliding window. At
`N=64`, the listed request still fits and pushes the state past 2,048 tokens,
so `N=128` (`context_split`) runs faster than `N=64`.

## Ascend 950DT compatibility

Verified compatibility of the same branch on a single Ascend 950DT card
(`soc_version`: `ascend950dt`, 80.25 GiB HBM, CANN 9.2.1, PyTorch 2.13.0,
`torch_npu` 2.13.0.post1):

- **`torch.accelerator` runtime helpers:** `contexts.byte_limit`,
  `calibration.gpu_memory`, `engine._empty_cache`, and
  `runtime.release_device_cache` execute natively through `torch.accelerator`
  (`byte_limit = 8.00 GiB`, `avail = 79.51 GiB`, exact `256.0 MiB` peak delta
  on a 256 MiB BF16 allocation).
- **Conservative SoC gating:** `NPUAccelerator.kernels()` resolves
  `kernel_target = "ascend950dt"`, registers only exact `rotary_half`
  (`torch-npu-fused`), and leaves `branch_attention`, `centered_rmsnorm`, and
  `head_prep` unregistered; `MobiusFamily` sets
  `consents_on("npu", False, "ascend950dt") = False` until real-weight parity
  is recorded on 950DT. Because PyTorch 2.13 ships Lanczos resize
  (`images.lanczos_available() = True`), `MobiusFamily.describe()` keeps the
  vision tower loaded (`unloaded_parameters = 0`).
- **End-to-end & op checks:** synthetic `Runtime` HTTP requests succeeded for
  both Muse Glimmer MOBIUS (all 4 core question types, all 4 text extensions
  including forked `span`, vision, and `context_split` with `0.000000` max
  diff) and Qwen3.5 MOBIUS; direct op probes confirmed
  `npu_fused_infer_attention_score` (12-case FIA vs `SegmentAttention` max diff
  `0.015625`), `npu_gemma_rms_norm` (`0.031250`), and
  `npu_rms_norm + npu_rotary_mul` (`0.031250`) run cleanly on 950DT silicon;
  the NPU, kept-context, and calibration pytest suite passed on-device
  (`70 passed, 2 skipped`).

## Limitations & environment notes

- **Text-only on PyTorch < 2.12:** `images.lanczos_available()` requires
  PyTorch >= 2.12 (`torch.nn.functional.interpolate(..., mode="lanczos")`), so
  images, PDF pages, videos, `box`, and `track` stay disabled on PyTorch 2.10
  and return the documented unsupported reasons.
- **Vision-enabled and FP8 / INT4 quantized MOBIUS packages** remain unmeasured
  on Ascend 910B2 and keep `npu:ascend910b` approximate kernels off unless
  opted in with `NPU_MOBIUS_APPROXIMATE=1`.
- **FRACTAL_NZ (`allow_internal_format=True`)** was benchmarked on 52-layer
  26.5B shapes and rejected: casting all 416 linears reserved +2.2 GiB HBM
  (`52.15 -> 54.35 GiB`) with no throughput gain (`465.7 -> 476.0 ms` at
  `S=2048, N=1`).
