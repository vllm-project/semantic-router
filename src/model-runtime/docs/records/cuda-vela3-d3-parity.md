# Vela 3.0 d3-size parity on NVIDIA H200

The `vela3_d3` family against each d3-size package's own runtime
(`modeling_vela3.py`, `Vela3MiniModel.system_one`) on one NVIDIA H200
(`sm_90`), for all four sizes, and their `cuda:sm_90` golden answers. No
Choice arg-max or Noul side changes. Every question is within the GPU bar
(max |dp| <= 0.02) but three: two on the 12-copy document and one open
label without a description on vela3-flash. Of the 26 span sets that differ, 22 are span
questions without `over` on a state of a user and a context part, where the
runtime reads the user part and the package the last part
([#6956](https://github.com/vllm-project/semantic-router/pull/6956)); asked
with `over` naming the package's part, those questions answer identically.
The CPU record is [`vela3-d3-parity.md`](vela3-d3-parity.md). Machine
readable summary: [`cuda-vela3-d3-parity.json`](cuda-vela3-d3-parity.json).

- **Date:** 2026-12-11.
- **Hardware:** NVIDIA H200 (`sm_90`, 143771 MiB), driver 580.196.11.
- **Head:** `71f256b25940b647a2044d4b9f7b74eb8134fa3f`.
- **Environment:** a venv, not the published image, at the published CUDA
  image's pins: Python 3.12.16, torch 2.10.0+cu128, Triton 3.6.0, fla-core
  0.5.2. Transformers 5.17.0 and Accelerate 1.16.0 for the packages'
  runtime.
- **Packages:** `vllm-sr/vela3-lite` `c789afd6` over `vllm-sr/d3-lite`
  `9c107031`, `vllm-sr/vela3-mini` `bbc0206e` over `vllm-sr/d3-mini`
  `566da0ea`, `vllm-sr/vela3-flash` `af48828d` over `vllm-sr/d3-flash`
  `8b35c853`, `vllm-sr/vela3-turbo` `ce95e6d9` over `vllm-sr/d3-turbo`
  `da17b5d0` (the pins in `registry/tables/vela3_d3.py`).
- **Reference:** the package's runtime over its pinned base, imported from
  the package directory by the tool only, on `cuda:0` in its own process.
- **Runtime side:** the family through the native engine at `--dtype auto`,
  each request alone (its released forwards).
- **Kernel choices:** autotuned in process; `registry/kernel_choices.json`
  has no `cuda:sm_90` choices for these packages.
- **Requests:** `tools/vela3_d3_parity.py generate --count 40 --seed 0` per
  package, the panels of the CPU record: 310 questions for vela3-lite, 290
  for each other size.

## Golden answers

`tools/golden_answers.py --device cuda:0` recorded each package's
`cuda:sm_90` answers, then a fresh load compared every recorded reference
(GPU tolerance).

| Package | `cuda:sm_90` | `cuda:sm_89` | `rocm` | `npu` |
| --- | --- | --- | --- | --- |
| vela3-lite | 4 / 4 | 4 / 4 | 4 / 4 | not recorded |
| vela3-mini | 4 / 4 | 4 / 4 | 4 / 4 | 4 / 4 |
| vela3-flash | 4 / 4 | 4 / 4 | 4 / 4 | not recorded |
| vela3-turbo | 4 / 4 | not recorded | 4 / 4 | not recorded |

## Answers

Identical values / questions, then the largest difference. vela3-mini's
opt-in questions run its opt-in adapter and count as gated; the other sizes
ship none, so theirs run every adapter off.

| Questions | vela3-lite | vela3-mini | vela3-flash | vela3-turbo |
| --- | --- | --- | --- | --- |
| Gated (router, task, hazard and opt-in adapters) | 112 / 140, 0.0054 | 98 / 122, 0.021 | 89 / 106, 0.0082 | 106 / 106, 0 |
| Adapters off | 68 / 84, 0.022 | 77 / 89, 0.0058 | 90 / 105, 0.0048 | 0 / 105, 0.0195 |
| Span, `over` named or the same default part | 78 / 79, 0 | 66 / 68, 0.012 | 67 / 68, 0.15 | 67 / 68, 0 |
| Span without `over`, user and context parts | 1 / 7 | 5 / 11 | 6 / 11 | 6 / 11 |

No Choice arg-max or Noul side differs, and every request's input tokens
agree. vela3-turbo's adapters-off rows run d3-turbo's state-once path, as in
the CPU record's GPU section; its largest difference, 0.0195, is within the
bar.

## Where the answers differ

**Default part.** A span question without `over` on a state of a user and a
context part reads the user part on the runtime, as the contract says
since #6956, and the last part, the context, on the package. That accounts
for 6, 6, 5 and 5 span sets (lite, mini, flash, turbo). The same questions asked
with `over: "context"` on both sides answer identically: 7, 11, 11 and 11
questions, every value equal.

| Package | Requests | Questions | Identical values | Changed |
| --- | --- | --- | --- | --- |
| vela3-lite | 6 | 7 | 7 | 0 |
| vela3-mini | 8 | 11 | 11 | 0 |
| vela3-flash | 8 | 11 | 11 | 0 |
| vela3-turbo | 8 | 11 | 11 | 0 |

**Span edges.** vela3-lite, an `evidence` span over the context: the package
starts it at the space before "Marie Curie" (300), the runtime at the word
(301), with the same probability, 0.322. vela3-turbo, an `others` span over
the answer at threshold 0.44: the package reads "5,000 mAh" (0.518), the
runtime "5,000 mAh battery" (0.502); its three other spans agree.

**Near the threshold.** vela3-mini, the label set `PHONE_NUMBER`, `TITLE`,
`AGE`, `ORGANIZATION` over the answer at threshold 0.48: the package reads
"X200" as `ORGANIZATION` (0.506), the runtime reads no span. Not investigated
further.

**An open label without a description.** vela3-flash, `["answer"]` over a text
state at threshold 0.39, the definition path of the CPU record. The package
writes "The answer entity type covers the text span that directly responds
to a question or prompt." and reads "Tuesday" (0.839) and "Monday" (0.596);
the runtime reads them at 0.930 and 0.743, and the word "answer" itself
(0.444). The runtime's response does not carry its definition, so which
definition it wrote is not recorded. This row is the 0.15.

**Outside the bar without a change.** vela3-lite's Score question (0.022,
adapters off) and vela3-mini's `r_harm` router question (0.021) are both on
the 12-copy document, where the CPU record's long rows also differ.

Package runtime / runtime wall time (seconds), each including its load:

| Package | Package's runtime | Runtime |
| --- | ---: | ---: |
| vela3-lite | 39 | 25 |
| vela3-mini | 69 | 32 |
| vela3-flash | 36 | 37 |
| vela3-turbo | 86 | 64 |

## Not measured

- Performance; that is [#8527](https://github.com/vllm-project/semantic-router/issues/8527).
- The runtime's written definitions on this GPU.
- `cuda:sm_90` kernel choices for these packages.

## Reproduce

With the packages and their bases on disk, Transformers 5.17.0 and
Accelerate available for the packages' runtime:

```bash
python3 tools/golden_answers.py --family vela3_d3 --device cuda:0 \
  --record vllm_srun/registry/golden_answers_vela3_d3.json
python3 tools/vela3_d3_parity.py generate --package PACKAGE --count 40 --seed 0 \
  --output REQUESTS.jsonl
python3 tools/vela3_d3_parity.py reference --package PACKAGE --base BASE \
  --requests REQUESTS.jsonl --output REFERENCE.jsonl --device cuda:0
python3 tools/vela3_d3_parity.py compare --package PACKAGE --base BASE \
  --requests REQUESTS.jsonl --reference REFERENCE.jsonl --output OUT.json \
  --device cuda:0
```
