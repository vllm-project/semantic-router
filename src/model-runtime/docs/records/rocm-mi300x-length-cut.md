# Cutting padded Decision 2.0 forwards by length class (MI300X, GB10)

A merged padded forward pads every row to its longest row. `coalesced()` sorts
a round's rows longest first but used to cut a forward only at the token
budget or the row limit, so under concurrent load the short rows of a round
padded to its longest. Decision 2.0 now sets `length_cut_tokens`: once a
merged forward holds that many padded tokens, a row of a shorter power-of-two
length class starts the next forward. Below that size a split costs more than
the padding it saves, so small rounds stay whole.

- **Date:** 2026-12-14.
- **Device:** one AMD Instinct MI300X (gfx942).
- **Image:** `rocm/pytorch@sha256:099f59a3…`: PyTorch 2.14.0+rocm10.1.0,
  Triton 3.8.0.
- **Code:** main as of 286814b10 with this change.
- **Model:** Decision-2.0-Kai-0.6B (revision `cd49ea38`), BF16.
- **Prompts:** the first 512 questions of MMLU-Pro's test split (MIT,
  revision `b189ec765aa7`), each with one five-way Choice question about its
  subject (`rocm-mi300x-fused.md` builds the file). Rows are 137 to 483
  tokens, median 188.

`tools/gpu_bench.py --count 50 --throughput-count 512 --concurrency
1,4,16,32,64,128 --served-limits`, which plans the merged waves with the
limits the server resolves on this device: 32,768 tokens and 256 rows (the
"160 GB and more" class; Kai has no calibration rows). Each wave is C
concurrent requests submitted together; the next wave starts when every
request of the wave has answered. Requests per second of the timed pass, the
mean of two runs per arm (the cut-4096 arm ran once):

| Arm | C1 | C4 | C16 | C32 | C64 | C128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| no cut (`--no-length-cut`, main) | 158.0 | 428.1 | 649.9 | 697.8 | 657.2 | 761.6 |
| cut at 2,048 tokens (this change) | 158.2 | 428.5 | 697.8 | 835.3 | 961.5 | 985.4 |
| change | 0% | 0% | +7% | +20% | +46% | +29% |
| cut at every class change | 158.2 | 396.0 | 716.9 | 782.0 | 869.7 | 991.2 |
| cut at 4,096 tokens | 158.1 | 427.8 | 653.0 | 811.6 | 956.6 | 989.3 |

Without the cut, requests per second fall from C32 to C64 and recover at C128
only because the 32,768-token budget splits each 128-request wave in two. With
the cut they rise at every step, and the mean wave latency at C128 falls from
168 to 130 ms. The two runs of each arm agree within 1.4 % at every C.

Cutting at every class change also splits the 4-request waves (168 forwards a
pass instead of 128; the forwards are the timed pass's graph captures, replays
and eager forwards) and loses 7 % at C4. It is 3 % faster than the 2,048-token
cut at C16 and 6 to 10 % slower at C32 and C64. The 4,096-token cut splits
only half of the C16 waves and gains nothing there.

## Answers

`--answers` on the no-cut run and `--compare` on the cut runs compare every
prompt's answer at each C, with and without the cut:

| C | changed categories | max abs diff |
| ---: | ---: | ---: |
| 1 | 0 | 0 |
| 4 | 0 | 0 |
| 16 | 2 | 0.0108 |
| 32 | 4 | 0.0110 |
| 64 | 1 | 0.0128 |
| 128 | 0 | 0.0110 |

Out of 512 prompts.

All 512 prompts are MMLU-Pro business questions, so the expected route is
`social`. Correct answers without and with the cut (one run per arm, with
`--answers`), and the answers that changed between them:

| C | no cut | cut | correct→incorrect | incorrect→correct |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 369 | 369 | 0 | 0 |
| 4 | 368 | 368 | 0 | 0 |
| 16 | 369 | 369 | 1 | 1 |
| 32 | 369 | 371 | 1 | 3 |
| 64 | 369 | 370 | 0 | 1 |
| 128 | 370 | 370 | 0 | 0 |

### Mixed panel

A second panel takes 36 or 37 test questions from each of MMLU-Pro's 14
categories, interleaved one category at a time, so every wave mixes subjects
and lengths. The expected route follows the criteria text: math, physics,
chemistry, biology, computer science and engineering are `stem`; history,
philosophy and law are `humanities`; economics, business and psychology are
`social`; health is `health`; other is `other`. One run per arm:

| C | no cut | cut | correct→incorrect | incorrect→correct | requests/s, no cut | requests/s, cut |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 306 | 306 | 0 | 0 | 158.2 | 157.9 |
| 4 | 306 | 306 | 0 | 0 | 398.8 | 400.9 |
| 16 | 306 | 306 | 0 | 0 | 505.3 | 640.9 |
| 32 | 306 | 306 | 0 | 0 | 512.3 | 779.2 |
| 64 | 306 | 306 | 0 | 0 | 492.4 | 891.2 |
| 128 | 306 | 306 | 0 | 0 | 700.5 | 957.9 |

Per route both arms answer the same number correctly at every C: `stem`
120 of 218, `humanities` 82 of 110, `social` 67 of 110, `health` 26 of 37,
`other` 11 of 37. The one answer that changed (a math question at C16) moved
from one wrong route to another.

## GB10 (CUDA)

The same benchmark on one NVIDIA GB10 (sm_121, PyTorch 2.10.0+cu130, Triton
3.6.0) at the same code, with `--device cuda:0`. The served limits there are
16,384 tokens and 128 rows (the "64 to 160 GB" class). Requests per second,
the mean of two runs per arm on the business panel and one run per arm on the
mixed panel:

| Panel | Arm | C1 | C4 | C16 | C32 | C64 | C128 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| business | no cut | 71.8 | 82.3 | 51.9 | 44.7 | 48.4 | 55.8 |
| business | cut at 2,048 tokens | 71.6 | 82.2 | 73.3 | 64.6 | 57.7 | 61.9 |
| business | change | 0% | 0% | +41% | +45% | +19% | +11% |
| mixed | no cut | 70.5 | 69.4 | 36.3 | 32.4 | 42.4 | 53.0 |
| mixed | cut at 2,048 tokens | 69.8 | 69.5 | 67.8 | 59.4 | 57.2 | 61.1 |
| mixed | change | −1% | 0% | +87% | +83% | +35% | +15% |

The two business runs of each arm agree within 1 % at every C. On this
device requests per second peak at C4 in both arms, so the merged waves from
C16 up are slower than C4 with or without the cut. Without the cut, 25 of
the 32 C16 forwards on the business panel run eager; with it all 57 replay a
graph.

With the cut against without it, no prompt changes category at any C on
either panel, and no probability, confidence, Noul or Score value moves by
more than 2×10⁻⁷. Both arms answer 370 of 512 business questions and 306 of
512 mixed questions correctly at every C, with the same per-route counts as
the MI300X mixed run.

Not measured: other CUDA devices, open-loop arrivals, and Decision 2.0 sizes
other than Kai-0.6B. Multi-question requests that run as shared-context trees
do not go through `coalesced()`.

## Reproduce

```bash
A="--package PACKAGE_DIR --prompts mmlu_pro_prompts.jsonl --count 50 --throughput-count 512 \
  --concurrency 1,4,16,32,64,128 --served-limits"
python3 tools/gpu_bench.py $A --no-length-cut --answers main.jsonl --output main.json
python3 tools/gpu_bench.py $A --compare main.jsonl --output cut.json
```

The other thresholds set `Decision2Model.length_cut_tokens` before running
`tools/gpu_bench.py`. The mixed panel, from the same MMLU-Pro revision:

```python
import collections, json
import pyarrow.parquet as pq

t = pq.read_table("data/test-00000-of-00001.parquet", columns=["question_id", "question", "category"])
rows = zip(*(t.column(c).to_pylist() for c in ("question_id", "question", "category")))
by = collections.defaultdict(list)
for row in rows:
    by[row[2]].append(row)
cats = list(by)
picked = [by[cats[i % 14]][i // 14] for i in range(512)]
q = json.loads(open("mmlu_pro_prompts.jsonl").readline())["questions"]
with open("mixed_prompts.jsonl", "w") as f:
    for qid, text, _ in picked:
        f.write(json.dumps({"id": f"mmlu-pro-q{qid}", "state": text, "questions": q}) + "\n")
```

Accuracy compares each `--answers` row's `route` choice with the route of the
question's MMLU-Pro category above.
