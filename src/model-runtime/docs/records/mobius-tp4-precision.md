# MOBIUS-1 text accuracy across NPU placements

Changing TP size can change a routing decision even when all startup
checks match. Keep the native single-device response as the reference.
The [TP2 output-channel change](mobius-ascend-tp2-projection-parity.md)
also provides the starting point for TP4. Neither the native reference
nor the absolute tolerance of 0.02 has changed.

## Ascend TP4 with complete dot products

The 4,096-token `article` probe used to change the difficulty confidence
from 0.262061 to 0.300638 on Ascend 910B2. A route with a cutoff of 0.30
would take a different branch. The current TP2 and TP4 responses both
match the single-device answer exactly on that input.

### Why the TP2 tile was insufficient

Attention output and MLP down projections now distribute **output**
channels. Each rank receives the input features, computes complete dot
products with its own weights and sends the finished BF16 outputs.
Reusing the TP2 row tile unchanged still left a 0.030395 difference
on the 4K probe. Reducing local output width from 3,328 to 1,664
changes the shape seen by the matrix multiplication kernel.

We replayed the same native activations at layers 0, 1, 3, 6, 15 and
31. With all 4,096 rows together, four output shards of the down
projection matched the native product at all six layers. Splitting the
rows in half changed 3,727 elements at layer 0 and 6,061 at layer 3.
The corresponding attention output comparisons matched. The TP4 down
projection now keeps those 4,096 rows together. At longer aligned
lengths it pipelines 4,096-row tiles. TP2 retains its 2,048-row tiles.

For irregular sizes a rank can temporarily repeat its local weight
columns to recover a wider multiplication, then keep its own output
positions. No peer weights are loaded. Each HCCL group verifies one
ordered schedule before exchanging activations. LoRA uses the original
row indices even when the base multiplication is tiled locally.

The last projection transfer completes before the next layer computes
attention. Admission charges the larger of attention workspace and the
MLP plus exchange workspace, alongside persistent allocations, common
temporaries and the reserve. Accounting for these sequential peaks
avoids rejecting a previously admitted 32K TP4 request on 910B2.
The 32K native and TP2 requests on that device returned 413. There is
no native accuracy comparison for that TP4 result.

### Release replay

These runs used the same BF16 MOBIUS-1 release, FP32 readout, PyTorch
2.10.0+cpu, torch_npu 2.10.0.post7, two CPU threads and no result cache.
Each device type had a fresh native run. On 910B2 all six startup
comparisons matched. The 950DT results use an isolated test-only placement
and physical device mapping override. Startup remained `unverified`.
There is no change to the supported devices.

The earlier TP4 layout failed 14 of 44 comparable requests on 910B2
and 12 of 45 on 950DT on the [original panel](mobius-ascend-tp2-projection-parity.md#reproduce-the-accuracy-panel).
One 910B2 extraction picked a different span. The wider replay added 22
requests covering structured inputs, many questions, nearby article and
report lengths, Chinese orders and code. It checks question order,
selections, spans, thresholds and usage exactly. Numeric differences are
absolute across the complete answer, including scores and confidence.
Replaying all 67 inputs on the earlier TP4 revision produced 18 failures
in 66 comparable requests on 910B2 and 17 in 67 on 950DT. The same 133
comparisons passed with the new layout. One 2,444-token code example
that had changed the most probable difficulty level is discussed below.

| Device | Placement | Compared | Exact replies | Over 0.02 or changed discrete fields | Largest numeric difference |
| --- | --- | ---: | ---: | ---: | ---: |
| 910B2 | TP2 | 66 | 57 | 0 | 0.0150757 |
| 910B2 | TP4 | 66 | 53 | 0 | 0.0136408 |
| 950DT (diagnostic) | TP2 | 67 | 50 | 0 | 0.0150487 |
| 950DT (diagnostic) | TP4 | 67 | 43 | 0 | 0.0199828 |

Two added requests exposed shape changes outside the original panel.
At 2,049 rows the previous TP2 layout changed a confidence by 0.033582
on 910B2. Restoring native output width for contractions below 3,072
rows removed this difference on both sizes. On an 855-token Chinese
request the first TP4 version changed the difficulty score by 0.020769.
Restoring the attention output width through 1,024 rows reduced this
to 0.005090. These are measured cutoffs for eager execution. Other
kernels, prompts and thresholds still need validation.

Wider short projections have a cost. On the same 910B2 pair with seven
timed calls per input, the 2,049-token report went from 596.8 to 676.3 ms
(+13.31%) and peak allocation went from 28.49 to 28.76 GiB per rank.
The 2,047-token report and the 3,072- and 4,096-token article medians
each changed by less than 1%. The extra width applies to contractions
from 2,049 through 3,071 rows on TP2. Shorter contractions already
preserved native width.

| Device | 4,096 tokens | Difficulty confidence | Largest difference | Median ms | Peak GiB per device |
| --- | --- | ---: | ---: | ---: | ---: |
| 910B2 | Single | 0.262061 | 0.000000 | 1,152.3 | 53.01 |
| 910B2 | TP2 | 0.262061 | 0.000000 | 1,071.5 | 28.92 |
| 910B2 | Earlier TP4 | 0.300638 | 0.038577 | 940.2 | 16.78 |
| 910B2 | TP4 | 0.262061 | 0.000000 | 812.9 | 16.99 |
| 950DT (diagnostic) | Single | 0.319187 | 0.000000 | 806.3 | 52.91 |
| 950DT (diagnostic) | TP2 | 0.304538 | 0.014649 | 601.9 | 28.82 |
| 950DT (diagnostic) | Earlier TP4 | 0.306270 | 0.012917 | 657.6 | 16.78 |
| 950DT (diagnostic) | TP4 | 0.314908 | 0.009215 | 413.2 | 17.00 |

Medians use five timed calls after two warmups, from the runtime request
through the final answers, excluding process startup and HTTP. The 4K
case ran first after the startup probe. Peaks are cumulative allocated
bytes through the request, taking the largest rank. They exclude some
driver and communication allocations. Separate process launches can
vary. A separate 910B2 check on the same four devices measured the
earlier layout followed by the new layout. The 4K median fell from
934.1 to 800.1 ms, with the peak moving from 16.78 to 16.99 GiB.
All six new-layout responses in this repeat matched the main replay
exactly. These measurements cannot guarantee identical answers or a
speedup on other inputs.

Keeping the three independent states of the long mixed request together
increases the number of rows live at once. Each state still attends to
its own material. This reduces the risk of changing projection rounding.

| Device | Earlier TP4 median ms | TP4 median ms | Earlier peak GiB | TP4 peak GiB | TP4 max difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| 910B2 | 3,539.3 | 3,372.2 | 16.86 | 18.90 | 0.000000 |
| 950DT (diagnostic) | 2,825.9 | 1,653.0 | 16.87 | 18.90 | 0.000000 |

Separating the states reduced peak allocation to 17.40 GiB on 910B2
and 17.42 GiB on 950DT. The largest difference on that request rose
to 0.010121 and 0.043746 respectively. The latter exceeds the existing
tolerance. These diagnostic runs are excluded from the tables.

## Reproduce a comparison

From `src/model-runtime` with the pinned release and four assigned Ascend
910B2 devices, capture one placement per process. Use new output filenames.

```bash
python tools/tp_parity.py capture --model "$MODEL" --device npu:0 --output single.json
python tools/tp_parity.py capture --model "$MODEL" --device npu:0,1 --output tp2.json
python tools/tp_parity.py capture --model "$MODEL" --device npu:0,1,2,3 --output tp4.json
python tools/tp_parity.py compare single.json tp2.json
python tools/tp_parity.py compare single.json tp4.json
```

Each capture includes the registry request and the same three questions
about repeated `article` and `report` inputs at 2,048, 4,095, 4,096 and
4,097 tokens. The tool checks actual usage. Pass the same `--requests`
JSON array of additional decision bodies to every capture. Keep the
resulting files private if answers contain sensitive input data.

To reproduce the two short boundary cases, use the following as the
additional requests and pass `--requests extra.json` to all three captures.

```python
import json
from pathlib import Path

from vllm_srun.families.mobius.family import GOLDEN_QUESTIONS

orders = "".join(
    f"第{i}笔订单在六月{i % 28 + 1}日发出。订购{12 + i % 6}件，实收{10 + i % 4}件。\n"
    for i in range(24)
)
states = [" report" * (2049 - 338), orders + "每笔订单还需要补发几件？请按日期整理。"]
extra = [{"state": state, "questions": GOLDEN_QUESTIONS} for state in states]
Path("extra.json").write_text(json.dumps(extra), encoding="utf-8")
```

Compare only within the same chip, model digest, precision and software
versions. The tool checks the original question order, request digest,
usage, thresholds, discrete answers and all numeric fields. It uses the
runtime's 0.02 absolute tolerance for floating-point answers. Exit 0
means all compared requests passed, 1 reports drift or invalid captures,
and 2 indicates capacity refusals without other failures. A refusal
never counts as agreement. An unverified startup remains unverified.
These synthetic inputs measure agreement, not task accuracy.

## Earlier partial-sum experiments

The remaining sections record the earlier layouts, failure analysis
and admission tests. They predate the current Ascend TP2 and TP4
channel exchange. The full-dot prototype below used a different
transfer protocol. Its latency does not describe the current runtime.

### Ascend 910B2 results

The 4,096-token `article` request uses 3,966 material positions and
three question blocks of 48, 42 and 40 positions. The difficulty readout
is at zero-based position 4,095. PyTorch 2.10.0+cpu, torch_npu
2.10.0.post7, native BF16 backbone and FP32 readout, result cache off.

| Placement | Difficulty score | Confidence | Largest field difference | Median ms | Peak GiB per device |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single | 0.491959 | 0.262061 | 0 | 1,152 | 53.53 |
| TP2 | 0.478994 | 0.281509 | 0.019448 | 1,392 | 29.17 |
| TP4 | 0.466241 | 0.300638 | 0.038577 | 905 | 17.13 |
| Experimental TP4, first cycle | 0.482157 | 0.276765 | 0.015785 | 926 | 17.22 |

Medians use ten calls after two warmups. Peak is the maximum cumulative
allocator high-water mark across ranks through that request. It excludes
some driver and communication allocations.

### Long input admission

With all 16 local query heads scheduled at once, the 16K TP2 request
was declined before inference. The dense fallback for 16,254 material
tokens accounted for 37.40 GiB of attention matrices alone. Weights,
workspace and reserve totaled at least 70.82 GiB on the output rank
with 60.96 GiB available capacity. No out-of-memory error was observed.

To reproduce, pass the same two extra bodies via `--requests` to both
captures. Use `GOLDEN_QUESTIONS` and set `state` to `" article" * (length - 338)`
for lengths 12,288 and 16,384. With the pinned tokenizer the latter
produces 16,254 material positions and 130 question positions.
Two groups of eight heads bound the matrices at 19.97 GiB.
With full-width staging, the workspace estimate drops by 17.18 GiB.
Initial device usage, live state, readout and free-memory checks still
apply. Allocator measurements alone cannot establish a safe limit.

| Tokens | Placement | Median ms | Peak allocated GiB | Peak reserved GiB | Largest field difference |
| --- | --- | ---: | ---: | ---: | ---: |
| 12,288 | Single | 3,734 | 54.94 | 59.06 | 0 |
| 12,288 | TP2 | 4,223 | 30.32 | 32.19 | 0.003741 |
| 16,384 | Single | 5,120 | 55.90 | 60.28 | 0 |
| 16,384 | TP2 | 5,681 | 31.10 | 33.41 | 0.004635 |

Six timed calls after two warmups per length, using the same software
and peak convention as above. All 27 single-device responses (24 answers
and three input validation errors) and all 23 previously successful
TP2 responses matched their respective earlier runs, including the
tiled 12K request. The new 16K response matched the
native discrete fields, usage and thresholds. The largest difference
was the difficulty score. The existing 4,095-token TP2 confidence
difference of 0.033873 was above 0.02 in this earlier run.

The 32K request at default capacity and the 16K request at 48 GiB per
device both returned 413 during PREPARE. The same workers served the
following short requests successfully.

### Where the differences grew

A one-device replay of the four shards using the measured reduction
order reproduced the original 4K answers. At each projection, comparing
the full and sharded products on the *same* activation isolates local
rounding. Comparing that full product with the native activation's full
product exposes the effect of earlier differences. The largest increases
in relative residual error were at global attention layers 27 and 31
(zero-based). At layer 31 the attention output already differed by 6.85%
from incoming changes. The extra local contribution was about 0.00002%
relative L2. Restoring full dot products in those two layers still left
a confidence difference of 0.037837.

Of 104 individual replacements on the 4K replay, only the layer 1 down
projection and the two layer 6 projections individually brought all fields
within tolerance. Full dot products in all 52 layers had previously raised
TP4 median latency from 920 to 1,621 ms. Protecting the first attention
cycle alone added eight projection collectives (104 to 112) and 3.11%
logical payload per rank, but introduced failures on other requests.

| TP4 layout | First panel, passed / 24 | Second panel, passed / 27 |
| --- | ---: | ---: |
| Earlier partial sums | 22 | 18 |
| First cycle | 22 | Not run |
| Layer 1 down only | 23 | 21 |
| Layer 6 attention output only | 24 | 19 |
| Layer 6 down only | 22 | Not run |

The first panel includes multi-step and extraction requests, long
contexts and six variations near 4K. The second includes the nine
built-in probes, twelve more lengths across the two repeated words and
six code or Chinese requests. Panels overlap. Layer 1 introduced two
new failures on the second panel and layer 6 attention output introduced
three. Neither substitution was safe to generalize.

### Why a probability-only check misses failures

One 2,444-token code request moved the difficulty probabilities from
(0.113354, 0.455925, 0.430721) to (0.107184, 0.446167, 0.446649).
All three changes are below 0.02. The mode moved from level 1 to level 2.
`families/mobius/answers.py::score_confidence` measures the expected
distance from that mode, so confidence fell from 0.183887 to 0.009197.
The offline checker includes the served score and confidence. The
regression test exercises this change of center with the native decoder.
Replaying this code request on 910B2 with the current channel exchange
restored level 1 and the native confidence of 0.183887 on both TP2
and TP4.

### Additional check on Ascend 950DT

A separate diagnostic copy targeted the actual 950DT model and used
CANN's round-trip logical-to-physical device mapping because the
available runtime returned duplicate UUIDs. This did not change the
production deployment matrix. There is no registered startup reference
for this chip. The comparison used a fresh native process on the same
host. Its 4K confidence was 0.319187. Never reuse the 910B2 recording
for this comparison.

| Input | Placement | Median ms | Peak GiB per device | Largest field difference |
| --- | --- | ---: | ---: | ---: |
| 4K | Single | 821 | 53.43 | 0 |
| 4K | TP2 | 878 | 29.10 | 0.000936 |
| 4K | TP4 | 605 | 17.13 | 0.012917 |
| 16K | Single | 3,171 | 55.80 | 0 |
| 16K | TP2 | 3,006 | 31.04 | 0.001297 |
| 16K | TP4 | 1,891 | 18.72 | 0.002769 |

The larger 80.25 GiB capacity admitted TP2 at 16K. Its actual allocation
does not establish a safe upper bound for another chip or attention
kernel. The experimental first-cycle layout worsened the 4K difference
to 0.033559 and introduced an error on a 128-question request. Even
the layer 6 attention output substitution passed only 19 of the first
24 requests here. Avoid selecting a projection solely because it fixes
a particular prompt or chip.
