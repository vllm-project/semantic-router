# MOBIUS-1 text accuracy across NPU placements

Changing TP size can change a routing decision even when all startup
checks match. Keep the native single-device response as the reference.
The measurements below predate the [Ascend TP2 output-channel
change](mobius-ascend-tp2-projection-parity.md). They document the earlier
TP2 baseline and the current TP4 layout. TP4 keeps full-width K/V with
FP32 reductions for attention output and MLP down projections.
No reference answers or tolerances changed.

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

Compare only within the same chip, model digest, precision and software
versions. The tool checks the original question order, request digest,
usage, thresholds, discrete answers and all numeric fields. It uses the
runtime's 0.02 absolute tolerance for floating-point answers. Exit 0
means all compared requests passed, 1 reports drift or invalid captures,
and 2 indicates capacity refusals without other failures. A refusal
never counts as agreement. An unverified startup remains unverified.
These synthetic inputs measure agreement, not task accuracy.

## Ascend 910B2 results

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

## Long input admission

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
difference of 0.033873 remains above 0.02.

The 32K request at default capacity and the 16K request at 48 GiB per
device both returned 413 during PREPARE. The same workers served the
following short requests successfully.

## Where the differences grew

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
| Current | 22 | 18 |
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

## Why a probability-only check misses failures

One 2,444-token code request moved the difficulty probabilities from
(0.113354, 0.455925, 0.430721) to (0.107184, 0.446167, 0.446649).
All three changes are below 0.02. The mode moved from level 1 to level 2.
`families/mobius/answers.py::score_confidence` measures the expected
distance from that mode, so confidence fell from 0.183887 to 0.009197.
The offline checker includes the served score and confidence. The
regression test exercises this change of center with the native decoder.

## Additional check on Ascend 950DT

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
