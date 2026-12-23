# Record: the branched convolution without a whole-tensor gather

Status: **measured on Ascend 910_9362 (199), CANN 9.1.0, torch_npu 2.10.0.post4** —
`d3-mini` base, causal state-once layout, kernels the family consents to.

## What changed

`engines/native/models/branch.py` gains `Branches.convolved`: a gated-delta layer's
convolution runs once over each state's own contiguous run (its history starts at zero,
which the convolution's left padding already provides) and once over the blocks, whose
lead rows are gathered from their states' last `window - 1` rows (`_block_gaps`). Before,
`Branches.gapped` built the whole layout by copying the activation (a zero row plus a
gather over every row) and `Branches.ungapped` copied every row back. `StaticBranches`
(captured graphs) keeps `gapped/ungapped`: a graph reads the rows its capture fixed.

The values are the same rows through the same kernel: a state's first row sees zeros
either way, a block's first row sees its state's last rows either way.

## Measurements

`d3-mini-causal`, one question, serial, HTTP P50 (`run_sr.sh`), same card, runtime except
`branch.py`, 20 reps (10 above 16k):

| tokens | before | after | vLLM-Ascend | before ratio | after ratio |
|---:|---:|---:|---:|---:|---:|
| 1,023 | 0.0946 s | 0.0932 s | 0.0785 s | 1.21× | 1.19× |
| 2,047 | 0.1619 s | 0.1602 s | 0.1318 s | 1.23× | 1.22× |
| 4,095 | 0.3130 s | 0.3123 s | 0.2398 s | 1.31× | 1.30× |
| 8,177 | 0.7028 s | 0.7029 s | 0.4881 s | 1.44× | 1.44× |
| 16,367 | 1.8477 s | 1.4073 s | 1.0048 s | 1.84× | 1.40× |
| 32,751 | 4.0915 s | 3.3246 s | 2.2367 s | 1.83× | 1.49× |
| 65,522 | 9.9239 s | 8.0798 s | 5.4992 s | 1.80× | 1.47× |

Only requests above `state_once.ROWS_MASK_ELEMENTS` (8,192 tokens) take the branched
forward; below it the dense single row is unchanged (≤0.1%).

Device profile (`torch_npu.profiler` Level 1, one forward, `op_statistic.csv`):

| | 16,367 branch before | after | 32,751 before | after |
|---|---:|---:|---:|---:|
| `aclnnIndex` (vector core) | 0.446 s (65×) | gone | 0.897 s (65×) | gone |
| `aclnnConvolution` `Conv2D` | ~0.05 s | 0.08 s | ~0.09 s | 0.153 s |
| forward | 1.855 s | 1.429 s | 4.097 s | 3.335 s |
| peak HBM | 11.60 GiB | 11.35 GiB | 14.57 GiB | 14.07 GiB |

The gathers were pure copies of the 8192-wide projection per layer (24 linear layers,
twice each): 27.2 ms per 1k tokens at 16k, 27.4 at 32k. Splitting the convolution adds one
call over the block rows, which costs far less than the copies it removes.

## Tests

`tests/test_state_once.py` 83 passed (CPU, `vllm-ascend:v0.32.0rc1-a3` image), including two
new cases: `convolved` equals `ungapped(conv(gapped(...)))` per value across every layout,
and a state shorter than the window falls back to the zero leads.
