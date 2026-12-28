# Decision 3.0: merged packed rows on branch graphs

A merged Decision 3.0 pass packs its text rows when left-padding them would add
more than 10 % to its tokens ([lanes and packing](decision3-lanes-packing.md)).
That packed forward ran eager while the padded one replays a graph, so on a GPU
it paid its host time in full (the variable-length delta rule's host-side
preparation and every launch), and a batch near the threshold ran slower packed
than padded. Packed text rows now run as a static branched layout
(`NativeEngine._rows_static`: each row a `prefix_bidir` state with an empty
block, which attends to itself both ways from a zero state, as `Packed` rows do)
and replay its bucket's graph; the last layer runs on the read rows only. A batch
past the branch graphs' token limit keeps the eager packed forward, which costs
less than the static layout run eager.

- **Date:** 2026-12-28.
- **Device:** one AMD Instinct MI300X VF (gfx942), idle before the runs. PyTorch
  2.13.0+rocm10.0.0 (HIP 7.15), Triton 3.8.0, `fla-core` 0.5.2,
  `causal-conv1d` 1.7.0 and amd-aiter 0.1.28.post1, in the
  `vllm-openai-rocm:v0.34.0` image rather than the router's own. Attention of
  eager packed rows: `torch-varlen-attention`.
- **Models:** `vllm-sr/d3-mini` at `a475367d` and `vllm-sr/d3-flash` at
  `521525ef`, released layout, default engine arguments.
- **Requests:** 290 public `tasksource/tasksource-jev-typed-decisions` test
  requests (481 Choice and Noul questions), planned by the runtime.

## One forward

Each batch of rows ran through the family's left-padded pass (`_pass`) and
packed (`_readout` with `packed`), before (the engine's `_rows_branch` off:
packed rows eager, as on main) and after this change: wall time as the median of
5 calls after 2 warm-up calls. Batches: the 140 requests with two or more
questions, 20 requests of one, 40 random merges of 2 to 16 requests and 40
windows of 2 to 16 rows of similar length. Packed over padded wall time, median
per padding share:

| Padding share | Batches | d3-mini before | d3-mini after | d3-flash before | d3-flash after |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 to 2 % | 137 | 2.850 | 1.023 | 1.902 | 1.020 |
| 2 to 5 % | 33 | 1.716 | 0.986 | 1.286 | 0.985 |
| 5 to 10 % | 21 | 1.888 | 0.975 | 1.276 | 0.953 |
| 10 to 20 % | 10 | 2.050 | 0.952 | 1.571 | 0.962 |
| 20 to 50 % | 10 | 1.277 | 0.820 | 0.894 | 0.826 |
| 50 to 100 % | 9 | 0.721 | 0.673 | 0.673 | 0.647 |
| over 100 % | 20 | 0.405 | 0.389 | 0.396 | 0.387 |

The 40 random merges took 3,371 ms packed before and 3,086 ms after on d3-mini
(about 7,200 padded), and 4,984 and 4,779 ms on d3-flash (about 11,400 padded).
Without padding a packed forward still takes 2 % longer than a padded one, so the
10 % threshold stays.

Answers: packed against padded, four decisions changed on d3-mini before and
after, and four before and five after on d3-flash. The largest probability gap
is 0.026 on d3-mini and 0.033 on d3-flash, on both sides.

## Served through the scheduler

Waves of C concurrent requests through the scheduler with the default engine
arguments (2 ms window), every request planned once, two untimed passes then a
timed one; before and after alternate in one process, three times (requests per
second):

| Model | C | Before | After |
| --- | ---: | ---: | ---: |
| d3-mini | 4 | 61.3, 62.4, 63.2 | 76.1, 75.6, 75.2 |
| d3-mini | 16 | 84.7, 84.2, 85.1 | 85.7, 83.5, 86.8 |
| d3-mini | 64 | 90.2, 90.9, 89.9 | 31.3, 91.2, 91.0 |
| d3-flash | 4 | 46.8, 47.2, 47.1 | 50.2, 50.2, 50.1 |
| d3-flash | 16 | 54.8, 56.0, 56.0 | 54.3, 54.2, 56.2 |
| d3-flash | 64 | 57.1, 57.1, 56.9 | 57.1, 57.2, 57.0 |

At 4 concurrent requests merged batches are small and packed, and the graphs add
21 % on d3-mini and 7 % on d3-flash. At 16 and 64 the batches keep the device
busy longer than their launches take, and nothing moves. The one low run at 64
did not come back in a fresh process with five passes per level (85 to 91).

The graphs are captured as batches arrive. In that fresh d3-mini process the
first two passes at 4 concurrent requests, 580 requests in all, captured 49
branch graphs and served 50.3 and 57.1 requests per second, against 60.4 and
61.3 before; from the third pass on they served 76.
