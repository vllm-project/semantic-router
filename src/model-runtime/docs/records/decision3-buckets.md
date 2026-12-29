# Decision 3.0 length buckets

Decision 3.0 graphs are captured per exact padded shape, so real traffic, where
almost every prompt has its own length, keeps meeting shapes it has not
captured and runs them eagerly. A text forward that the batcher merges across
requests (the default) now pads its width up to a multiple of 32 tokens,
on the left like every d3 row, when the padded shape replays a captured graph
or the graph cache can still capture it: within the graph limit
(`MAX_GRAPH_TOKENS`, 4,096), not failed before, and with room left in the cache
(`Graphs.admits`). Prompts of nearby lengths then share one graph. Once the
cache is full, only shapes it already holds are padded, so no forward pays for
padding it cannot replay. Exact forwards, media passes and larger forwards are
unchanged.

Rows with a gated adapter (the router questions of vela3-lite, vela3-mini and
vela3-flash) have graphs of their own, so the cache is asked with the pass's
adapters.

- **Date:** 2026-10-13 (bucket size), 2026-12-17 (serving).
- **Device:** one AMD Instinct MI300X (gfx942), PyTorch 2.13.0 for ROCm,
  Triton 3.8.0, FLA 0.5.2 and causal-conv1d 1.7.0 built for gfx942.
- **Model:** `vllm-sr/d3-flash` at the built-in revision `521525ef`.
- **Code:** main as merged into this branch on 2026-12-17, and this branch.
  Both report all five golden answers matched on ROCm at start.

## Why 32 tokens

Graph replay time grows linearly with the padded length and shows no steps at
tile boundaries: one row takes 10.7 ms at 64 tokens and 27.3 ms at 544, three
rows 15.1 and 58.7 ms. Every padded token costs about as much as a real one,
so the bucket has to stay small. With every bucket already captured, 188
three-question oasst1 prompts ran at a median of 24.4 ms with 32-token
buckets, 27.7 ms with 64 and 31.5 ms with 128, against 38.4 ms for exact
shapes. Rows are not padded: rounding three rows up to four added a third of
the work.

## Throughput and latency

`vllm-srun serve` with its default batching over HTTP, 240 two-question
requests of new lengths (5 to 250 words), each concurrency after a 16-request
warm-up. The second set sends 240 other prompts of the same length
distribution to the same server. Every server was started fresh, and main ran
before and after the branch to show its run-to-run spread.

| Concurrency | Main, run 1 | Main, run 2 | Buckets |
| --- | --- | --- | --- |
| 1, first set | 21.6 rps | 21.1 rps | 36.0 rps |
| 1, second set | 25.4 rps | 24.7 rps | 37.6 rps |
| 4, first set | 43.3 rps | 45.6 rps | 50.7 rps |
| 4, second set | 51.3 rps | 49.3 rps | 52.6 rps |
| 16, first set | 62.7 rps | 63.1 rps | 62.8 rps |
| 16, second set | 65.7 rps | 63.8 rps | 63.6 rps |

One request at a time went from a median of 33 to 43 ms to 27 ms, and from a
p95 of 72 to 76 ms to 34 ms. Buckets help single requests most, because one
request's forward is small and host-bound until it replays a graph, and new
lengths keep meeting shapes not captured yet. At concurrency 4 buckets are 3
to 17% above main. At 16 they are level with main on the first set and 0.3 to
3% below it on the second.

## Answers

Against one request per forward (`--max-num-seqs 1`) on the same prompts,
buckets changed 0 to 2 of 480 decisions per run (largest probability change
0.020), the same range as main's batching (0 to 1 of 480, 0.020). In process,
on 600 oasst1 train prompts with three questions each, 32-token left padding
changed 5 of 1,800 decisions (domain 1, reasoning 2, difficulty 2; largest
probability change 0.013). Right padding was not better (4 of 1,800 at 32
tokens, 8 of 1,800 unbucketed), so rows stay left-padded as the released
runtime pads them.

## Gated rows on a full cache

Until 2026-12-29 the cache was asked without the adapters, so once it was full
no gated shape was admitted, captured or not. 288 public requests with two
router questions and one other, sent four at a time, ten passes in a new order
each, on one MI300X with `vllm-sr/vela3-mini` at `bbc0206e`
(`vllm/vllm-openai-rocm:v0.34.0`, PyTorch 2.13.0, ROCm 10.0.0, FLA 0.5.2, no
gated-delta prep kernel). The cache filled in the fourth pass, at 106
to 120 graphs and its 4 GiB. Passes 5 to 10, two runs each:

| Cache asked | Forwards replayed per pass | Requests per second |
| --- | --- | --- |
| without the adapters | 3 to 11 of about 150 | 14.8 to 15.8 |
| with them | 67 to 100 of about 135 | 16.6 to 17.3 |

At 16 concurrent both ran at about 20 requests per second.

Gated rows are therefore padded to 32 tokens on a full cache too. koladefaj
measured what that does to `vela3-mini`'s answers on 2026-12-29, on one NVIDIA
RTX PRO 6000 Blackwell (MIG 1g.24gb), PyTorch 2.14.1+cu130, Triton 3.8.0 and FLA
0.5.2: the first messages of 600 oasst1 train conversations (revision
`fdf72ae0`), each with six questions as one eager batch, padded to its longest
row and then to a multiple of 32. 3 of 3,600 decisions changed.

| Question | Decisions changed, of 600 | Largest probability change |
| --- | ---: | ---: |
| `attack` | 0 | 0.006 |
| `domain` | 2 | 0.026 |
| `factcheck` | 1 | 0.060 |
| `modality` | 0 | 0.012 |
| `p_harm` | 0 | 0.012 |
| Does this request ask for code? (no adapter) | 0 | 0.008 |

The script is in a comment on
[#10473](https://github.com/vllm-project/semantic-router/pull/10473).
