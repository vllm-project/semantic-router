# mobius family throughput on AMD Instinct MI300X

[`rocm-mobius-1-many-questions.md`](rocm-mobius-1-many-questions.md) continues
this record with a later build, on this mix too.

Three changes make one MOBIUS-1 worker answer a realistic System One mix 1.8
times as fast at one request in flight and 3.6 times as fast at eight (BF16;
FP8 adds about 30% more):

1. **Keep-whole batching** (`families/mobius/family.py`). The family already
   encoded each state once per forward, but the batcher planned questions as
   rows and split a request whose rows did not fit one forward, so each of
   those forwards encoded the state again. Requests now run whole, and whole
   requests share forwards.
2. **Packed attention** (`engines/native/models/muse_glimmer.py`,
   `PackedAttention`). Every state and every question block took one or more
   attention calls per layer, and a sliding-window block took PyTorch's math
   kernel under a boolean mask. Each layer now runs a few variable-length
   flash calls.
3. **Exact fused kernels** (the same file). The norms, residual adds, output
   gate and SiLU product run in the gfx942 kernels of
   `accel/triton_gfx942.py`, the eager ops' bits.

- **Date:** 2026-12-23.
- **Hardware:** one AMD Instinct MI300X (gfx942) per worker.
- **Stack:** Python 3.12.14, PyTorch 2.13.0 for ROCm (AOTriton flash
  attention), Triton 3.8.0, tokenizers 0.23.2, safetensors 0.8.0.
- **Packages:** `vllm-sr/mobius-1` at `76755262` (BF16 weights, FP32 readout);
  `vllm-sr/mobius-1-FP8` at `0f08abdc` (FP8 E4M3 projections, per-channel
  weight scales, per-row activation scales).
- **Load:** a capacity benchmark (a stdlib client on the worker's Unix
  socket) with a synthetic mix of System One requests, no user data. 73% of
  requests are about 2,400 tokens with about 5.8 questions and 27% about 1,000
  tokens with about 3; state lengths are lognormal (p50 about 1,500 tokens,
  p99 about 12,000);
  questions are Noul, Choice (3 options) and Score (4 levels). Steps of 150 s
  at a fixed number of requests in flight, the first 20 s not counted; every
  build sees the same request streams.
- **Serve settings:** one model a GPU, `max_num_seqs` 64,
  `max_num_batched_tokens` 4,096 or 16,384, everything else the defaults.

## Throughput

Requests per second at 1, 2, 4 and 8 in flight, and latency at 8 in flight.

| Build | Forward budget | Requests/s at 1 / 2 / 4 / 8 | p50 / p90 / p99 at 8 | VRAM |
| --- | --- | --- | --- | --- |
| Before (none of the three), BF16 | 4,096 | 1.91 / 1.42 / 0.92 / 1.02 | 5.6 / 18.2 / 29.9 s | 62 GB |
| Before, BF16 | 16,384 | 2.39 / 2.04 / 1.92 / 2.05 | 3.6 / 6.5 / 10.0 s | 63 GB |
| Keep-whole, BF16 | 4,096 | 2.39 / 2.12 / 1.98 / 2.12 | 3.7 / 5.9 / 9.5 s | 62 GB |
| Keep-whole, BF16 | 16,384 | 2.39 / 2.08 / 2.03 / 2.25 | 3.1 / 5.9 / 8.1 s | 62 GB |
| Keep-whole + packed attention, BF16 | 16,384 | 3.20 / 2.79 / 2.93 / 3.42 | 2.1 / 3.3 / 5.1 s | 62 GB |
| All three, BF16 | 4,096 | 3.42 / 3.09 / 3.15 / 3.54 | 2.2 / 3.5 / 4.6 s | 63 GB |
| All three, BF16 | 16,384 | 3.42 / 3.09 / 3.26 / 3.69 | 2.0 / 3.0 / 4.1 s | 62 GB |
| Keep-whole, FP8 | 16,384 | 2.90 / 2.51 / 2.50 / 2.97 | 2.5 / 4.2 / 6.3 s | 35 GB |
| Keep-whole + packed attention, FP8 | 16,384 | 4.11 / 3.97 / 4.15 / 4.70 | 1.6 / 2.5 / 3.4 s | 37 GB |
| All three, FP8 | 16,384 | 4.82 / 4.70 / 4.88 / 5.39 | 1.4 / 2.1 / 2.8 s | 37 GB |

At 16,384-token forwards the build before splits few requests (a request's
rows rarely outgrow the budget), so keep-whole gains little there; its gain
is at 4,096 and under load. In FP8 the GPU is busy 82-86% of a step against
88-93% in BF16: the host's work between forwards starts to show.

## Where a forward's time goes

One 2,589-token request (a state and five questions), BF16, keep-whole and
packed attention, eager ops, from the PyTorch profiler: 366 ms wall, 360 ms of
GPU work (the device is idle 1.6% of the forward).

| Kernels | GPU time | Share |
| --- | --- | --- |
| GEMMs (hipBLASLt), 8 a layer | 247 ms | 69% |
| Element-wise ops, reductions and casts of the FP32 norms, residual adds, gate and SiLU | about 74 ms | 20% |
| Attention (AOTriton flash, 2 calls a layer) | 39 ms | 11% |

The GEMMs run at about 500 TFLOP/s on average (the MLP's up and gate
projections at 565, the 256-wide key and value projections at 220). The
element-wise share is what the exact fused kernels remove: with all three
changes the same request takes 335 ms (GEMMs 256 ms, attention 37 ms, the
rest 42 ms), and in FP8 226 ms (FP8 GEMMs 139 ms, attention 36 ms, the
activations' per-row quantization 10 ms). The attention left is mostly the
sliding layers' block calls: a few blocks' queries against a window of keys
each fill too little of the GPU, about 0.5 ms a layer.

## Exactness

966 requests (3,134 answered questions): the 796 requests of the 42-benchmark
slice of [`rocm-mobius-1-parity.md`](rocm-mobius-1-parity.md), the Space's
extension requests (verify, extract, relation, span) and 160 requests of the
benchmark's mix with long states oversampled. Four PDF requests fail on every
build, as the benchmark's environment had no pdfium.

- **Keep-whole** changes only which rows share a forward. A request served
  alone runs the forward the golden check runs (`answer_alone`): 3,134 of 3,134
  answers are byte-identical. Against the build before it served one request
  at a time, every decision is the same; that build split 66 of the requests
  over several forwards, so 566 answers differ by rounding (largest gap 0.016).
- **Packed attention** moves rounding: a flash call picks its tiles by its
  longest segment, and the sliding-window blocks leave the math kernel. Each
  segment's output is as close to FP32 as its own call's
  (`tests/test_muse_glimmer_packed.py`). At one request per forward, 3,127 of
  3,134 decisions equal keep-whole's; the 7 others are near ties (margins
  0.0005 to 0.020), and the largest probability gap is 0.039.
- **The exact fused kernels** compute the eager ops' bits
  (`tests/test_muse_glimmer_packed.py`), so they change no answer: through
  the golden check's path, all 3,134 answers are byte-identical with and
  without them.
- **Under load** (8 requests in flight, requests merged into forwards), every
  build moves rounding with the rows beside a request: keep-whole agrees with
  its one-request answers on 3,127 of 3,134 decisions, the packed build on
  3,129, the build before on 3,131, all near ties, largest gaps 0.07 to 0.10.

Against the release's own code (`modeling_mobius.py` at `76755262`, its
`decide` one request at a time, extensions loaded), decisions that agree:

| Build | Text slice | Space requests | Bench mix | Largest gap |
| --- | --- | --- | --- | --- |
| Before, one request at a time | 2,233 / 2,237 | 20 / 20 | 876 / 877 | 0.056 |
| Keep-whole, one request per forward | 2,233 / 2,237 | 20 / 20 | 876 / 877 | 0.056 |
| Packed attention, one request per forward | 2,233 / 2,237 | 20 / 20 | 871 / 877 | 0.053 |
| Before, 8 in flight | 2,232 / 2,237 | 20 / 20 | 874 / 877 | 0.045 |
| Keep-whole, 8 in flight | 2,231 / 2,237 | 20 / 20 | 873 / 877 | 0.045 |
| Packed attention, 8 in flight | 2,235 / 2,237 | 20 / 20 | 870 / 877 | 0.054 |

Every disagreement is a near tie (margins up to 0.021). On the benchmark
slice, packed attention keeps the release's decisions as the build before
does (it trades one ANLI near tie for another); its five more on the mix are
on the mix's random-word states, whose answers are close to uniform.
