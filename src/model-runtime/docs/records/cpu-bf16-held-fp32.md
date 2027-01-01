# CPU: FP32 answers from weights kept in BF16

Decision 3.0 computes in FP32 on a CPU without BF16 references of its own
([record](d3-cpu-fp32.md)), and so do the other decoders. FP32 weights take
twice the checkpoint's size: 18.2 GB for `d3-mini`, more than a 16 GB machine
has. It then swaps, or the kernel stops it (#9825).

The checkpoint stores those weights in BF16, and widening one to FP32 is
exact. So where the FP32 weights do not fit, a decoder now keeps its Linear
weights as stored and widens each into a reused buffer for its product
(`accel/widened_linear.py`). `F.linear` gets the same operands either way.

- **Date:** 2026-12-29.
- **Device:** 4 threads on cores of an Intel Xeon Platinum 8568Y+, capped to
  AVX2 (`ATEN_CPU_CAPABILITY=avx2 ONEDNN_MAX_CPU_ISA=AVX2
  MKL_ENABLE_INSTRUCTIONS=AVX2`), the class of a hosted CI runner without
  BF16.
- **Stack:** PyTorch 2.13.0 (the ROCm build, on the CPU), Python 3.12.
- **Package:** `vllm-sr/d3-mini` at `a475367d`, at `--dtype auto`.
- **Method:** one process per row, two of each in turn. Six choice questions
  per request, the median of three runs after one to warm up. The kept side was
  chosen with `--memory-budget 16`.

| Weights | Estimate | Peak resident memory | 113 tokens per row | 191 | 541 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 18.9 GiB | 20.3, 20.2 GiB | 11.3, 11.8 s | 19.6, 19.7 s | 54.4, 56.0 s |
| Kept in BF16 | 12.9 GiB | 13.6, 13.6 GiB | 12.3, 12.6 s | 20.7, 21.1 s | 57.4, 57.1 s |

The answers of both sides are equal bit for bit. Keeping the weights costs 5 to 9% on the shorter requests and 2
to 5% on the longest one, because each weight is widened once per forward,
however many tokens it reads. Loading took 90 s instead of 80.

Under a 15.6 GB memory limit without swap (`MemoryMax=15600M`), the memory of a
hosted runner, the runtime chose this by itself with 14.9 GiB available. It
peaked at 13.6 GiB and gave the same answers. Before this change the kernel
killed the process while it loaded.

## When it applies

- The estimate for FP32 is above what the host has available
  (`MemAvailable`, or what is left of the container's limit), or above
  `--memory-budget`. A host with room keeps the FP32 weights and its speed.
- The package names its parameter count. Without one there is no estimate.
- The native engine, a decoder, and no quantized weights. Encoders lay their
  weights out for oneDNN and stay as they were. zentorch's linear is not used
  beside it.

`tests/test_widened_linear.py` checks the same equality on tiny packages of
every decoder: causal, noncausal, state-once, with gated adapters, and both
MOBIUS backbones.
