# d3-nano Q8_0 decisions on Apple Silicon

On an M1 Max, Q8_0 preserved all 32 native text decisions on both devices.
The largest score change was 0.03805 on Metal. The panel measures agreement
with native, not accuracy against human labels.

| Q8_0 device | Choice flips / 12 | Noul crossings / 11 | Score top changes / 9 | Max probability delta | Max score delta |
| --- | --- | --- | --- | --- | --- |
| CPU | 0 | 0 | 0 | 0.02735 (math, reasoning) | 0.02418 (marker-text, difficulty) |
| Metal | 0 | 0 | 0 | 0.01836 (marker-text, difficulty level 0) | 0.03805 (marker-text, difficulty) |

## Reproduce the comparison

Use the Decision 3 family from #9331 with the engine from #9328 and #9329.
Run native on CPU in FP32 with PyTorch 2.16.0 and
`vllm-sr/d3-nano` at `3aeb1c22a5632aac72353c36b3d0111c40e7dbf4`.
For llama.cpp use `llama-cpp-python==0.3.38` on macOS arm64 with
`d3-nano-Q8_0.gguf` at `56a4b83f62b792430b36cfb3a02d47fe328068de`.
Use eight threads, the source tokenizer and the same FP32 readout in all runs.
Set GPU layers to zero on CPU and offload all 25 on Metal.

For each request, call the family's `plan`, `run` and `answer` methods.
Keep the questions together. The llama.cpp engine decodes one independent
sequence per question. Use these inputs in order.

1. The text golden request in `vllm_srun/families/decision3/family.py`.
2. Entries 0, 2, 3 and 4 (zero-based) from the pinned
   [validation cases](https://huggingface.co/vllm-sr/d3-nano-GGUF/blob/56a4b83f62b792430b36cfb3a02d47fe328068de/validation-cases.json).
3. The first six entries of `tools/decision3_parity.py`'s panel, from
   `code` through `marker-text`.

Repeat the panel, then reverse the questions inside each request and run it
again. Match by request and question key. Each backend returned identical
answers on all three passes. Compare Choice and Score by the most probable
option, and Noul by its side of 0.5. Take absolute differences over all
option and Noul probabilities and over the numeric scores separately.
