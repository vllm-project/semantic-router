# d3-nano image questions with llama.cpp

Use Q8_0 and `mmproj-d3-nano-F16.gguf` from revision
`56a4b83f62b792430b36cfb3a02d47fe328068de` with the source FP32 readout.
These runs used llama-cpp-python 0.3.38 on an M1 Max with four threads.
The native CPU comparison used d3-nano at `3aeb1c22` and PyTorch 2.16.0.

| Input | Native CPU | Q8_0 CPU | Q8_0 Metal |
| --- | --- | --- | --- |
| Golden colour / photo probability | other / 0.00208 | other / 0.00193 | other / 0.00206 |
| Green colour / photo probability | green / 0.00599 | green / 0.00617 | green / 0.00608 |
| Receipt route / payment | returns / card | returns / card | returns / card |
| Blender on receipt probability | 0.99879 | 0.99879 | 0.99876 |

Run the Decision 3 image golden request, then replace only the PNG with a
solid green 64 by 48 image (RGB 0, 128, 0). Use the second request in the
[validation cases](https://huggingface.co/vllm-sr/d3-nano-GGUF/blob/56a4b83f62b792430b36cfb3a02d47fe328068de/validation-cases.json)
with the source receipt PNG. The longest receipt prompt uses 992 tokens.
