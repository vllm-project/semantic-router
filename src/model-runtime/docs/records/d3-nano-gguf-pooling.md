# Last-token pooling for d3-nano

The readout uses one 2,048-element FP32 vector. With pooling disabled,
`llama_get_embeddings_ith` selects that row after libllama has copied all
rows. With LAST pooling, the [decode path](https://github.com/ggml-org/llama.cpp/blob/f5e6915c28f10330885fcb9243a93ae98d3115ab/src/llama-context.cpp#L2430-L2463)
copies one vector per sequence. This reduces the embedding output even
though the backend still marks every token for embedding computation.

| Device | Tokens | Embedding bytes before | After | Forward before | After | Time change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 100 | 819,200 | 8,192 | 615.4 ms | 459.0 ms | -25.4% |
| CPU | 356 | 2,916,352 | 8,192 | 2480.7 ms | 1603.4 ms | -35.4% |
| Metal | 100 | 819,200 | 8,192 | 180.2 ms | 160.3 ms | -11.0% |
| Metal | 356 | 2,916,352 | 8,192 | 531.6 ms | 401.1 ms | -24.6% |

On an M1 Max, run the Q8_0 model with llama-cpp-python 0.3.38, four
threads and the source FP32 readout. Use only the golden domain question
with state `hi` or 32 repetitions of `Explain attention and compare its computational cost. `
(including the trailing space). For each case discard one warm-up, then
take the median of three calls to `Decision3Model.run`. Probabilities
were identical before and after on each device. Bytes count the embedding
payload from tensor shapes, excluding logits, internal buffers and other
traffic. These small timing samples reflect the local machine's load.
