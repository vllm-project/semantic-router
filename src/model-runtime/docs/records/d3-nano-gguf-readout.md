# Reading the 255 d3-nano answer rows from GGUF

Install the runtime's `gguf` extra and set `options.gguf_readout: true` in
the model entry. The family still needs the source configuration, template
and tokenizer. It skips the separate readout file. The default stays FP32
from the source package.

For each format, run the [32 text questions](https://github.com/vllm-project/semantic-router/pull/9333)
on Metal with the same M1 Max and eight threads. Use the same hidden states
twice in `Decision3Model._probabilities`. Compare the original readout with
the answer token rows of `output.weight` dequantized to FP32 by gguf 0.19.0.

| Backbone | Output weight | Largest weight delta | Largest probability delta | Largest score delta | Decisions changed |
| --- | --- | ---: | ---: | ---: | ---: |
| BF16 | BF16 | 0.000218 | 0.002071 | 0.001683 | 0/32 |
| Q8_0 | Q8_0 | 0.000445 | 0.004970 | 0.001503 | 0/32 |
| Q4_K_M | Q6_K | 0.001508 | 0.006169 | 0.008978 | 0/32 |

The Q4_K_M difficulty change against native occurs with either readout.
