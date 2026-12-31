# d3-nano BF16 and Q4_K_M decisions

Set `options.gguf_format` in the served model entry to `BF16`, `Q8_0` or
`Q4_K_M`. A local directory with one supported GGUF selects that file.
The Hub ID alone still selects Q8_0.

We ran the [32-question comparison](https://github.com/vllm-project/semantic-router/pull/9333)
on the same M1 Max. Only the backbone file changed. We used the source
FP32 readout, eight threads and llama-cpp-python 0.3.38. Each row compares
with the same native CPU FP32 answers. The largest absolute changes include
all options and Noul probabilities, and all numeric scores, respectively.

| File | Device | Choice flips / 12 | Noul crossings / 11 | Score top changes / 9 | Max probability change | Max score change |
| --- | --- | --- | --- | --- | --- | --- |
| BF16 | CPU | 0 | 0 | 0 | 0.000109 | 0.000109 |
| BF16 | Metal | 0 | 0 | 0 | 0.007011 | 0.002323 |
| Q4_K_M | CPU | 0 | 0 | 1 | 0.226550 | 0.319870 |
| Q4_K_M | Metal | 0 | 0 | 1 | 0.223070 | 0.232626 |

Q4_K_M changed only the golden difficulty decision. Native chose Moderate
(0.56449) over Trivial (0.42957), with score 0.57638. CPU chose Trivial
(0.59228 vs 0.40247), with score 0.41298. Metal also chose Trivial
(0.54925 vs 0.44535), with score 0.45614. The largest probability change
was the billing ticket's PII question. The largest score change was the
damaged order's urgency. Repeating the panel and reversing the order of
questions gave identical answers within each configuration.
