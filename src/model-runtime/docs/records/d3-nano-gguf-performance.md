# d3-nano text serving on an Apple M1 Max

Q8_0 reduced process RSS on CPU and Metal. Native CPU served these
short questions faster than Q8_0 CPU. Metal gave the lowest median latency.

## Cold start and forwards

| Engine | Start (s) | Loaded / peak RSS (MiB) | One row (ms) | Three rows (ms) |
| --- | ---: | ---: | ---: | ---: |
| Native CPU | 10.66 | 9063 / 11093 | 470 | 956 |
| Q8_0 CPU | 9.82 | 4572 / 4827 | 615 | 2087 |
| Q8_0 Metal | 4.43 | 3077 / 3081 | 180 | 572 |

Start measures a fresh runtime through readiness with files cached locally.
Loaded RSS comes from ps after readiness. Peak RSS includes loading.
Apple Silicon uses unified memory. Process RSS does not account for all
Metal allocations and must not be added to GPU allocation counters.

For forward time, take the median of three calls to `Decision3Model.run`
after one warm-up using the golden domain question on `hi` (100 tokens)
or the complete golden text request (114, 108 and 106 tokens).

## Warm requests

| Engine | Concurrency | p50 (ms) | p95 (ms) | Requests/s |
| --- | ---: | ---: | ---: | ---: |
| Native CPU | 1 | 478 | 486 | 2.09 |
| Q8_0 CPU | 1 | 719 | 1020 | 1.30 |
| Q8_0 Metal | 1 | 224 | 259 | 4.57 |
| Native CPU | 2 | 749 | 753 | 2.67 |
| Q8_0 CPU | 2 | 1430 | 1454 | 1.40 |
| Q8_0 Metal | 2 | 422 | 451 | 4.73 |

Run each command separately on macOS from the runtime directory with
the [pinned packages and builds](https://github.com/vllm-project/semantic-router/pull/9333)
cached. These measurements use the original one-row engine (#9329) and
the FP32 answer head, before LAST pooling and multi-sequence decoding.

```sh
python -m tools.decision3_gguf_bench native cpu
python -m tools.decision3_gguf_bench llamacpp cpu
python -m tools.decision3_gguf_bench llamacpp mps
```

Each process uses four threads, a four-row and 1,024-token scheduler
budget and no result cache. After one warm-up, the tool times 12 single
domain questions per concurrency through the runtime scheduler, excluding
HTTP. With 12 samples nearest-rank p95 is the maximum. These short runs
are sensitive to background load.
