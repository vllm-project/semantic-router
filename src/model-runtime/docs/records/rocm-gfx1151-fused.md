# Fused kernels on RDNA3.5 (gfx1151): Linux ROCm

Issue [#10849](https://github.com/vllm-project/semantic-router/issues/10849):
bit-exactness of the fused element-wise kernels of `triton_gfx942` on a Radeon
8060S before gfx1151 joins `rocm.FUSED_ARCHS`. `exact=True` means bit for bit
equal to the eager ops of the PyTorch build in use, so the checks ran with the
build of the released ROCm image. Machine readable summary:
[`rocm-gfx1151-fused.json`](rocm-gfx1151-fused.json).

- **Date:** 2026-12-31.
- **Device:** one AMD Radeon 8060S (gfx1151, wave32), the integrated GPU of a
  Ryzen AI Max+ 395.
- **Linux:** Ubuntu 26.04.1 LTS, kernel 7.0.0-48-generic, and the image
  `ghcr.io/vllm-project/semantic-router/vllm-sr-rocm@sha256:feb1e4ecbf82d8aed8a4af78d5f97908dc6e88445d2862aa9ac0cadc8d3ce169`:
  Python 3.12.16, PyTorch `2.12.0+git6bbd260`, HIP 7.2.53211, Triton 3.7.0,
  fla-core 0.5.2, causal-conv1d 1.7.0.
- **Model:** `vllm-sr/d3-edge` at revision
  `18d61df78684675463af9ae732872478845c5a79`; other packages below.
- **Code:** main as of `ef83993fe` with the change of #10849. The comparisons
  on a gfx1201 under Known limits ran on the same commit unchanged.

## Results

| Check | Linux |
| --- | --- |
| `add_rmsnorm` vs the eager Qwen3.5 norm, 200 random inputs per row count, H 1024 and 2560, up to 128 rows | equal at 8 rows and at every count tried from 16 up; fewer rows: see Known limits |
| the same with the gfx942 (wave64) reduction order (control) | differs at every count |
| Qwen3 and Qwen3.5 norms, with and without the residual add, 3 inputs per row count, up to 512 rows | equal at 8 rows and at every count tried from 16 up; fewer rows: see Known limits |
| `-m gpu tests` | 120 passed, 138 skipped, 1 failed |
| `tests/test_rocm_kernels.py` (needs no GPU) | 12 passed (8 on main) |
| d3-edge golden answers | 5/5 matched (`rocm`) in each run and at every server start |
| d3-edge answers, fused kernels on vs off, golden and three more requests, one autotune cache | equal bit for bit |
| the same three requests through `vllm-srun serve`, one token limit | equal bit for bit |

The failure is `test_a_full_graph_cache_admits_only_its_captured_shapes` in
`tests/test_gpu_fast_path.py`. It needs the default convolution's prep, which
is registered only on gfx942, and lacks the skip; #10473 adds it.

The skips are the gated-delta prep with the default convolution (15, gfx942
only, see below), other tests that run on gfx942 only (35), FP8 matrix units
(12), NVFP4 (30), CUDA only (35), two GPUs (1) and packages the image does not
have (10). One of the gfx942-only tests checks kernels that gfx1151 now runs:
MOBIUS-1's `test_fused_layers_compute_the_eager_bits`. With its gate opened for
one run and the kernels the ROCm accelerator registers, it passes on this GPU.

## The answers move with the convolution, not with the fused kernels

Listing gfx1151 moves d3-edge's answers there by up to 0.007 on the golden
check's path and by up to 0.012 through `vllm-srun serve`. That comes from the
convolution and not from the fused kernels. Decision 3.0 selects `fp64_naive`,
the convolution the released runtime ran, and the ROCm accelerator registers it
only on `FUSED_ARCHS`; main therefore runs the default convolution on gfx1151.
Largest difference of any number in the answers, all runs on one autotune
cache:

| Comparison | What differs | Golden requests | Three more requests | The same three through `serve` |
| --- | --- | ---: | ---: | ---: |
| gfx1151 listed vs main | convolution and fused kernels | 0.0069 | 0.0060 | 0.0122 |
| gfx1151 listed, fused kernels off vs main | convolution | 0.0069 | 0.0060 | 0.0122 |
| gfx1151 listed, fused kernels on vs off | fused kernels | 0 | 0 | 0 |
| gfx1151 listed, fused kernels off, default convolution vs main | neither | 0 | 0 | not run |

The largest differences are all in a `confidence`. The golden check compares
the probabilities and `noul` values with the recorded `rocm` reference,
tolerance 0.02. Its largest distance is 0.0136 on main and 0.0075 with gfx1151
listed, and the golden answers match in every arm. A second set of runs, with
its own autotune cache, gives 0.0091 and 0.0047; there the answers move by up
to 0.0065 on the golden requests and 0.0055 on the three others. The same arm
differs between the two sets by up to 0.0093 on main and 0.0083 with gfx1151
listed.

The golden check runs each request alone in the released forwards; `serve` puts
the rows of a request into one forward (`approximate` numerics). Between these
two paths the three requests' answers differ by up to 0.0080 on main and by up
to 0.0123 with gfx1151 listed.

## Other packages that change on gfx1151

`FUSED_ARCHS` applies to every package. Read from the code and the kernel
table, these also change on gfx1151:

- Decision 3.0 and 3.1, MOBIUS-1 Flash, and Vela 3 on Decision 3.0: the FP64
  convolution `fp64_naive` and the fused layers.
- Decision 1.0 Eos: its FP64 convolution `fp64_accumulate`, for forwards of
  2,048 padded tokens and more; its layers stay eager. Below, only the longest
  request gets there, and only its answers move.
- Decision 2.0 Kai (Qwen3): the fused layers.
- The Vela 1.0 encoders, Vela 2.0 0.3B, and Decision 1.0 Kai, Lex and Route
  (ModernBERT): the fused rotary.
- MOBIUS-1: the fused norms, SiLU product and output gate. The package was not
  run; its test is above.

Eight packages ran on main and with gfx1151 listed, each on one autotune cache:
the golden answers and, for the five packages named d3 or Decision, the three
requests above. The rest of the packages in this list were not run. The golden
answers match on both. The first two columns are the largest distance of a
golden answer from the recorded `rocm` reference, the last two the largest
difference between the two runs, in the numbers that the golden check compares
and in any number:

| Package | From the reference, main | From the reference, listed | Listed vs main, compared numbers | Listed vs main, any number |
| --- | ---: | ---: | ---: | ---: |
| `d3-lite` | 0.0075 | 0.0106 | 0.0100 | 0.0196 |
| `d3-nano` | 0.0047 | 0.0058 | 0.0057 | 0.0089 |
| `vela3-lite` | 0.0191 | 0.0159 | 0.0031 | 0.0063 |
| `Decision-1.0-Eos-0.8B` | 0.0036 | 0.0036 | 0.0063 | 0.0094 |
| `Decision-2.0-Kai-0.6B` | 0.0093 | 0.0093 | 0 | 0 |
| `Decision-1.0-Kai-0.6B` | <0.0001 | <0.0001 | 0 | 0 |
| `Vela-1.0-Encoder-307M-Domain` | <0.0001 | <0.0001 | 0 | 0 |
| `Qwen3-Embedding-0.6B` | <0.0001 | <0.0001 | 0 | 0 |

Another convolution does not bring every package closer to the reference: in
these runs the largest distance shrinks for vela3-lite and grows for d3-lite
and d3-nano. All stay within the tolerance of 0.02. Shifts this small do not
show a direction: d3-edge's distances differ by up to 0.0045 between its two
sets of runs. Decision-1.0-Eos-0.8B's golden requests are too short for its
FP64 convolution, so its 0.0036 does not test it.

The other packages do not change. The remaining Qwen3.5 packages of Decision
1.0, Decision 2.0 and Vela 2.0 keep the default convolution and their eager
layers; Qwen3-Embedding is in the table as a package without a change (an FP32
encoder, which takes no fused layers). FP8 and NVFP4 packages do not load on
this GPU, before or after this change.

## d3-edge serve

`vllm-srun serve vllm-sr/d3-edge --device rocm:0`. main is FLA with the default
convolution and no fused kernels, as main's ROCm accelerator registers neither
them nor `fp64_naive` on gfx1151; FLA lists gfx1151 and turns the fused kernels
off (`EngineOptions.fused_kernels`). Every number is the mean of two servers.
Single requests are medians of 30, one at a time; their state texts have 82,
906 and 4,530 characters, which with the three questions is 328, 841 and 3,073
input tokens. Throughput is from 16 clients, with each request's number in
front of its text: 96 of the longest request, and 48 to 640 requests for each
length in the tables by length.

Other processes used less than one CPU thread during each measurement; one with
more was made again.

### Each server chooses its token limit (the default)

A server times forwards at start-up and chooses `max_num_batched_tokens`. In
these starts main chose 2,048 and FLA + fused 1,024. Arms in the order main,
fused, fused, main:

| Arm | Limit | Short request | ~200 tokens | ~1k tokens | ~1k tokens, 16 clients |
| --- | ---: | ---: | ---: | ---: | ---: |
| main | 2,048 | 23.6 ms | 39.4 ms | 160.2 ms | 7.1 requests/s |
| FLA + fused | 1,024 | 21.1 ms | 35.9 ms | 135.8 ms | 7.5 requests/s |
| Change | | −11% | −9% | −15% | +5% |

Requests per second from 16 clients for more lengths, with new servers in the
same order. The mix has equal parts of the first five lengths:

| Tokens per request | main | FLA + fused | Change |
| ---: | ---: | ---: | ---: |
| 352 | 56.2 | 64.7 | +15% |
| 865 | 22.4 | 27.1 | +21% |
| 1,825 | 10.8 | 12.8 | +19% |
| 2,869 | 6.9 | 8.4 | +21% |
| 3,097 | 7.0 | 7.4 | +7% |
| 6,028 | 2.8 | 3.1 | +9% |
| mix, 1,802 on average | 11.0 | 12.9 | +17% |

Between these two defaults the answers to the three requests of the first table
differ by up to 0.0122.

### Why the calibration starts at 1,024 tokens on this GPU

A server takes the largest limit whose cost per token is within 2% of the
cheapest, measured on rows of 256 tokens. Before this change it timed from an
eighth of its memory class's limit on. This GPU shares the 128 GB of its host
and falls into the class of 64 to 160 GB, so the smallest limit timed was 2,048.
In ten starts each, main chose 2,048 every time and FLA + fused chose 2,048
twice, 4,096 seven times and 6,912 once. Requests per second from 16 clients
with set limits, two servers per column:

| Tokens per request | main, 1,024 | main, 2,048 | FLA + fused, 1,024 | FLA + fused, 2,048 | FLA + fused, 4,096 | FLA + fused, 6,912 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 352 | 58.5 | 54.0 | 66.7 | 62.1 | 49.3 | 50.7 |
| 865 | 25.3 | 22.5 | 27.7 | 23.9 | 25.4 | 25.3 |
| 1,825 | 11.2 | 11.0 | 12.6 | 12.3 | 11.4 | 11.7 |
| 2,869 | 7.9 | 7.1 | 8.4 | 7.7 | 7.1 | 6.8 |
| 3,097 | 7.2 | 7.0 | 7.6 | 7.5 | 6.7 | 6.5 |
| 6,028 | 2.8 | 2.8 | 3.1 | 3.1 | 3.0 | 3.0 |
| mix, 1,802 on average | 12.0 | 11.1 | 13.0 | 12.2 | 10.6 | 10.1 |

The two servers of a column differ by up to 11%. The shortest requests at 4,096
(36.2 and 62.4) and at 6,912 (55.4 and 46.1) differ more: batch shapes that a
server had not run before came up during the measurement.

At 1,024 and at 2,048 FLA + fused serves more than main at every length. At
4,096 and 6,912 it serves less than main at 2,048 for the mix. The smallest
forwards timed cost the least per token: in 8 starts with FLA + fused, 2,048
tokens cost 8 to 14% more per token than 1,024, and 4,096 cost 12 to 18% more.

The calibration of a GPU that shares the host's memory (`DeviceInfo.integrated`)
therefore starts at 1,024 tokens. The 2% rule is the same, and other GPUs keep
their range. FLA + fused then chose 1,024 in each of 12 starts, the four of the
tables above included. No other integrated GPU was measured.

### One token limit for all arms

With a set limit the arms differ only in their kernels. Arms in the order main,
FLA, fused, fused, FLA, main. At 4,096 each request fits in one forward. At
2,048 the longest runs in two, and each request of the 16 clients in three, one
per row:

| Limit | Arm | Short request | ~200 tokens | ~1k tokens | ~1k tokens, 16 clients |
| --- | --- | ---: | ---: | ---: | ---: |
| 2,048 | main | 23.6 ms | 40.4 ms | 161.7 ms | 6.8 requests/s |
| 2,048 | FLA | 24.3 ms | 42.3 ms | 164.2 ms | 6.7 requests/s |
| 2,048 | FLA + fused | 23.5 ms | 36.6 ms | 147.0 ms | 7.4 requests/s |
| 4,096 | main | 23.6 ms | 39.9 ms | 177.4 ms | 5.8 requests/s |
| 4,096 | FLA | 24.0 ms | 41.0 ms | 173.7 ms | 5.9 requests/s |
| 4,096 | FLA + fused | 22.2 ms | 35.1 ms | 154.5 ms | 6.7 requests/s |

| Limit | Change | Short request | ~200 tokens | ~1k tokens | ~1k tokens, 16 clients |
| --- | --- | ---: | ---: | ---: | ---: |
| 2,048 | main to FLA + fused | −1% | −9% | −9% | +8% |
| 2,048 | FLA to FLA + fused | −3% | −14% | −10% | +10% |
| 4,096 | main to FLA + fused | −6% | −12% | −13% | +15% |
| 4,096 | FLA to FLA + fused | −7% | −14% | −11% | +12% |

Each arm serves the longest request faster at 2,048 than at 4,096; FLA + fused
takes 147.0 instead of 154.5 ms and serves 7.4 instead of 6.7 requests/s. The
two medians of an arm differ by up to 1.7 ms on the short request, about as much
as the arms do.

The limit also moves the longest request's answers: between 2,048 and 4,096 by
up to 0.0062 on main and 0.0027 with gfx1151 listed.

## Known limits

Two cases are not always bit-equal to the eager ops. Both also occur on gfx1201
(RX 9070, the same PyTorch build, `ef83993fe` unchanged), and this change
leaves them as they are.

**`add_rmsnorm` with 1 to 7 or 9 to 15 rows.** How many of 200 random inputs
differ from the eager norm; gfx1201 gives the same counts:

| Rows | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H 1024 | 1 | 3 | 0 | 4 | 1 | 7 | 1 | 0 | 7 | 0 | 3 | 5 | 7 | 4 | 4 |
| H 2560 | 0 | 1 | 3 | 7 | 3 | 6 | 4 | 0 | 5 | 8 | 10 | 5 | 15 | 16 | 13 |

ATen gives a row more threads at these counts than `row_threads` does. The
calls recorded in the packages above had 160 rows or more, a request whose
state is one word included. [`rocm-gfx1201-fused.md`](rocm-gfx1201-fused.md)
reports no difference at these counts. With 200 inputs per count they also
appear on gfx1201 with the PyTorch build of that record. They are rare, so a
check with few inputs can miss them.

**The static state-once layouts.** The last layer computes only the rows that
are read, padded to a fixed count. In how many of 400 requests the fused and
the eager forward differ, on the random backbone of
`tests/test_gpu_state_once.py`:

| Questions | Rows computed | gfx1151 | gfx1201 | The eager projection alone, gfx1151 | gfx1201 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 8 | 4 | 192 | 101 |
| 2 | 4 | 17 | 4 | 272 | 165 |
| 3 | 8 | 43 | 6 | 351 | 226 |
| 6 | 8 | 74 | 23 | 400 | 328 |
| 7 | 16 | 92 | 32 | 399 | 351 |

An earlier run at `7012e242f`, in #10849, gave the same range on gfx1151, 8 to
92, and 2 to 28 on gfx1201. The largest difference in the hidden state is
0.03125. If the last layer computes every row, both GPUs give 0. Most of it is
the order of two steps: the fused layer selects the rows before the output
projection, the eager layer after it, and the eager projection alone gives
other values in the two orders (last two columns, padding rows included). No
released state-once package was run.

## The default convolution's gated-delta prep stays on gfx942

`rocm.FUSED_GATED_DELTA_ARCHS` is unchanged, so Qwen3.5 packages that use the
default convolution keep their eager layers on gfx1151, as on gfx1201; see
[`rocm-gfx1201-fused.md`](rocm-gfx1201-fused.md). Whether the image's
causal-conv1d build rounds every product and sum on gfx1151 was not measured.
Decision 3.0's FP64 convolution variant has its own prep.

## Reproduce

```bash
# From the repository root. The image has no pytest: PYDEPS is a folder made with
# pip install --target "$PYDEPS" pytest anyio httpx jsonschema, on Python 3.12.
# HF is a Hugging Face cache that holds the model, OUT an empty folder.
IMAGE=ghcr.io/vllm-project/semantic-router/vllm-sr-rocm@sha256:feb1e4ecbf82d8aed8a4af78d5f97908dc6e88445d2862aa9ac0cadc8d3ce169
run() {
  docker run --rm --network "${NET:-none}" --device /dev/kfd --device /dev/dri --security-opt seccomp=unconfined \
    --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" \
    --user "$(id -u):$(id -g)" -e HOME=/out -e TRITON_CACHE_DIR=/out/triton -e PYTHONDONTWRITEBYTECODE=1 \
    -e MIOPEN_USER_DB_PATH=/out/miopen -e MIOPEN_CUSTOM_CACHE_DIR=/out/miopen \
    -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 -e PYTHONPATH=/tree/src/model-runtime:/pydeps \
    -v "$PWD:/tree:ro" -v "$PYDEPS:/pydeps:ro" -v "$HF:/hf:ro" -v "$OUT:/out" \
    -w /tree/src/model-runtime --entrypoint "$1" "$IMAGE" "${@:2}"
}
run python -m pytest -p no:cacheprovider tests/test_rocm_kernels.py
run python -m pytest -p no:cacheprovider -m gpu tests
SERVE="serve vllm-sr/d3-edge --device rocm:0 --offline --cache-dir /hf --autotune-cache /out/autotune --result-cache-entries 0"
# FLA + fused, on 127.0.0.1:8100. Add --max-num-batched-tokens 1024, 2048, 4096 or 6912 for the runs with a set limit.
NET=host run vllm-srun $SERVE
# FLA: the same with the fused kernels off, for which serve has no flag. main: the first command on the parent commit.
NET=host run python -c 'import functools, sys
from vllm_srun import cli, runtime
runtime.EngineOptions = functools.partial(runtime.EngineOptions, fused_kernels=False)
sys.exit(cli.main(sys.argv[1:]))' $SERVE
```

The short request is d3-edge's golden text request (`GOLDEN_STATE` and
`GOLDEN_QUESTIONS` in `families/decision3/family.py`); the longer ones replace
its state with a 453-character English paragraph, repeated and cut to 906,
2,465, 4,170, 4,530 and 9,290 characters. The arm with the default convolution
empties `CONV_VARIANT` in the same file.
