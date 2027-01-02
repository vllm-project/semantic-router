# Decision models on AMD Instinct MI350X

The 19 decision models below match their reference answers on one MI350X
(`mi350x`, gfx950) under the runtime's rule (GPU tolerance 0.02), with no
errors, NaNs, OOMs or missing answers.

- **Date:** 2026-12-27.
- **Hardware:** one AMD Instinct MI350X (gfx950, PCI ID `1002:75a0`,
  294,896 MiB, 1,000 W power cap, SPX/NPS1).
- **Driver:** amdgpu 7.1.3.31500000 on Linux 6.12.107.
- **Image:** `ghcr.io/vllm-project/semantic-router/vllm-sr-rocm`, digest
  `sha256:f828a863f1f13863a12b6a88aa2037b12758f97230ea330a3e5dcda8aa528160`.
- **Stack:** ROCm 7.2.3 (HIP 7.2.53211), Python 3.12.16, PyTorch
  2.12.0+git6bbd260, Triton 3.7.0, fla-core 0.5.2 and causal-conv1d 1.7.0.
- **Runtime:** the image's package, identical to
  `37d3b4fdb5534158d7fdba9f9f8113dd0fd839e9`. Runs with the new registry
  entries below used a checkout of that commit plus those entries.
- **Serving:** `vllm-srun serve <model> --device rocm:0` inside this image,
  because the host couldn't run Docker. mobius-1 had its recipe's flags,
  `--max-num-batched-tokens 16384 --max-num-seqs 1024`.

## Reference answers

`tools/golden_answers.py` ran twice per model, each time in a new process with
empty kernel caches, before a gfx950 reference or kernel choice existed. Both
runs had the counts below. The difference is the largest of any probability or
Noul value in either run.

| Model | Revision | Reference | Matched | Largest difference |
| --- | --- | --- | ---: | ---: |
| d3-edge | `18d61df78684675463af9ae732872478845c5a79` | `rocm` | 5/5 | 0.0026 |
| d3-lite | `a8d25a91ef75552803f7009d25b7bd435991abd9` | `rocm` | 5/5 | 0.0076 |
| d3-nano | `3aeb1c22a5632aac72353c36b3d0111c40e7dbf4` | `rocm` | 5/5 | 0.0079 |
| d3.1-nano | `2235850e24a41221d669e87578e87f845dd3388b` | `rocm:gfx942` | 5/5 | 0.0079 |
| d3-mini | `a475367de0d8133a3c1a2a0dc12303d89cfa2ab4` | `rocm` | 5/5 | 0.0060 |
| d3-flash | `521525effa79469d899a570726547dd7f00da3af` | `rocm` | 5/5 | 0.0050 |
| d3 | `cbff3a3cb0b074b6585fe9f747b9f9f5557a0e75` | `rocm` | 5/5 | 0.0012 |
| d3-turbo | `689b3af198baaf6f11110be38a9daa7188dfd8ad` | `rocm` | 5/5 | 0.0080 |
| d3-ultra | `52ba9e7a00402f9560c7fba8c039608e7ddee7fb` | `rocm` | 5/5 | 0.0006 |
| vela3-lite | `c789afd6fbeaceb3c734b95b9ca3ad9772a7f434` | `rocm` | 4/4 | 0.0056 |
| vela3-mini | `bbc0206efbbbee5d41955b429e98238b5ad32252` | `rocm` | 4/4 | 0.0008 |
| vela3-flash | `af48828de3f9769795d8fc5c42d6cc337a1816b0` | `rocm` | 4/4 | 0.0096 |
| vela3-turbo | `ce95e6d9e10def159fbdb39c95bfc4ff6a30b955` | `rocm` | 4/4 | 0.0001 |
| vela3-fast | `7cbefd4b92b57234bd0ffb9872451e81abcdac79` | `rocm:gfx942` | 8/8 | < 0.0001 |
| vela3.1-fast | `0ed6ed301fbbf0c312f11a13ad17e3a6f8887262` | `rocm:gfx942` | 8/8 | < 0.0001 |
| vela3-fast-vision | `1e13154c1c2137654c79c4a08b912f0085bf9fe8` | `rocm:gfx942` | 4/4 | < 0.0001 |
| vela3.1-pico-150m | `dad77ad7a83c884b3e608a58c13cf25beba00803` | `rocm:gfx942` | 41/41 | < 0.0001 |
| vela3.1-pico-380m | `a79cbf66ee09245ef8f40f66afa9bcbd57ccf5a5` | `rocm:gfx942` | 41/41 | < 0.0001 |
| mobius-1 | `e17c4ecd996d9f798a9ac6d5f3c2544ee79ea729` | `rocm:gfx942` | 3/3 | 0.0028 |

The Vela 3.0 models on Decision 3.0 load their pinned bases: vela3-lite
`d3-lite` at `9c10703193afc7c7d28c88201c0364bfbbf58320`, vela3-mini `d3-mini`
at `566da0ea398e27184472add700499245ed09af35`, vela3-flash `d3-flash` at
`8b35c853b90e777595ec36bacae820fe08ea077a` and vela3-turbo `d3-turbo` at
`da17b5d0c860f7e5be6e2afebe67228b4bd24d0c`. Their recipes listed no verified
AMD GPU before.

Every model was also served and answered 100 text requests without an error:
user messages from public coding sessions, each with a Choice, a Noul and, where
the model answers them, a Score question. The messages aren't included here.
vela3-fast, vela3.1-fast and the picos got them with `overflow: truncate`.

## New gfx950 references and kernel choices

**References.** Seven models had only a `rocm:gfx942` reference, which a gfx950
GPU doesn't use, so they would serve as `unverified`. Their answers are now
recorded as `rocm:gfx950`: the first run's for six of them, and d3.1-nano's
with the kernel choices below. A server that reports `matched` against them
shows that the answers repeat on this GPU; the table above shows that they agree
with the MI300X's. The other 12 models keep the `rocm` reference.

**Kernel choices.** On AMD, `registry/kernel_choices.json` pinned FLA's kernels
for gfx942 only, so on gfx950 each start with an empty cache timed them again,
and answers could move with the result: d3-turbo's two runs above differ by up
to 0.0044. The nine Decision 3.0 models now have gfx950 choices, recorded with
`tools/kernel_choices.py` after the golden requests and the 19 text, image and
video requests of `tools/decision3_parity.py`. The four Vela 3.0 models above
use their bases' choices.

With the choices, all 13 models match the table's references again. The largest
differences are the table's, except on vela3-turbo (0.0033) and d3-turbo
(0.0036). Each model was then served twice, each time in a new process with
empty caches:

- Every server reported `matched` on all its reference questions, and none
  timed a kernel.
- The 100 text requests had identical answers on both starts. So did the 19
  requests of `tools/decision3_parity.py`, on the nine Decision 3.0 models.
- Against a server without the choices, the 100 requests (300 questions) differ
  by up to 0.030 on d3-turbo, where one decision changes, 0.039 on vela3-turbo
  and 0.0023 on d3. The other ten models answer them the same.
- On d3.1-nano, the server that recorded the choices differs from the two starts
  by up to 0.0069 in a probability and 0.0113 in a confidence on the 19
  requests, with no changed decision, much as on gfx942
  ([`rocm-d3.1-nano.md`](rocm-d3.1-nano.md)).

mobius-1 uses no FLA kernel, and was started four times. The two starts that got
the 19 requests, images and videos included, answered them identically. On the
100 text requests, the four starts differ by at most 0.0059, with no changed
decision.

## Long inputs on mobius-1

mobius-1's sliding layers take another attention path once a state and its
question pass 2,048 tokens, and the reference questions are shorter. So 29
longer requests (up to 15,985 tokens in a state and one question) ran twice in
one process: with the packed flash calls that serving uses, and with each
segment's own masked attention. 85 of 87 decisions are the same. The other two
are near ties (margins up to 0.011). The largest probability difference is
0.044; the release's own engine differs by up to 0.081 between two batch
settings ([`rocm-mobius-1-parity.md`](rocm-mobius-1-parity.md)).
`tests/test_muse_glimmer_packed.py` passes on this GPU as well (6 passed, 18
skipped: they need gfx942's kernels).

## Scope

One MI350X, BF16 for the Decision 3.0, Vela 3.0 and MOBIUS models and FP32 for
the encoders. This record makes no claim about several GPUs, other images or
performance. The MI355X is gfx950 too, so it would use the new entries, but it
wasn't tested.

## Reproduce

From `src/model-runtime`:

```bash
python3 tools/golden_answers.py vllm-sr/d3-lite --device rocm:0 \
  --autotune-cache "$(mktemp -d)"
vllm-srun serve vllm-sr/d3-lite --device rocm:0 --port 8100 \
  --systemone-schema vllm-sr/4.0 --autotune-cache "$(mktemp -d)" \
  --result-cache-entries 0
```

`previous` in the first command's output counts the matches per reference. For
the second, check `data[0].golden` at `/v1/models` for `matched`, then compare
two starts with `tools/decision3_parity.py`.
