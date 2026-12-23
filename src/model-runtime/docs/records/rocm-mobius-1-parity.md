# mobius family parity on AMD Instinct MI300X

The mobius family answers `/v1/decisions` on one AMD Instinct MI300X (gfx942)
as MOBIUS-1's own engine answers on the same GPU, as closely as that engine
answers itself when it batches. On 2,237 questions from 796 requests, 2,233
decisions are the same (99.82%). The 4 that differ are near ties, and the
largest probability difference is 0.054 (median 0.0004). The engine batched,
against itself one request at a time, also agrees on 2,233 decisions, with 4
near ties of its own and a largest difference of 0.081. Machine readable
summary: [`rocm-mobius-1-parity.json`](rocm-mobius-1-parity.json).

- **Date:** 2026-12-22.
- **Hardware:** one AMD Instinct MI300X (gfx942, 196,288 MiB), ROCm 7.2
  (HIP 7.2.53211).
- **Stack:** Python 3.12.14, PyTorch 2.13.0 for ROCm 7.2, Triton 3.8.0,
  Transformers 5.17.0, tokenizers 0.23.2, safetensors 0.8.0; both sides ran in
  the same image.
- **Head:** the family's first version, which read text only. The
  [throughput record](rocm-mobius-1-throughput.md#exactness) reads the same
  slice on the later versions against the release's own code at `76755262`:
  2,233 of 2,237 decisions agree on each.
- **Package:** `vllm-sr/mobius-1` at `094243f2`, a pre-release revision
  without the release's calibrated temperatures and vision pack (it is not in
  the published history), BF16 weights and the FP32 readout.
- **Reference:** the release's own state-once engine, as its evaluation runs
  it, with the package's engine block (FP32 readout), one request per forward
  (`--token-budget 1`). For the floor, the same engine at its default batching
  (`--token-budget 32768`, 8 workers).
- **Requests:** 796 requests (2,237 Choice and Noul questions) from 42
  benchmarks of the release's evaluation suite, 20 per benchmark in a fixed
  hash order, each at most 8,192 tokens as the engine encodes it. The slice
  holds benchmark rows and is not published; the SHA-256 of its sorted run
  IDs is `90dda67212f1b02d05621969e0df6dee931758597bca32ac3ee7a1ca02748d1e`.
- **Runtime:** `Runtime.call("decisions", ...)` in process, one request at a
  time.

No request failed on either side.

## Results

A decision is a question's arg-max option (Noul: above 0.5). A question's gap
is the largest absolute difference over its options' probabilities. For the
questions whose decisions differ, the table gives the largest top-two margin
of the closer side.

| Comparison | Identical decisions | Differ (margin) | Median gap | 99th percentile | 99.9th percentile | Largest gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Runtime vs engine, one request per forward | 2,233 (99.82%) | 4 (≤ 0.011) | 0.0004 | 0.0174 | 0.0483 | 0.0536 |
| Engine batched vs one request per forward (floor) | 2,233 (99.82%) | 4 (≤ 0.0068) | 0.0004 | 0.0162 | 0.0397 | 0.0810 |
| Runtime vs engine batched | 2,231 (99.73%) | 6 (≤ 0.0089) | 0.0004 | 0.0178 | 0.0358 | 0.0456 |

At BF16, the way a forward is batched moves this model's probabilities on its
own: the engine moves one question in a thousand by more than 0.04 between its
two settings, and one by 0.081. No implementation, the engine included, can
meet the 0.02 bar of the runtime's other GPU records against it.

**The bar for this family is the engine's own self-consistency**, as in
[the state-once record](state-once.md): decisions agree at least as often as
the engine agrees with itself across its batch settings (99.82% on this
slice), the largest gap is within the engine's own (0.081), and every
decision that differs is a near tie. The runtime meets it: 99.82% identical
decisions, a largest gap of 0.054, and median and 99th percentile gaps within
0.002 of the floor's. The same bar applies to images and the extensions.

For scale (not this record's subject): the runtime loaded in 33.5 s and
answered one request at a time in 137 ms median (346 ms mean). The engine read
the slice in 177 s one request per forward and in 153 s batched.

## Images

The family reads images with the release's vision tower and image processor,
ported to the runtime (no Transformers). On 240 image questions, all 240
decisions are the same as the release's remote code gives on the same GPU, and
the largest probability difference is 0.047 (median 0.0003), within the
engine's own 0.081 above.

- **Date:** 2026-12-23, same hardware and stack.
- **Package:** `vllm-sr/mobius-1` at `ab55407e`, with its vision pack.
- **Reference:** the release's remote code (`model.decide`, loaded with
  `extensions=False`), one request at a time.
- **Requests:** 240 Choice questions, 40 from each of six public vision sets
  (CV-Bench, BLINK, RealWorldQA, InfographicVQA, CORD, FUNSD) in a fixed hash
  order of their IDs, as the evaluation kit asks them: the images as assets and
  a state of their placeholders only, which both sides read as `{}` with the
  images in front. The SHA-256 of the sorted IDs is
  `fb96e807c571d2ada5cc2a16f9073a66fedea4642dd9843378aac7749db3ff3b`.

| Comparison | Identical decisions | Differ | Median gap | 99th percentile | Largest gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Runtime vs remote code, one request at a time | 240 (100%) | 0 | 0.0003 | 0.0195 | 0.0466 |

Both sides answer each set's gold label equally often (CV-Bench 35, BLINK 30,
RealWorldQA 33, InfographicVQA 39, CORD 39, FUNSD 37 of 40). The runtime
answered in 340 ms median, the remote code in 389 ms.

**PDFs and videos.** The release's Space sends nine requests with images, PDFs
and MP4s. With their core questions, and ten variants, they make 19 requests and
35 questions:

- the variants: a PDF's text only, its pages as images only, and selected pages;
  an image as WebP and with no format; a video with no format;
- every decision is the same;
- both sides read the same number of input tokens in every request (pages,
  frames and the video's line included);
- the largest probability difference is 0.0075.

A 14-second video read in 2.3 s on the runtime and 3.1 s on the remote code.

## Text extensions

The family answers verify, extract, relation and span questions with the
release's extension packages: branch-only adapters at their questions' rows
(span's, and extract's since its second version, also at their forked states'
rows from layer 52 up), and the packages'
pointer heads over the state's rows. The release reads each type in its own
pass of up to 16 questions, under the kernels its packages were measured with.
The runtime reads every type and the core in one forward, so the two cannot be
bit-identical. They agree as closely as the release agrees with itself under
its serving kernels (the floor), and relation agrees on 99.66% of decisions
with near ties only.

- **Date:** 2026-12-23, same hardware and stack.
- **Package:** `vllm-sr/mobius-1` at `76755262` (BF16), with its verify,
  extract, relation and span packages.
- **Head:** keep-whole batching, before packed attention.
- **Reference:** the release's remote code (`model.decide`), one request at a
  time. For verify, extract and span, its answers recorded with the release's
  evaluation sets on MI325X, which equal its MI300X answers (see Box). For
  relation, read on this GPU: the sets' recorded relation answers refuse the
  `criteria` their questions carried.
- **Sets:** the release's extension evaluation sets:
  - 300 verify requests. The runtime refuses the 2 whose states pass 65,536
    positions, as the family's request limits ask; the remote code reads them.
  - 300 extract requests with 1,800 questions.
  - 1,163 span requests.
  - 128 relation requests with 6,850 pairs, in the form `mobius/1.0` takes: no
    `criteria`, and split at 128 questions (132 requests).
- **Floor:** the remote code under its serving kernels against its own
  answers, on the same rows.

| Type | Decision | Questions | Runtime agrees | Floor agrees | Largest gap (runtime / floor) |
| --- | --- | ---: | ---: | ---: | ---: |
| Verify | Noul above 0.5 | 298 | 296 (99.33%) | 298 of 300 | 0.059 / 0.058 |
| Extract | Value, text and offsets | 1,800 | 1,765 (98.06%) | 1,765 | `found` within 6e-6 on both |
| Span | The span list | 1,163 | 1,135 (97.59%) | 1,133 | P(present) 0.0125 / 0.0194 |
| Relation | Top relation | 6,850 | 6,827 (99.66%) | | 0.045 |

Every decision that differs is a near tie: verify's closer side is within
0.005 of 0.5, and relation's top-two margin is at most 0.009. The floor's
two verify flips include the runtime's first. Both sides keep 184 of the
unsupported-span lists identical to the release's. 19 of the 35 extract
questions that differ are the same on both rows: long texts hold tokens near
the pointer's 0.5, and any change of kernel moves a few of them. Extract's
rows were read with its first version; the second, pinned now, reads a
forked state of its own as span's does.

Verify's unsupported spans stay inside the answer, as the release's do
since `e17c4ecd`. Verify's training marks the answer's words only, but the
release decoded its pointer over the whole state: on these 300 requests,
5,319 of the 6,986 spans it returned lay outside the answer. Its
decode now clips them to the answer's characters and keeps them to the
answer's strings, as a span question's are kept to the strings it reads,
and the runtime does the same. Read again with both fixed, the release's
nouls are unchanged to the bit and its answer spans are the same on all
300 requests. The runtime keeps 247 of the 300 span lists identical to the
release's (186 when the context's spans counted) and agrees on 295 of the
298 decisions.

## Box

The family answers box questions with the release's box package. A request's
box questions read a state of their own (its image capped at 1,638,400 pixels,
no header), and each reads four edges through the package's readout. Every box
reads the same tokens and edge positions as the release's remote code. Every
box answered with any confidence lands within IoU 0.5 of the remote code's.

- **Date:** 2026-12-23, same hardware and stack.
- **Package:** `vllm-sr/mobius-1` at `76755262` (BF16), with its box package.
- **Reference:** the release's remote code (`model.decide`, which reads box
  under the kernels the package was measured with), one request at a time. On
  the evaluation set its answers equal, bit for bit, the ones it gives on
  MI325X.
- **Sets:**
  - 150 boxes from the release's box evaluation set: the dev split's first 128
    requests that show one image.
  - 622 boxes on the 213 single-image rows of the vision slice above: per row,
    one request with all its targets and one with its first alone. CV-Bench
    rows ask for the objects their options name; other sets ask for two
    targets that fit their pictures.
  - The release Space's 20 image boxes.

A box agrees when the two boxes' IoU is at least 0.5 (the hit criterion). An
edge's shift is how far its expected bin moves (bins of 1/128).

| Comparison | Boxes | Agree | Differ | Median edge shift | 99th percentile | Largest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Runtime vs remote code, evaluation set | 150 | 148 | 2 | 0.014 | 1.09 | 3.88 |
| Remote code: serving vs measured kernels, evaluation set (floor) | 150 | 149 | 1 | 0.013 | 1.19 | 4.13 |
| Runtime vs remote code, vision slice | 622 | 618 | 4 | 0.100 | 2.13 | 5.19 |
| Remote code: serving vs measured kernels, vision slice (floor) | 622 | 620 | 2 | 0.089 | 2.13 | 4.82 |
| Runtime vs remote code, Space | 20 | 20 | 0 | 0.024 | 0.63 | 0.71 |

Every box that differs is one both sides answer with confidence 0: its edges
cross, or spread over many bins, so a change in the low bits moves it far. The
remote code changes the same boxes in the same way when it reads them under its
serving kernels, and its edge shifts are as large as the runtime's. Read four
requests per forward instead of one, it agrees with itself on 168 of the 170
boxes of the evaluation set it can read. Counted strictly, 786 of the 792 boxes
agree (99.24%; with the 14 boxes at a time of a video in the track section, 800
of 806, 99.26%), under a strict bar of 99.5%.

**Verdict: box passes at the release's own floor.** That is the family's bar,
stated above: the runtime agrees with the remote code as often as the remote
code agrees with itself across its kernel settings and batch sizes, and only
near-ties differ. The near-ties are boxes at confidence 0 on both sides, the
same boxes the remote code flips.

The runtime answered the evaluation set in 183 ms median, the remote code in
243 ms; on the vision slice, 321 ms and 374 ms.

## Track

The family answers track questions, and a box at a time of a video, with the
release's track package, reading a video as the remote code does. The frames
are sampled at twice the question's rate per second (a box at a time: rate 1)
and read in windows of 32, each frame capped at 200,704 pixels. Each window is a
state of its own, led by its video line. Each moment (a pair of frames) is a
presence branch and a box branch, and a box at a time reads only the moment
nearest it. Every read has the same tokens and edge positions as the remote
code's.

- **Date:** 2026-12-23, same hardware and stack.
- **Package:** `vllm-sr/mobius-1` at `76755262` (BF16), with its track package.
- **Reference:** the release's remote code, one request at a time.
  - Real videos go through `model.decide`.
  - Clips go through its track reader (`predict_track`), reading a clip's
    frames as the release's evaluation reads its clips. A clip keeps every
    round(fps / (2 × rate))-th frame, where fps is the video's own frame rate.
- **Videos:** four real MP4s from 2 s to 14 s, the release Space's three and
  one more.
  - Through `/v1/decisions`, 30 requests: the Space's cases, and per video a
    track at rates 1 and 2 and boxes at three times.
  - As clips, 18 targets across the four videos, each read at rates 1 and 2
    (36 clips).
- **Held clips:** the first 24 clips of the release's held track evaluation
  set at rate 1, read as clips on one MI325X (gfx942) against the release
  evaluation's reading of the same clips. That reading is the track reader at
  one request per forward, which the served remote code matches bit for bit.
  The clips are not published.

| Comparison | Moments | Visibility agrees | Boxes agree | Mean IoU |
| --- | ---: | ---: | ---: | ---: |
| Runtime vs remote code, real videos through `/v1/decisions` | 138, and 14 boxes at a time | 152 | 152 | 0.957 |
| Runtime vs remote code, clips | 516 | 514 | 514 | 0.954 |
| Runtime vs remote code, held clips | 3,178 | 3,178 | 3,175 | 0.984 |

The visibility decision is P(visible) ≥ 0.5, and a box agrees when the two
boxes' IoU is at least 0.5. Two visibility decisions differ, both on the clips,
at 0.003 and 0.004 from 0.5. Five boxes differ, each answered with confidence 0
on both sides. On the held clips, whether a box hits the truth (IoU at least
0.5) is unchanged on 3,101 of the 3,109 moments that show the target. The
remote code reading the same clips four targets at a time is unchanged on
3,098, so the runtime moves the answers no more than batching does.

A refused request (a track beside an image, or a box past a video's end) is
refused for the same reason on both sides. On the real videos the runtime
answered in 2.1 s median against the remote code's 3.3 s, and it read the clips
in 142 s against 215 s.

## Golden answers

`rocm:gfx942` golden answers are recorded in
`registry/golden_answers_mobius.json` at the pin, with PyTorch 2.13.0. A
second load matches all 3. No CPU or CUDA reference is recorded yet; those
hosts serve `unverified`. Since 2026-12-23 the pin is `ab55407e`, whose
identity includes the vision pack; its calibrated temperatures move the
choice and yes/no golden answers, not the score. The pin then moved to
`76755262`, the six-extension release, whose identity also holds the
extension packages the family loads (verify, extract, relation, span, box
and track); its golden answers, read with those packages loaded, equal
`ab55407e`'s. The pin then moved to `ffa05942`, the release's fix for PDFs
read as text in its remote code, which loads the same files. The pin then moved to
`b980e3fa`, the release's extract v2, whose package forks as span's does and
decodes with the decode it registers. Its three files move the identity;
every other file is unchanged, and so are the golden answers. The pin is
now `e17c4ecd`, whose remote code keeps verify's spans inside the answer;
it loads the same files, so the identity and the golden answers stand.

On 2026-12-23 the package was also fetched by name at its pin and loaded on
one AMD Instinct MI325X (gfx942) with PyTorch 2.13.0: `mobius-1` (identity
`8e12d367`) matches all 3 of its golden answers there.
On 2026-12-24 it was fetched by name at `e17c4ecd` and loaded on one AMD
Instinct MI300X with PyTorch 2.13.0: the same identity, and all 3 golden
answers match.

## Reproduce

The reference engine and the slices are not published. The runtime side:

```bash
python3 tools/golden_answers.py vllm-sr/mobius-1 --device rocm:0 \
  --record vllm_srun/registry/golden_answers_mobius.json
```

and each slice request through `Runtime.call("decisions", body)` with
`ModelConfig(model=PACKAGE_DIR, device="rocm")`.
