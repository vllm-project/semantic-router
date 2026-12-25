# d3.1-nano golden answers on AMD Instinct MI300X

On 2026-12-16, two fresh processes on an MI300X (gfx942) matched all five
golden answers for `vllm-sr/d3.1-nano` at revision `2235850e`. The reference
applies only to `rocm:gfx942`. Other AMD architectures stay unverified.

- Runtime at `e0b3d00cf`, Python 3.12.3, PyTorch 2.14.0+rocm10.1.0,
  Triton 3.8.0, FLA 0.5.2 and OpenCV 5.0.0.93.
- The native runtime verified all ten package files and ran in BF16.
  The first run had no ROCm reference. With the pins, four of five
  answers matched the CPU reference at the GPU tolerance of 0.02.
  On `image_colour`, both chose `other`, but the probability of `green`
  was 0.2021 on the GPU and 0.2361 on CPU.

## Repeatability

The native runtime tuned the six forward FLA kernels with the golden
requests and the 19 requests in `tools/decision3_parity.py`. The servers
used `--systemone-schema vllm-sr/4.0` for the panel's `images` and `videos`
fields. Each request ran twice, one at a time.

With the ten tuning keys in `registry/kernel_choices.json`, two servers
started with separate empty Triton caches. Neither timed a kernel. Both
reported `matched` for all five questions against `rocm:gfx942`. Answers
and usage matched exactly across restarts on all 19 requests, including
the three video cases.

Against the run before pinning, all 19 requests kept the same decisions
and usage. The largest numeric difference was 0.01173 on `long-text`.
As a separate check, the native runtime without registry pins loaded
the same choices from FLA config files (`FLA_CACHE_MODE=full`). All 19
answers and usage records matched the pinned runtime exactly. These
comparisons cover native runtime restarts, not the package server.

## Reproduce

From `src/model-runtime`, start the server twice with different empty cache
directories. Save the first run's panel as the reference for the second.

```bash
vllm-srun serve vllm-sr/d3.1-nano --device rocm:0 --port 8101 \
  --systemone-schema vllm-sr/4.0 --autotune-cache "$(mktemp -d)"
```

In another shell, check `data[0].golden` at `/v1/models` on each start.
Save the first server's answers.

```bash
python3 - <<'PY'
import json
from pathlib import Path
from tools.decision3_parity import collect, panel

rows = collect("http://127.0.0.1:8101", panel())
Path("first.json").write_text(json.dumps({"reference": rows}))
PY
```

After the restart, compare the second server's answers.

```bash
python3 tools/decision3_parity.py --runtime-url http://127.0.0.1:8101 \
  --reference-file first.json --output second.json
```
