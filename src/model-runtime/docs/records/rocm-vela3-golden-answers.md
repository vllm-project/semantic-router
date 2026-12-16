# Vela 3 Fast and Pico golden answers on AMD Instinct MI300X

On 2026-12-16, all 102 answers matched both the CPU and NVIDIA H200
references within the GPU tolerance of 0.02. A fresh process loaded each
model by name and matched all 102 against the new `rocm:gfx942` references.
Other AMD architectures have no new reference.

The native runtime at `3ee1ae881` ran on one MI300X with Python 3.12.3,
PyTorch 2.14.0+rocm10.1.0 and Pillow 12.3.0. The vision check includes
the inline image.

| Model | Revision | CPU | CUDA sm_90 | ROCm gfx942 reload |
| --- | --- | ---: | ---: | ---: |
| vela3-fast | `7cbefd4b` | 8/8 | 8/8 | 8/8 |
| vela3.1-fast | `0ed6ed30` | 8/8 | 8/8 | 8/8 |
| vela3-fast-vision | `1e13154c` | 4/4 | 4/4 | 4/4 |
| vela3.1-pico-380m | `a79cbf66` | 41/41 | 41/41 | 41/41 |
| vela3.1-pico-150m | `dad77ad7` | 41/41 | 41/41 | 41/41 |

## Reproduce

From `src/model-runtime`, compare each family against the recorded
references. The `previous` field reports the counts for each device.

```bash
python3 tools/golden_answers.py --family vela3 --device rocm:0
python3 tools/golden_answers.py --family vela3_pico --device rocm:0
```

Start `vllm-srun serve vllm-sr/vela3-fast --device rocm:0` for each model
in turn. Check `data[0].golden` at `/v1/models` for `matched` and
`reference: rocm:gfx942`.
