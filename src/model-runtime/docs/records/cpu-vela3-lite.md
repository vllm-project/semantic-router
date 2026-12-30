# vela3-lite on CPU: a run that stays unverified

On 2026-12-30, `vllm-sr/vela3-lite` served on one AMD EPYC CPU host and
answered its golden requests, but the readiness check reported it
`unverified`: `registry/golden_answers_vela3_d3.json` holds references for
this model only under `cuda:sm_89` and `rocm`, so there is no `cpu`
reference to check against. Under the recipes' verification rule a
platform is verified only when the runtime has reference answers for that
device class, so this record claims no verification. It records the run,
the exact stack, and the missing reference, so the gap is documented
rather than rediscovered.

- **Package:** `vllm-sr/vela3-lite`
  `c789afd6fbeaceb3c734b95b9ca3ad9772a7f434` (`model_sha256`
  `c0f959071e733c0642ca966c170cce8d228dce8ad58b546ff0f9c72302a61600`)
  over its pinned base `vllm-sr/d3-lite`
  `9c10703193afc7c7d28c88201c0364bfbbf58320`. The runtime verified all 25
  package files against the registry pins before serving.
- **Host:** an AMD EPYC 9D25 virtual machine (4 vCPUs, AVX-512 with native
  BF16, no AMX), about 6 GiB of memory, Linux 7.0.0-58-generic, x86_64.
  The host was shared with other jobs. The model ran with `--threads 4`.
  This host's golden key is `cpu:x86_64:avx512:bf16_native:amd`.
- **Software:** the runtime at `0439c2d5`, installed from
  `src/model-runtime` with `requirements-lock.txt` into Python 3.12.3,
  with PyTorch 2.14.1+cpu. NumPy 2.5.3, tokenizers 0.23.2, safetensors
  0.8.0, OpenCV 5.0.0.93 and Pillow 13.0.0 came from the lock. The host
  could not use a container runtime, so the run used no image and has no
  image digest; `src/model-runtime/Dockerfile` installs the same PyTorch
  and lock. There is no driver on CPU.
- **Precision:** `--dtype auto`, which served the model in float32 on
  this host.

## Golden check

```bash
vllm-srun serve vllm-sr/vela3-lite --device cpu --threads 4
```

The server reached `ready` and reported this at `/v1/models`:

```json
{"status": "unverified", "checked": 0, "matched": 0, "reference": null}
```

`tools/golden_answers.py vllm-sr/vela3-lite --device cpu` produced this
host's answers for the family's four golden questions (attack, contact,
domain, topic) with no errors and no missing or non-finite values. With
no recorded `cpu` reference, nothing compared them: `checked` is 0 not
because answers disagreed, but because there is no reference for this
device class. The `cuda:sm_89` and `rocm` references belong to other
device classes and say nothing about this host.

What is missing is a `cpu` baseline in
`registry/golden_answers_vela3_d3.json`, recorded on the device class the
maintainers intend as the baseline, the way the Decision 3.0 `cpu`
references were recorded for the d3 sizes. Once one exists, a run like
this one can be checked against it and the recipe can claim the platform.

## Not measured

- The `vela3_d3` parity panel against the package's own runtime: the
  requests were generated (`tools/vela3_d3_parity.py generate --count 40
  --seed 0`: 40 requests, 310 questions, the same panel shape as
  [vela3-d3-parity](vela3-d3-parity.md)), but the package-side reference
  run did not finish on this shared host, so no parity numbers are
  claimed.
- An image built from `src/model-runtime/Dockerfile` (`vllm-sr serve
  --engine --platform cpu`): this host could not run a container.
- Other CPU hosts: Arm64, Intel, and AVX2-only.
- Throughput or latency figures, since the host was shared.
