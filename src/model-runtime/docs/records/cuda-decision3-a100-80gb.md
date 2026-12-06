# Decision 3 service results on NVIDIA A100-SXM4-80GB

Service latency, throughput, device memory, and answer stability for all six
official Decision 3 recipes on a single NVIDIA A100-SXM4-80GB (MIG disabled).
At native model runtime revision `271f38dd46c6cf779ca0cce378d4a0904158f27e`,
every recipe completed 614 requests (3,684 total) over `/v1/systemone` with no
HTTP or transport errors, non-finite outputs, OOM responses, or missing answers.
See [#5143](https://github.com/vllm-project/semantic-router/issues/5143).

## Environment and execution path

- **Device:** one NVIDIA A100-SXM4-80GB (MIG disabled), CUDA device 0; container
  quota of 14 CPU cores (`--threads 14`) and 248 GiB RAM, one recipe per process.
- **Stack:** source install at `271f38dd46c6cf779ca0cce378d4a0904158f27e`,
  NVIDIA driver 595.91.07, Python 3.12.3, PyTorch 2.12.1+cu132, Triton 3.7.1,
  and FLA core 0.5.2.
- **Execution path:** official BF16 Decision 3 packages require exact kernels
  (`approximate_kernels=False`), so CUDA approximate fused element-wise kernels
  were skipped (`fused_layers = 0` in all six engine receipts). `fla` ran
  `chunk_gated_delta_rule`, `torch-reference` ran `causal_conv1d`, and CUDA
  graphs captured and replayed alongside eager execution.
- **Scope:** single-GPU text workload and within-recipe answer consistency
  (model cards report `approximate` numerics and `unverified` goldens);
  reference parity and multimodal inputs were not run.

## Workload

Each pinned package was served via `vllm-srun serve` with `--result-cache-entries 0`
on the 24-case text panel defined in [cuda-decision3-a100-80gb.json](cuda-decision3-a100-80gb.json)
(each case asks Choice, Noul, and Score questions):

1. At concurrency 1, 4, and 16, cycle through the 24-case panel for 96 warmup
   requests followed by 96 timed requests.
2. Compare five repeats of case 0 against its initial answer, then repeat after
   one long-text request (`long-8192-target`).
3. Restart the serving process and compare cases 0, 1, and 3 against their
   initial answers.

Categorical answers use exact matching and numeric fields use
`atol=1e-5, rtol=1e-5`. Latency is loopback HTTP p50/p95 in ms; throughput is
successful requests per second over timed wall time. Load-to-ready covers
verification, model loading, calibration, and warmup. Device memory is sampled
via NVML every 100 ms; the JSON also records PyTorch allocated and reserved bytes.

## Results

Every recipe completed 614 requests with 0 failures and passed the repeat,
post-long-input, and restart checks. Performance cells show
`p50 / p95 ms (req/s)`.

| Recipe | Concurrency 1 | Concurrency 4 | Concurrency 16 | Load to ready (s) | Ready / sampled peak device memory (GiB) |
| --- | --- | --- | --- | ---: | ---: |
| d3-edge | 13.68 / 16.61 (69.46) | 47.93 / 73.19 (87.52) | 140.82 / 169.20 (108.94) | 9.92 | 4.08 / 4.08 |
| d3-lite | 18.14 / 23.72 (52.20) | 44.90 / 87.68 (68.03) | 270.35 / 346.25 (57.86) | 10.58 | 4.60 / 4.60 |
| d3-nano | 21.56 / 29.91 (42.68) | 58.48 / 89.10 (61.19) | 223.97 / 273.30 (68.77) | 16.87 | 7.37 / 7.43 |
| d3-mini | 41.54 / 52.88 (24.28) | 127.06 / 183.01 (30.42) | 503.03 / 576.01 (31.30) | 18.33 | 12.35 / 12.95 |
| d3-flash | 54.22 / 72.97 (17.40) | 177.87 / 269.24 (20.72) | 792.70 / 930.95 (19.54) | 18.73 | 18.04 / 20.14 |
| d3 | 150.87 / 233.04 (6.06) | 577.07 / 927.74 (5.97) | 2,546.81 / 2,977.93 (6.11) | 57.04 | 50.74 / 54.59 |

Package revisions, per-file SHA-256 digests, package sizes, kernel and graph
receipts, and the full workload definition are recorded in
[cuda-decision3-a100-80gb.json](cuda-decision3-a100-80gb.json).

## Reproduce

Use an idle A100 80 GB with MIG disabled, Python 3.12, PyTorch 2.12.1+cu132,
and Triton 3.7.1. From the repository root:

```bash
git switch --detach 271f38dd46c6cf779ca0cce378d4a0904158f27e
python -m pip install -c src/model-runtime/requirements-lock.txt ./src/model-runtime fla-core==0.5.2
```

Download the files listed under `package_files_sha256` from each pinned Hub
revision (`hf download <repo> <file> --revision <sha> --local-dir <dir>`),
verify their SHA-256 values, and serve one process at a time (shown for
`d3-edge`):

```bash
vllm-srun serve ./models/d3-edge --served-model-name vllm-sr/d3-edge \
  --device cuda:0 --host 127.0.0.1 --port 18143 --threads 14 \
  --offline --result-cache-entries 0 --load-attempts 1
```

Once `/v1/models` reports ready, send the first recorded case with `jq` and
`curl` (set `record` to the path of `cuda-decision3-a100-80gb.json`):

```bash
(
  set -o pipefail
  record=/path/to/cuda-decision3-a100-80gb.json
  jq -ce '.workload.panel |
    {model: "vllm-sr/d3-edge", state: .texts[0], questions}' "$record" |
    curl --fail --silent --show-error --max-time 600 \
      -H 'Content-Type: application/json' --data-binary @- \
      http://127.0.0.1:18143/v1/systemone |
    jq -e '.answers | select(
      .domain.type == "choice" and
      .reasoning.type == "noul" and
      .difficulty.type == "score")'
)
```

For the full suite, run the 24-case panel at concurrency 1, 4, and 16 (96 warmup
and 96 timed requests each), followed by five repeats of case 0, one
`long-8192-target` request, five more repeats of case 0, and a process restart
checking cases 0, 1, and 3.
