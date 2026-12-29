# Measure steady-state service time

Use `tools/single_card_perf.py` with the [decision replay panel](single_card.md). Every entry in
the file is submitted concurrently in one group. Use one body for latency
or multiple distinct bodies for batching. The tool starts a fresh native
runtime on CPU or one visible NPU. It disables the result cache and media
workers. Model-internal caches may warm up. Each run writes a new file.

```bash
PYTHONPATH=. python tools/single_card_perf.py record \
  --device npu:0 --model "$MODEL_DIR" --requests panel.json \
  --warmup 4 --samples 32 --output "$OUT"

python tools/single_card_perf.py compare --order ABBA \
  --p50-limit 3 --p95-limit 5 A1.json B1.json B2.json A2.json
```

Run the first command four times in the order shown, switching checkouts
and output paths. For BAAB, use B1 A1 A2 B2 in chronological order.
Repeat separately on the default host scheduler and with a fixed CPU mask.
Use the same device, host, software versions and thread settings. Set limits
from prior unchanged runs for each workload. The example percentages are
illustrative. Use `--max-num-batched-tokens` when evaluating an explicit cap.

Each timer covers the group from dispatch through completion and one NPU
synchronization, excluding validation. The recorded forward phase is runtime
wall time, including host activity. P95 uses the nearest rank. Throughput is
group width divided by mean elapsed seconds. NPU peak allocation includes
the resident model, with counters reset after warmup. Startup is separate.
Every response is checked against the first response with an absolute
tolerance of 1e-6 and a 0.5 decision threshold. The global `--atol` option
precedes the subcommand. Use a fixed-shape panel for timing and the replay
tool for intentionally variable outputs.

The comparison reports per-process and pooled measurements. It requests
review if the absolute A/A spread, pooled slowdown or both paired slowdowns
exceed a limit, or if peak NPU allocation increases. A review exits nonzero.
These are screening rules. Multiple samples from a process share scheduling
history and cannot establish statistical equivalence across deployments.
