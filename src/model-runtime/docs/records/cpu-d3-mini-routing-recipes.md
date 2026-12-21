# CPU: d3-mini deciding the routing recipes' instructions

This record measures how long `vllm-sr/d3-mini`'s decision takes on a CPU for
each of the routing recipes' instructions, with the questions the recipes ask:
the Agent turn reading judgment set, six choice questions per instruction in one
System One call (`recipes/judgments/agent-turn-reading`). It also checks how
faster models decide the same probes.

- **Date:** 2026-12-20.
- **Device:** 64 CPUs of a two-socket AMD EPYC 9575F (Zen 5) host with 160
  cores, shared with other jobs (load average 25 to 40).
- **Stack:** vllm-srun 0.2.0 and PyTorch 2.14.1+cpu with the runtime's
  defaults on CPU: BF16, every core, no zentorch (opt-in, see
  [cpu-zentorch-d3.md](cpu-zentorch-d3.md)).
- **Package:** d3-mini at `a475367d`, the revision
  `registry/tables/decision3.py` pins.
- **Method:** each routing recipe's default bundle, composed with d3-mini for
  CPU (`recipes/tools/build.py bundles --decision-model vllm-sr/d3-mini
  --platform cpu`), runs in the Router. Its
  probes (`recipes/routing/*/probes.yaml`, 193 for the nine recipes) go to
  Router Preview one at a time (`tools/calibration/recipe/recipe_conformance.py
  eval --scope policy`), which records each probe's wall time and each signal's.

## d3-mini

All 193 probes route as expected. The System One call is the decision's whole
cost: Preview's time beyond it is at most 25 ms on any probe.

| Instructions | Probes | p50 | p95 | Max |
| --- | ---: | ---: | ---: | ---: |
| Every probe | 193 | 7.6 s | 27.5 s | 46.2 s |
| Every probe but the long-context one | 184 | 7.3 s | 9.5 s | 39.4 s |
| One turn | 101 | 6.2 s | 8.5 s | 39.4 s |
| With the previous instruction and answer | 83 | 8.3 s | 12.9 s | 25.4 s |
| The long-context probe (80 KB of input), one per recipe | 9 | 33.2 s | 42.4 s | 46.2 s |

The model-runtime record [cpu-zentorch-d3.md](cpu-zentorch-d3.md) measured
d3-mini at 9.9 s per request (p50) on a 32-core slice of an AMD EPYC 9755, and
5.8 s with zentorch's kernels, on a different question set.

## Faster models

Each model below was composed for CPU in place of d3-mini and ran the same 193
probes. The four ran side by side on the host, so their times are longer than
each would take alone.

| Model | Parameters | Probes as expected | p50 | p95 |
| --- | ---: | ---: | ---: | ---: |
| d3-lite | 0.85B | 145 / 193 | 3.8 s | 6.5 s |
| vela3.1-fast | 1.9B | 134 / 193 | 3.7 s | 8.1 s |
| d3-nano | 2.2B | 116 / 193 | 4.8 s | 10.6 s |
| vela3-fast | 1.5B | 101 / 193 | 3.6 s | 8.0 s |

None of them routes every probe as d3-mini does. The probes are written against
d3-mini, their reader, and check the recipes' rules; they don't rank decision
models.
vela3.1-fast, the recipes' default on a CPU, measured alone:
[cpu-vela3.1-fast-routing-recipes.md](cpu-vela3.1-fast-routing-recipes.md).
