# CPU: vela3.1-fast deciding the routing recipes' instructions

This record measures how long `vllm-sr/vela3.1-fast`'s decision takes on a CPU
for each of the routing recipes' instructions. vela3.1-fast is the routing
recipes' default decision model on a CPU. The questions are the recipes' own:
the Agent turn reading judgment set, six choice questions per instruction in one
System One call ([`recipes/judgments/agent-turn-reading`](https://github.com/vllm-project/semantic-router/tree/26e2218d21ea6fd8c18a060bef9ec3bb2eec3488/recipes/judgments/agent-turn-reading)).

- **Date:** 2026-12-21.
- **Device:** 64 CPUs of a two-socket AMD EPYC 9575F (Zen 5) host, shared with
  other jobs; the model ran alone.
- **Stack:** vllm-srun 0.2.0 and PyTorch 2.14.1+cpu with the runtime's
  defaults for vela3.1-fast on CPU: FP32, no zentorch. 24 threads
  (`OMP_NUM_THREADS=24`).
- **Package:** vela3.1-fast at `0ed6ed30`, the revision
  `registry/tables/vela3.py` pins.
- **Method:** each routing recipe's bundle with its default style, composed
  with vela3.1-fast for CPU (`recipes/tools/build.py bundles --decision-model
  vllm-sr/vela3.1-fast --platform cpu`), runs in the Router, one recipe at a
  time. Its probes (`recipes/routing/*/probes.yaml`, 193 for the
  nine recipes) go to Router Preview one at a time
  (`tools/calibration/recipe/recipe_conformance.py eval --scope policy`), which
  records each probe's wall time.

## Time per instruction

| Instructions | Probes | p50 | p95 | Max |
| --- | ---: | ---: | ---: | ---: |
| Every probe | 193 | 1.9 s | 2.6 s | 10.6 s |
| Every probe but the long-context one | 184 | 1.8 s | 2.6 s | 2.6 s |
| One turn | 101 | 1.7 s | 1.9 s | 2.1 s |
| With the previous instruction and answer | 83 | 2.4 s | 2.6 s | 2.6 s |
| The long-context probe (80 KB of input), one per recipe | 9 | 9.1 s | 10.1 s | 10.6 s |

d3-mini took 7.3 s (p50) and 9.5 s (p95) for the same 184 probes, and 33.2 s
for the long-context one, on the same host with its own defaults, BF16 on every
core ([cpu-d3-mini-routing-recipes.md](cpu-d3-mini-routing-recipes.md)).

## The probes

134 of the 193 probes route as they expect. The probes are written against
d3-mini, their reader, with which all 193 do; they check the recipes' rules,
not a decision model. The 59 others, by what vela3.1-fast read:

- 28 hard instructions (every `plan-hard`, `review-hard` and `implement-hard`
  probe, and one `private-hard`) read as medium, so they stay a level lower.
- 9 follow-ups that ask for the same kind of work ("Also write the exit
  criteria in the same format.") read as new work.
- 6 "Think harder about … and double-check your reasoning" instructions read
  as a request for another approach.
- 5 questions near the line between easy and medium ("Why does Python's GIL
  slow down CPU-bound threads but not I/O-bound ones?", "What does p < 0.05
  mean?") read one level off.
- 3 clarifying questions ("What do you mean by …?") read as a re-ask.
- 8 others read a role or the feedback differently. One of them, an
  `escalate` probe, routes as expected but reads the conversation as
  returning to earlier work where the probe expects it to continue.
