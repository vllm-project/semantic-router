# Compare agent routing signals on fixed requests

Use a private copy of a canonical SWE recipe with the three-way `swe_difficulty`
and `swe_turn_type` questions and a `swe_hard_strong` decision that references
`swe_difficulty:deep`. Run the example from this directory. Install Recipe Lab's
Python dependencies first.

```sh
python generate.py parent.yaml private-arms --deep-cut 0.25 --mini-artifact vllm-sr/vela3-mini
for config in private-arms/*.yaml; do
  router -validate-config -config "$config" || exit 1
done
```

The output directory must be new. Each file contains the full deployment,
including any private provider settings. Keep the directory outside version
control. The baseline preserves the original bytes. Validate with the Router
version you will serve and check the loaded model card for question support.
Run each arm separately in an isolated stack. The generator only writes files.

* Compare `difficulty` and `phase` separately to `baseline`. Both judge the next
  action. Each changes one question while keeping its option keys and predicate.
* Compare `deep_band` to `baseline`. The projection reads the raw probability
  for deep even when another choice wins. The example cutoff of 0.25 is a
  hypothesis. Record signal evidence with `deep_band` as the parent so
  `projection_scores.swe_deep_probability` is present. Supply the packet
  to `plan-space --signal-evidence` to generate cuts from observed route
  changes (see the [command reference](../../REFERENCE.md)). Sweep them on
  development data and freeze the chosen cut before held-out runs.
  Keep the other branches and decision priorities in the comparison.
* Compare `previous_turns` to `request_control`. Both include the latest user
  message because the Router requires it for this setting. Compare the control
  to baseline to measure the impact of including that message. Check where
  assistant messages occur. Router revision `60ec4d49` reads only turns **before**
  the latest user message here. For a tool loop after that message, use the
  paired inputs below to test the actual previous action.
* Pass `--mini-artifact` to generate `mini_choice` and `mini_score`. Both use the
  supplied managed default deployment artifact for the entire stack. Compare
  `mini_choice` to `difficulty` for model effects. Compare `mini_score` to
  `mini_choice` for the ordinal readout. Its three levels use the same anchors
  and match at expected level 1.5 by default (`--score-cut`, range 0 to 2).
  Check device capacity and any other rules that reference choice labels.

## Include the previous assistant action in a tool loop

The optional offline adapter expects a single-task DSH event log with two
opening user messages (task, runtime snapshot) followed by assistant and tool
events. Verify this ordering before use. For each assistant response it builds
two inputs from the prefix available immediately before that response.

```sh
python assistant_pairs.py private-arms/baseline.yaml session.jsonl private-arms/pairs.jsonl
```

Each row contains `step` and two request bodies for the model runtime's
`/v1/decisions` endpoint. Send `control` and `assistant` to the same isolated
model. Both include the first 6,144 UTF-8 bytes of the task and the last 8,192
bytes of tool output. The second adds up to 1,024 bytes of the preceding
assistant text, tool names and descriptions. The first pair is identical.
These compact inputs test the effect of the previous action independently of
the Router's own truncation. They can contain private task data.

Run both contexts with the original pair of questions and then with both
rewrites. This sends four requests per step to the specified worker and writes
answers, usage and elapsed seconds. Use a separate output file per session.

```sh
python compare.py private-arms private-arms/pairs.jsonl private-arms/answers.jsonl \
  --url http://127.0.0.1:8100/v1/decisions --model vela3.1-fast
```

For a score-capable worker, ask both difficulty questions on each control
input in one call. The elapsed time covers both questions.

```sh
python compare.py private-arms private-arms/pairs.jsonl private-arms/mini.jsonl \
  --url http://127.0.0.1:8100/v1/decisions --model vela3-mini --compare-score
```

Record missing answers, raw probabilities, winning labels, predicate matches,
changed routes and latency separately. Review changed requests against the
actual next action. Group held-out data by task. Rerun paired episodes to
measure task success and elapsed time once the execution environment is stable.
