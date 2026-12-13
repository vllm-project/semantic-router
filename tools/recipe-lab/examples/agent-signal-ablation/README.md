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

## Sweep the two readouts on an existing score-capable deployment

```sh
python generate.py parent.yaml private-study --score-on-parent --deep-cut 0.25 --score-cut 1.0 --stall
```

This keeps the parent's deployment, including an external worker. Compare
`revised_deep_band` (raw probability of deep) with `score_band` (expected
level, 0 through 2) on the same prefixes and anchors. For a managed Mini
deployment the corresponding pair is `mini_choice_band` and `score_band`.
`mini_score` also exposes the direct predicate for a fixed-cut comparison.
The initial cuts use different units. Match actual strong traffic when
comparing them. Check both the decision and the selected backend.

Capture a fresh signal packet for **each** generated parent. Run
`plan-space --signal-evidence` with that exact config. Inspect the shared
projection boundary, its allowed values and replay exposure before proposing
a child. A skipped question can produce a default projection of zero.
`unconfirmed_zero_scores` counts zeros without complete raw SystemOne evidence.
These rows still participate in route replay but cannot seed cutoffs.

## Test one-turn escalation separately

Install Recipe Lab or put `tools/recipe-lab` on the forwarding process's
`PYTHONPATH`. For the optional `stall` arm, apply this before serializing
each outgoing Chat Completions body:

```python
from recipe_lab.adapters.tool_stall import annotate_chat

payload = annotate_chat(payload)
```

The adapter owns the metadata key `swe_tool_stalled`. It sets the string
`"true"` on the next request after nine consecutive matching nonempty Bash
outputs from at most three distinct commands. It joins calls by ID and
fires once per uninterrupted streak. Supply the full history. Truncation can
hide or repeat a trigger. The rule can also match intentional polling.
Check the selected backend because another rule may already select strong.

Use `python replay_stalls.py session.stdout.jsonl` to screen DSH logs.
`after_steps` lists completed steps followed by an escalation opportunity.
Verify markers on the forwarded chat bodies and rerun episodes to measure
delivery and cost after the first changed response.

## Prepare bounded recovery without session protection

The older `stall` arm above is a one-turn metadata intervention. For sustained
recovery, use the Router's native evidence and keep the parent immutable:

```sh
python recovery.py parent.yaml recovery.yaml --recipe default --repeat-limit 9 --rescue-calls 3
```

This only writes a new configuration; it does not deploy or evaluate it. The
selected recipe must have `swe_hard_strong` with backend bindings and the Noul
question `swe_failure_present`. Existing action/guard decisions require a
separate precedence review. Session protection must be disabled. No metadata
adapter is required for this arm.

The prepared strong decision escalates repeated reads, reported shell
timeouts and new repair failures. `tool_timeout` observes only the latest
completed batch. A timeout can trigger rescue before the first edit.
`tool_repair_failure` observes the latest tool batch: a sequential repeat of
the same failed operation/check, or a test failure after a recognized edit.
A first baseline failure alone does not qualify. An old unresolved failure
remains recorded but does not escalate intervening reads. A
known missing-description repair on an already specified command stays on
the ordinary lane once. A second consecutive rejection for the same command
escalates, with three rescue continuations before blocking. These thresholds
are configured by `--argument-repeat-limit` and `--rescue-calls`; a successful
retry clears the streak. Other missing operands do not get this exception. The
old difficulty/implement OR conditions are replaced. Other decisions and
backend settings are preserved.

The Router pairs calls and results by ID, tracks failed checks by scope, and
clears them only after matching verification. XFail/skip and unrelated passes
cannot erase a failed check. The default lane resumes when no new escalation
event or stall remains; that routing choice does not certify task completion.

One short Noul question asks only whether an unclassified local result reports
an actual failure. Its exclusive input is
`{request: false, tool_failure_review: true}`: one operation and a bounded
excerpt, with no task instructions or task history. The Router supplies it
only after an observed edit or a sequential repeated ambiguous report. It
skips inference entirely for ordinary reads, recognized failures/recoveries,
known metadata repairs, missing evidence and ambiguous multi-result batches.
Putting a cheap condition beside a semantic signal in an AND rule alone
does **not** provide this execution gate. `--task-tool-calls` is deprecated;
an explicit valid value warns and no longer widens this input.

This policy reacts to observed repair feedback. It cannot predict the first
difficult design step, recognize every custom shell mutation, or infer a
semantic defect with no explicit failure evidence. A low probability or model
error is not verified recovery; `on_unknown: no_match` leaves the ordinary
lane eligible while native failure/stall conditions remain independent.
Review missed events and false escalations on recorded prefixes. Fewer strong
selections or less Vela time alone does not establish task quality or speedup.

### Capture a timeout hidden by a pipeline

A direct harness timeout marker is sufficient. For pipelines such as
`timeout 5 build | tail -2`, the last command can succeed after the producer
hits its limit. For fresh, noninteractive Bash 5+ tools, copy
`observe_timeout.bash` into the disposable work image and set `BASH_ENV` to
its absolute in-container path in the tool runner's environment. Keep this
setting identical across compared arms. Use a fresh shell without an existing
startup hook. Test the observer independently with

```sh
BASH_ENV="$PWD/observe_timeout.bash" bash -c 'timeout 0.1s sleep 2 | tail -1'
```

The observer reads the final pipeline's `PIPESTATUS` at shell exit. It leaves
stdout, the pipeline exit code and `pipefail` unchanged. Only a first-stage
status of 124 on a leading deadline wrapper adds a stderr line like
`[tool execution: first_exit_code=124 exit_code=0 elapsed_ms=102]`.
Keep that trailer in the tool result with its original `tool_call_id`.
It is visible to the agent and Router. The Router keeps both codes and the
elapsed time in the paired observation. Status 124 is a timeout convention
that a child process can also return. Elapsed time alone never establishes
a timeout. Unsupported command syntax, replaced EXIT traps and stripped
stderr can hide this evidence. The observer cannot recover missing exit
codes from old recordings.

### Rescue a stalled probe before the first edit

The default `--probe-limit 4 --rescue-calls 3` routes to the strong lane
at counts 4, 5 and 6 of `pre_edit_repeated_output`. A single new observation
breaks the streak. A recognized edit ends this pre-edit policy for the user
turn. This signal alone never blocks a request or clears a failed check.

Eligible probes are simple foreground programs under `timeout` or inline
evaluations with `-c`, `-e` or `--eval`. The executable, working context and
full nonempty output must repeat. Varying arguments remain distinct for
retry, recovery and exact read detection. An unchanged result is only a
hint. Scripts that change files internally can escape edit detection and
new but unhelpful output can keep resetting the counter. Review the
thresholds on recorded prefixes before using the recipe.

### Repeated read limits

At nine identical sequential reads, the next request escalates. Repeated reads
continue matching rather than triggering only once. At twelve, the higher
priority `tool_recovery_budget_exhausted` decision blocks with HTTP 400. This
bounds three further *identical-read continuations*, not all strong-model
calls. A changed observation resets this narrow detector; it does not certify
task completion. Clients must record the block as an unsuccessful task, not
retry it indefinitely or count it as a model answer.

Harness notifications may mark their user messages with `name: vsr_runtime`.
They continue the same task and do not reset the detector. Legacy DSH repeat
notices also continue it when their complete format and operands match the
actual completed repeated reads. Ordinary user instructions still reset it.

Both thresholds are numeric predicates in the recipe. The existing
`threshold-search` proposer can edit them with an explicit integer range;
keep the exhaustion threshold above the escalation threshold. Do not change
the detector outside the recorded candidate configuration during search.

For model-free inspection of recorded prefixes, build the actual Router
extractor from the Router Go module:

```sh
make build-replay-tool-progress
bin/replay-tool-progress < prefixes.jsonl > tool-evidence.jsonl
```

Each input line is `{"step": 1, "request": {"model": "auto", "messages": [...]}}`.
Supply only messages visible before that step, with original tool call IDs.
The output contains bounded recent observations, unresolved failures and
counts. It invokes no model or task tool. Prefix replay verifies extraction
and rule behavior; it cannot establish the quality or speed of a continuation
after changing the selected model. Keep recorded task content private.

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
