# Sonnet and Haiku as delegated coding agents

With Sonnet 5.5 as the parent, switching the builder to Haiku 5.5 reduced
Router-estimated cost by 59% across 24 paired trials at the configured base
rates. The Sonnet-builder arm resolved 21/24 runs and the Haiku-builder
arm resolved 19/24.

## Method

- Eight SWE-bench Verified tasks from distinct repositories, with three trials
  per task and two arms per trial. The [per-run results][results] list the
  dataset revision and repository base commits. Arm order was randomized within
  each pair with seed 5362.
- Both arms used hosted Sonnet 5.5 for the parent, the same task and tool set
  within a pair, and Claude Code 2.1.341. The Router assigned the
  `general-purpose` builder either Sonnet 5.5 or Haiku 5.5 and pinned each
  agent to its assigned model.
- SWE-bench 5.0.2 scored the final code from each run.
- The task prompt requested one `general-purpose` builder per run. Every
  included builder made a successful edit, matched its parent transcript, and
  had model evidence in the matched Router and client records. The Router
  configs use [Anthropic's base API rates][pricing] for input, output, and prompt
  caching.

## Results

| Metric | Sonnet builder | Haiku builder |
| --- | ---: | ---: |
| Resolved | 21/24 | 19/24 |
| Total Router estimate | $11.093 | $4.563 |
| Router estimate per resolved run, including failed runs in the cost | $0.528 | $0.240 |
| Total wall time | 82.2 min | 97.0 min |
| Parent reworked a builder-edited file | 5/24 | 4/24 |

Both arms passed in 18 pairs and failed in two. Sonnet alone passed in three
pairs and Haiku alone passed in one. Haiku cost less in 22 pairs and finished
faster in seven.

Task-cluster bootstrap intervals (5,000 resamples across the 8 tasks, seed
5362):

- Success difference (treatment minus control): -8.3 pp (95% CI [-25.0, 0.0]
  pp; one-sided 95% lower bound -25.0 pp).
- Router estimate cost ratio (treatment / control): 0.411 (95% CI
  [0.311, 0.658]).
- Wall-time ratio (treatment / control): 1.180 (95% CI [0.960, 1.383]).

### Per-task outcomes

| SWE-bench instance | Sonnet resolved | Haiku resolved |
| --- | ---: | ---: |
| `django__django-10554` | 2/3 | 0/3 |
| `matplotlib__matplotlib-25775` | 3/3 | 3/3 |
| `pallets__flask-5014` | 3/3 | 3/3 |
| `pydata__xarray-4695` | 3/3 | 3/3 |
| `pylint-dev__pylint-7080` | 1/3 | 1/3 |
| `pytest-dev__pytest-7432` | 3/3 | 3/3 |
| `sphinx-doc__sphinx-8593` | 3/3 | 3/3 |
| `sympy__sympy-15349` | 3/3 | 3/3 |

### Token usage and cost

Replay and the client journal account for 1,159 completed inference requests.
The 48 scored runs totaled an estimated $15.66 at the configured base rates.
Applying [Anthropic's long-context rates][pricing] to the five Haiku requests
over 100,000 input tokens brings the estimate to $15.78 ($11.09 for the Sonnet
arm and $4.69 for the Haiku arm). Recorded model-call estimates across the
full study totaled $41.94, including calibration and preliminary runs.

| Arm and role | Requests | Input tokens | Output tokens | Cache read | Cache write | Router estimate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sonnet arm, parent | 237 | 3,812,709 | 102,897 | 1,772,794 | 48,966 | $5.311 |
| Sonnet arm, builder | 300 | 4,331,075 | 87,855 | 2,013,713 | 135,509 | $5.782 |
| Haiku arm, parent | 205 | 2,747,853 | 79,226 | 1,295,379 | 83,045 | $3.868 |
| Haiku arm, builder | 417 | 10,695,086 | 128,169 | 4,917,927 | 136,714 | $0.694 |

Builder calls accounted for 78% of the estimated dollar savings even though
Haiku issued 39% more builder requests (417 vs. 300), 2.47x the cumulative
input tokens, and 1.46x the output tokens. On Pylint, extra parent cost
outweighed the builder savings, and the Haiku arm cost more overall.

### Model requests, tool calls, and time

Model requests are completed inference calls recorded by the Router. Tool
calls are the invocations in the transcripts, including attempts that returned
errors. A single model response can ask for multiple tool calls.

| Metric | Sonnet builder | Haiku builder |
| --- | ---: | ---: |
| Model requests per run, both roles (median) | 17 | 18 |
| Builder model requests per run (median) | 10 | 11 |
| Builder tool calls | 291 | 408 |
| Builder `Read` calls | 66 | 123 |
| Builder `Edit` calls | 86 | 127 |
| Builder `Bash` calls | 133 | 154 |
| Builder `Write` calls | 6 | 4 |

Haiku builders made more model requests in 16 of 24 pairs. The median paired
increase was one request, and the three Matplotlib trials accounted for 51 of
the 117 additional builder requests. Across the 18 pairs where both arms
resolved, builder requests still rose from 236 to 327. Most extra tool use
came from reads and edits. The builders successfully edited 62 and 66 distinct
files, respectively, counted separately within each run and summed across runs.

The parent used 72 model requests before handoff and 165 after it in the Sonnet
arm. Those counts were 82 and 123 in the Haiku arm. Across both roles, requests
rose from 537 to 622.

The median builder request took 8.1 seconds with Sonnet and 9.2 with Haiku. The
elapsed time from delegation to handoff summed to 44.4 and 67.9 minutes across
the 24 runs per arm. After handoff, the total fell from 29.9 to 20.3 minutes,
with the Haiku arm faster in 12 of 24 pairs for that phase. These elapsed
times include tool use and any overlapping parent work.

### Parent rework and task outcomes

A parent action counts as rework when it changes a file the builder
successfully edited, including a test or changelog. Inspecting or testing the
edit counts as verification. Because shell commands during testing can have
ambiguous side effects, all 48 parent verdicts were confirmed by manual
transcript review. The Sonnet arm had 19 verified and five reworked returns.
The Haiku arm had 19 verified, four reworked, and one kept return. All nine
runs with rework ultimately passed.

### Example runs

The [trajectories][traces] include every Router Replay inference request and
every parent and builder tool call and result for these six runs. They also
include excerpts from handoffs, parent replies, and test output, plus the
SWE-bench verdicts. Each JSONL line is one event. Group lines by `instance_id`,
`trial`, and `arm`. Time offsets are relative to delegation, IDs use local
aliases, and file paths are relative to the task repository. Tool records
retain names, descriptions, paths, and result metadata.

| Task (trial 2) | Builder | Parent requests | Builder requests | Tool calls (both roles) | SWE-bench |
| --- | --- | ---: | ---: | ---: | --- |
| Sphinx | [Sonnet][sphinx-sonnet] | 6 | 8 | 15 | Resolved |
| Sphinx | [Haiku][sphinx-haiku] | 7 | 6 | 11 | Resolved |
| Matplotlib | [Sonnet][matplotlib-sonnet] | 17 | 32 | 56 | Resolved |
| Matplotlib | [Haiku][matplotlib-haiku] | 10 | 66 | 78 | Resolved |
| Django | [Sonnet][django-sonnet] | 25 | 11 | 34 | Resolved |
| Django | [Haiku][django-haiku] | 8 | 10 | 16 | Unresolved |

#### Sphinx

Both builders edited autodoc's handling of metadata on module variables. The
Sonnet builder also edited a test fixture and added a regression test before
returning at 78 seconds. Haiku returned its source edit at 40 seconds. Both
parents inspected the returned changes and ran verification commands. The
judge accepted both submissions, and total time was 148 seconds on the Sonnet
arm and 102 seconds on the Haiku arm.

#### Matplotlib

The Sonnet builder handed back its per-artist text antialiasing changes at 276
seconds and flagged that mathtext still ignored the new setting. Its parent
edited `backend_agg.py`, a file the builder had touched, and ran the text and
mathtext test modules. The Haiku builder returned at 623 seconds after 66
model requests. Its tool results include six failed `Edit` calls. The parent
edited `text.py` and checked the modified files. Both runs passed
SWE-bench. Haiku took 738 seconds to Sonnet's 556 and cost an estimated $0.38
to Sonnet's $1.77 at the configured rates.

#### Django

Both builders edited `query.py` and added regression coverage for queryset
ordering. The Sonnet builder returned at 117 seconds. Its parent edited the
SQL compiler and revised the builder's query change before running more
checks. SWE-bench accepted the final submission. The Haiku builder returned at
89 seconds after its local test run reported 27 tests with two skipped. Its
parent reran the targeted tests and checked the baseline, then kept the
builder's change. SWE-bench recorded an SQL `ORDER BY` error. Trial 3 also
passed only in the Sonnet arm after a parent edit. Those two trials account
for the net score difference.

## Next steps

1. **Test a self-hosted builder.** Repeat the paired comparison proposed in
   [#5362][issue] with a hosted parent through the Router's Anthropic provider
   and a self-hosted builder in the treatment arm. Keep per-agent model
   pinning. Measure GPU time and utilization alongside parent API usage and
   report the combined cost per resolved task.
2. **Broaden the task set.** Add held-out tasks across repositories and task
   sizes. Run paired, repeated trials and agree on a success margin and
   sample-size target before running them. Add a separate set where the parent
   chooses whether to delegate. Record runs with no delegation and report
   the number and type of subagents when it does delegate.
3. **Score the handoff as well as the final submission.** Run the same judge
   on the code at handoff and on the parent’s final code. Track whether the
   parent kept the result, repaired a builder edit, or added changes elsewhere.
   Compare the paired success rates, rework rates, cost per resolved task, and
   tail latency before recommending a default route.

[issue]: https://github.com/vllm-project/semantic-router/issues/5362
[pricing]: https://platform.claude.com/docs/en/about-claude/pricing
[results]: agentic-comparison.json
[traces]: trajectory-examples.jsonl
[sphinx-sonnet]: trajectory-examples.jsonl#L1-L46
[sphinx-haiku]: trajectory-examples.jsonl#L47-L83
[matplotlib-sonnet]: trajectory-examples.jsonl#L84-L246
[matplotlib-haiku]: trajectory-examples.jsonl#L247-L480
[django-sonnet]: trajectory-examples.jsonl#L481-L586
[django-haiku]: trajectory-examples.jsonl#L587-L639
