# Selector algorithms E2E profile

This profile hosts deterministic deployed-path contracts for algorithms whose
runtime catalog kind is `selector`. Looper coverage remains in the
`looper` profile.

The `static` decision lists two candidates in order. Repeated requests must
match that decision, report `static` in the trace, and select the first model.

The random selector uses the same three models at each entrypoint. Each
prompt runs twice to check how many models fit its context requirements.

| Prompt | Eligible models | Minimum | Expected result |
| --- | --- | --- | --- |
| Short | `random-medium`, `random-large` | 2 | Either model wins |
| Short | Same two | 3 | HTTP 400 |
| Long | `random-large` | 1 | `random-large` wins |
| Long | Same one | 2 | HTTP 400 |

Both rejections must come from the router with `context_length_exceeded`.
The short prompt exceeds the 8-token window of `random-tiny`. The long
prompt also exceeds the 512-token window of `random-medium`.

The `systemone` decision matches a keyword so only the selector calls
System One. Each attempt uses a unique prompt prefix to avoid cached answers.
For each request the test checks that the deployment records one new call
with the expected outcome and the mock logs the corresponding HTTP status.
The mock returns HTTP 200 and picks the second candidate (`so-math`) for the
first request, then returns HTTP 503 for the second. Both requests must match
the same decision and report `systemone` in the trace. Only the second
should fall back to `so-general`, the first candidate, and increment the
`selector_invocation_failed` counter.

Run the profile from the repository root:

```bash
make e2e-test E2E_PROFILE=selector-algorithms
```

Future algorithm PRs should add their deterministic fixtures and testcase to
this profile, then update
`e2e/pkg/testcases/testdata/selector_algorithm_coverage.json`.
