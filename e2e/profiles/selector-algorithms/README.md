# Selector algorithms E2E profile

This profile hosts deterministic deployed-path contracts for algorithms whose
runtime catalog kind is `selector`. Looper coverage remains in the
`looper` profile.

The first contract covers `static`. A keyword fixture selects a decision with
two ordered candidate models, then repeated requests prove that the runtime:

- matched the intended decision;
- executed the explicitly configured `static` selector;
- consistently selected the first candidate.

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
