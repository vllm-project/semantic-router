# Selector algorithms E2E profile

This profile hosts deterministic deployed-path contracts for algorithms whose
runtime catalog kind is `selector`. Looper coverage remains in the
`looper` profile.

The `static` decision lists two candidates in order. Repeated requests must
match that decision, report `static` in the trace, and select the first model.

The `random` decision requires two eligible models. A short prompt exceeds
the 8-token window of `random-tiny`, so either `random-medium` or
`random-large` may win. A longer prompt also exceeds the 512-token window
of `random-medium`. The router must return HTTP 400 with
`context_length_exceeded` even though `random-large` could serve it alone.

Run the profile from the repository root:

```bash
make e2e-test E2E_PROFILE=selector-algorithms
```

Future algorithm PRs should add their deterministic fixtures and testcase to
this profile, then update
`e2e/pkg/testcases/testdata/selector_algorithm_coverage.json`.
