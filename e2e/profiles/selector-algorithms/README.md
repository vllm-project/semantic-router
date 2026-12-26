# Selector algorithms E2E profile

This profile hosts deterministic deployed-path contracts for algorithms whose
runtime catalog kind is `selector`. Looper coverage remains in the
`looper` profile.

The `multi_factor` decisions use fixed operator ratings and token prices.
Quality favors `mf-premium`, while cost favors `mf-economy`. At $1 per million tokens,
only `mf-economy` meets the ceiling. Quality-only ranking must select it
and return HTTP 200 even with `on_no_candidates: fail`.

At $0.50 per million tokens, both models exceed the ceiling.
The default fallback must pick `mf-economy` despite its lower rating and
second position. With `on_no_candidates: fail`, the router must return
HTTP 503 with `no_eligible_model`.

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

Run the profile from the repository root:

```bash
make e2e-test E2E_PROFILE=selector-algorithms
```

Future algorithm PRs should add their deterministic fixtures and testcase to
this profile, then update
`e2e/pkg/testcases/testdata/selector_algorithm_coverage.json`.
