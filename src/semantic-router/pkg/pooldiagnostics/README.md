# Model-pool diagnostics

The read-only `POST /api/v1/diagnostics/model-pools` endpoint explains a decision's
declared model pool. It requires management `config.read` permission and an active
configuration snapshot. It does not call a model, alter selection scores, remove
candidates, or change routing eligibility and fallbacks.

```json
{
  "recipe": "balanced",
  "decision": "general",
  "profile": {
    "id": "text-v1",
    "input_tokens": 1000,
    "output_tokens": 1000,
    "currency": "USD",
    "quality_index": "vllm-sr/intelligence@1.0.0",
    "domain_indices": ["vllm-sr/coding@1.0.0"],
    "required_capabilities": ["chat"]
  }
}
```

Use capability names actually declared by your models. A model with no established
support for the profile's required capabilities remains unknown. Capability
membership defines the comparison cohort; it does not assert live request
eligibility. This first implementation compares complete, available index results
with the same versioned index and selected benchmark profiles, including those
in nested indices. Partial coverage,
unresolved effort variants, and missing evidence remain explicit gaps.

Each row retains the pool position, configured model and catalog identity,
reasoning controls, overall quality evidence, reference price, domain evidence,
and role. `dominated_by` contains positions into the returned candidate list, so
two candidates using the same model at different efforts cannot be confused.
Roles are relative to measured comparable peers, not a claim about unmeasured
models. Equal quality and cost points do not dominate each other. Domain leaders
are evaluated independently of overall quality and price.

For the synthetic fixture in the tests, costs below are USD per 1,000 requests
at the reference mix, and quality values are on the fixture's declared scale:

| Candidate | Quality | Cost | Coding | Overall | Coding role |
| --- | ---: | ---: | ---: | --- | --- |
| balanced | .90 | 2 | .82 | frontier | not_specialist |
| balanced-alt | .90 | 2 | .82 | frontier | not_specialist |
| coding | .85 | 3 | .94 | dominated by positions 0 and 1 | not_specialist |
| compact | .80 | 1 | .94 | frontier | not_specialist |
| unpriced | .93 | missing | .97 | unknown | specialist |
| unscored | missing | 1.5 | missing | unknown | unknown |

Removing the unpriced coding leader's evaluation makes `coding` and `compact`
tied specialists. `coding` remains dominated overall. No routing penalties apply.

## Price and revision semantics

Reference cost is `(input_tokens * input_per_million + output_tokens *
output_per_million) / 1,000,000`, in the requested currency, per request. This is
an uncached model-wide token-rate estimate, not a measurement of actual billed
reasoning tokens or an effort-specific price quote. The response identifies
operator-configured versus catalog materialized rates. Missing pricing is not
free pricing: an explicitly configured zero rate is valid, whereas absent rates
leave overall role unknown. Different currencies are not converted.

Explicit effort requires evidence at that effort. An omitted effort follows the
existing preferred-evidence resolver, with the resolved effort included in the
index result. The loader’s default `use_reasoning: false` for non-native decisions
is accepted. LoRA or additional reasoning controls whose effect is not identified
by the evidence are reported as gaps rather than borrowing base-model results.

`config_version` and `config_hash` identify the single leased configuration
snapshot. `evidence_revision` is a SHA-256 digest of the resolved diagnostic inputs,
including evidence provenance and rates. It detects changes in materialized data;
it does not invent an upstream evaluation release or pricing version. Original
index IDs, component evaluation references, and provenance remain inspectable.

Reports are built only for explicit diagnostic calls, outside inference routing.
There is no mutable cache or per-inference computation. Requests are bounded to
512 candidates and 16 domain indices. Unknown scopes return 404, malformed
profiles return 400, and unavailable configuration snapshots return 503.

## Validation

From `src/semantic-router`:

```sh
go test -race ./pkg/pooldiagnostics
go test ./pkg/apiserver -run 'TestPoolDiagnostics|TestAPIRouteCatalog|TestOpenAPI'
go test ./pkg/pooldiagnostics -run '^$' -bench BenchmarkReport -benchmem
```

Fixtures cover ties, strict dominance, missing prices, missing/partial evidence,
reasoning variants, capability gaps, currencies, free pricing, permutation, and
read-only selection behavior with an already filtered pool and a sole eligible
candidate. API tests cover scope isolation, config revision identity, lease release,
management authentication, and strict request decoding. No GPU is needed.
