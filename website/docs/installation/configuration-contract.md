---
title: Configuration Contract
description: Discover, validate, and extend the canonical vLLM Semantic Router configuration without duplicating schemas.
---

# Configuration Contract

The Go configuration types and routing registries are the source of truth for
the canonical document. A checked-in JSON Schema is generated from that source
and consumed by the Router API, CLI, and Dashboard.

```text
Go config types + routing registries
                 │
                 ├── one checked-in JSON Schema + surface catalog
                 │      ├── embedded in Router builds
                 │      ├── staged into CLI and Dashboard builds
                 │      └── consumed directly by Website and Dashboard UI
                 │
                 └── Router semantic validators
                        └── validate API used before apply
```

This division is intentional:

- the generated schema owns field names, shapes, descriptions, and the
  supported signal, projection, algorithm, and plugin inventories;
- Router validators own cross-field constraints, references, security rules,
  filesystem checks, defaults, and runtime feasibility;
- the Dashboard may add labels or specialized controls, but it merges them
  onto generated fields instead of maintaining another schema;
- the API and runtime accept only canonical field names; schema consumers do
  not maintain aliases or alternate payloads.

## Discover the contract

Start with the compact section and routing-surface index bundled with the CLI:

```bash
vllm-sr config schema
```

Follow only the field directory needed by the current task:

```bash
vllm-sr config schema --section global.router.learning
vllm-sr config schema --section global.router.learning --expanded
vllm-sr config schema --surface signal:keyword
vllm-sr config schema --surface algorithm:multi_factor
vllm-sr config schema --full
```

Query the exact contract exposed by a running Router:

```bash
vllm-sr config schema \
  --endpoint http://localhost:8080
```

`--endpoint` works with every progressive option. The Router endpoint is
`GET /api/v1/config/schema`: omitting `view` returns the compact index; use
`view=section&path=...` for a compact field directory, add `expanded=true` for
that section's self-contained schema, use
`view=surface&kind=...&name=...` for one registered routing surface, and use
`view=full` for the complete JSON Schema.

Where each view of the schema comes from:

| View | Schema |
| --- | --- |
| Dashboard, `GET /api/router/config/schema` | The deployed Router's contract, proxied. If that Router endpoint is unavailable, the schema embedded in the Dashboard build, marked `X-Vllm-Sr-Schema-Source: bundled`. |
| Dashboard, **Settings → Schema reference** | Shows which of the two it uses, and warns when the deployed and bundled contracts differ. |
| Website, [Configuration Schema Reference](../api/configuration-schema.mdx) | The current documentation release, not any deployment. |

An Agent does not need the Dashboard. Query `GET /api/v1` on the Router for the
compact endpoint inventory, then request one operation with
`GET /openapi.json?path=...&method=...`; use `GET /openapi.json` only when the
complete API document is needed. The **Router API reference** link in the
Dashboard's help menu is a human-facing proxy to that same runtime document.

Every representation has its own `ETag`; use `If-None-Match` when an agent or
editor caches it.

The standard JSON Schema describes the complete canonical document. Its
`x-vllm-sr` section adds routing-specific discovery metadata:

- `signals`: discriminator, YAML collection, runtime observation key,
  decision-reference capability and qualification, and item schema;
- `algorithms`: discriminator, support tier, execution mode, and payload schema;
- `plugins`: discriminator, description, and configuration schema;
- `projections` and `projection_input_types`: supported derived-routing surfaces;
- `global_sections`: canonical global paths used to build management surfaces;
- `schema_endpoint` and `validation.endpoint`: discovery and semantic-validation paths.

## Validate in two stages

JSON Schema validation catches structural errors early. Before applying a
configuration, send the authored YAML to `POST /api/v1/config/validate`:

```json
{
  "yaml": "version: v0.5\nrecipes:\n  - name: default\nglobal: {}\n"
}
```

The Router returns normalized, redacted YAML when the document is valid. It
does not mutate the active configuration. Schema validation alone is not an
apply-time guarantee because it cannot prove references, deployment
connectivity, local assets, or cross-field policy.

Validation has three owners. The generated schema owns document structure;
the Go Router owns routing semantics; CLI or Dashboard deployment code owns
environment-specific checks such as filesystem access and process launch.

Consumer-side checks are allowed only at a boundary they own:

- CLI offline preflight may reproduce a Router diagnostic when the Router is
  not running, but it must derive fields and discriminator values from the
  generated contract. The Router remains authoritative at startup and apply.
- Dashboard forms may check incomplete interaction state before save, but the
  management backend and Router validation decide whether the resulting
  document is valid.
- Migration code may recognize retired names solely to produce canonical
  configuration; those aliases are not accepted steady-state fields.

Do not add consumer field allowlists, copies of signal/algorithm/plugin
inventories, or a consumer-only semantic rule. A rule that determines whether
the Router can run belongs in Go first.

### Startup and Kubernetes reconciliation

The Router checks static global settings during every config load, including
when `global.router.config_source` is `kubernetes`. Invalid cache, memory,
embedding, classifier backend, learning, tool-filtering, and admission settings
fail startup before runtime resources are created.

When the routing graph is validated depends on the source:

- **File-based configuration** validates the complete routing graph at load
  time.
- **Kubernetes** defers routing contracts until `IntelligentPool` and
  `IntelligentRoute` have been merged. Reconciliation then rechecks global
  settings, and validates routing references, recipe compatibility and signal
  rules, before activating the candidate. An invalid candidate reports
  `ValidationFailed` on the CRDs and leaves the active configuration in place.

Either way, deployment definitions are static, and routing and recipe bindings
are compiled only at the complete-config stage. That's where each recipe's
signal rules are checked against the deployments they resolve to (question
types, span capability, input modalities).

Validator registration and stage selection live together in
`src/semantic-router/pkg/config/validator_dispatch.go`. Register a new global
validator there so both startup and reconciliation execute it; only checks
that require CRD routing state belong in the deferred routing groups. Keep
each rule's implementation in its configuration family's validator.

## Agent authoring loop

An automation or deployment agent should:

1. fetch the running Router schema index, falling back to its bundled CLI index;
2. fetch only the relevant section and surface schemas while authoring;
3. use `schema_id`, `contract_version`, and `ETag` as the contract identity;
4. construct the smallest canonical document from schema fields and routing
   surface references;
5. omit the bootstrap-only `setup` block and call the semantic validation endpoint;
6. plan the mutation; apply a hot-reloadable change with the returned
   `current_etag` in `If-Match`. A change the running Router can't take returns
   `RESTART_REQUIRED`: in standalone mode, a new or removed listener or a
   listener's new `address`, `port`, `timeout` or `tls` paths (its `api_keys`,
   `apis` and `identity` reload in place); with
   `--gateway extproc`, a listener or provider topology change. On local Docker,
   include the change in the full source configuration, even if you started
   with a merge patch. Run `vllm-sr config apply --mode replace --config <file>`
   to stage it for the next `vllm-sr serve` (or, after approval, run the explicit
   `vllm-sr serve --config <candidate> --replace-active-config`); elsewhere,
   use the deployment workflow;
7. poll `activation_status` and probe the data plane before keeping the
   change.

Agents should never infer a field from an example or send unknown keys when a
schema for the target Router is available.

## Add or change a field

To add or change a steady-state field:

1. Update its Go type, YAML tag and source comment.
2. Add `jsonschema:"required"` only when presence is structurally mandatory;
   defaults and cross-field requirements stay in semantic validation.
3. For a discriminated routing surface, update the matching Go registry as
   well. Registry coverage is checked against the reflected Go fields, so
   generation fails if a signal, projection or algorithm payload is added on
   only one side.

Keep semantic validation in the Router and platform validation beside the
deployment code that owns it. Dashboard presentation metadata may improve a
generated control, but an uncurated new field or global section must still be
editable through the generic schema renderer. Then regenerate and run the
contract checks:

```bash
make config-schema-generate
make config-schema-check
make check
```

- **One schema.** The repository tracks exactly one full schema, at
  `src/semantic-router/pkg/configschema/router-config-v0.5.schema.json`. The
  generator also emits a small TypeScript import and typing adapter, but no
  second JSON copy.
- **Packaging** stages the canonical artifact into wheels and container images,
  without writing generated files back into the worktree.
- **CI** fails when the canonical artifact or the adapter is stale.

`setup.mode` is bootstrap-only Dashboard control-plane metadata, so it is not
published by the Router schema. The Dashboard removes it at activation; active
Router documents and calls to `/api/v1/config/validate` must not include it.
