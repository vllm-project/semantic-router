# Authorization and RBAC E2E profile

This profile verifies that the `authz` signal routes a validated identity to
its role's decision, and that a client cannot claim an identity by setting the
identity headers itself.

The Gateway runs, in order, before ExtProc:

```text
Lua filter: remove client-supplied x-authz-user-id, x-authz-user-groups,
            x-authz-team-id and x-authz-tenant-id
  -> jwt_authn: validate a bearer JWT, set x-authz-user-id from `sub`
     and x-authz-user-groups from `groups`
  -> Semantic Router ExtProc
```

A request without a token passes with no identity and routes to the default
model. A token that fails validation is rejected with 401.

## Test identities

At setup the profile generates an RSA key pair, renders its public JWKS into
[`gateway-resources/gwapi-resources.yaml`](gateway-resources/gwapi-resources.yaml)
(apply that file through the profile, not by hand), and signs one token per
identity:

| Token | `sub` | `groups` | Role |
|---|---|---|---|
| `admin` | alice | platform-admins | admin |
| `premium` | bob | premium-tier | premium_user |
| `free` | carol | free-tier | free_user |
| `unbound` | dave | guest-tier | none |

The tokens are stored in the `default/authz-rbac-test-tokens` Secret, so a run
that skips setup uses the tokens of the deployed gateway's key. The private
key never leaves the setup process and is not committed.

## Test cases

- `chat-completions-request` for the base inference path;
- `authz-header-spoofing`: spoofed identity headers without a token route to
  the default model;
- `authz-routing`: each token routes to its role's decision, a free-tier token
  wins over a spoofed `x-authz-user-groups: platform-admins`, and an unbound
  group matches no `authz` rule (asserted against a present `x-vsr-trace`).

## Run

```bash
make e2e-test E2E_PROFILE=authz-rbac
```

Rerun the tests against a deployed profile:

```bash
make e2e-test-only E2E_PROFILE=authz-rbac
```

Run one test while debugging the filter order:

```bash
make e2e-test-specific \
  E2E_PROFILE=authz-rbac \
  E2E_TESTS=authz-routing
```

Inspect the applied patch and gateway logs when an assertion fails:

```bash
kubectl get envoypatchpolicy ai-gateway-prepost-extproc-patch-policy \
  --namespace default -o yaml
kubectl logs --namespace envoy-gateway-system \
  -l gateway.envoyproxy.io/owning-gateway-name=semantic-router
```

## What it does not prove

The JWT issuer is a test issuer local to the profile. The profile does not
test a production identity provider, Authorino, or remote JWKS rotation.

Rate-limit enforcement is checked directly with post-authentication request
contexts in `src/semantic-router/pkg/extproc/processor_req_body_rate_limit_test.go`
and limiter cases in `src/semantic-router/pkg/ratelimit/ratelimit_test.go`.
This profile does not claim an authenticated rate-limit deployment test.
