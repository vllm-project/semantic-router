package headers

import (
	"slices"
	"strings"
)

// Direction is the set of hops a header travels on, relative to the Router.
type Direction uint8

const (
	// FromClient headers arrive on a client's request, from the client or
	// from the gateway and authenticator in front of the Router.
	FromClient Direction = 1 << iota
	// ToClient headers are on the Router's response to a client.
	ToClient
	// ToProvider headers are on a request the Router sends to a provider.
	ToProvider
	// FromProvider headers arrive on a provider's response to the Router.
	FromProvider
)

var directionLabels = []struct {
	direction Direction
	label     string
}{
	{FromClient, "request"},
	{ToClient, "response"},
	{ToProvider, "provider request"},
	{FromProvider, "provider response"},
}

// String names the hops, such as "request, provider request".
func (d Direction) String() string { return strings.Join(d.Labels(), ", ") }

// Labels names the hops in order, such as ["request", "provider request"].
func (d Direction) Labels() []string {
	labels := make([]string, 0, len(directionLabels))
	for _, entry := range directionLabels {
		if d&entry.direction != 0 {
			labels = append(labels, entry.label)
		}
	}
	return labels
}

// Surface says who may see a header.
type Surface string

const (
	// SurfacePublic headers ride on the default response.
	SurfacePublic Surface = "public"
	// SurfaceDebug headers ride on a response only when the caller is
	// allowed the debug headers.
	SurfaceDebug Surface = "debug"
	// SurfaceControl headers are sent by clients to steer or identify a
	// request.
	SurfaceControl Surface = "control"
	// SurfaceInternal headers pass between the Router, the gateway and
	// authenticator in front of it, and providers. They are not part of the
	// client contract, and no response the Router writes carries them.
	SurfaceInternal Surface = "internal"
)

// Sensitivity says what a header's value reveals.
type Sensitivity string

const (
	SensitivityNone Sensitivity = "none"
	// SensitivityIdentity values name an authenticated caller.
	SensitivityIdentity Sensitivity = "identity"
	// SensitivitySecret values are credentials.
	SensitivitySecret Sensitivity = "secret"
)

// Header records one header of the Router's contract.
type Header struct {
	// Name is the lowercase field name.
	Name        string
	Direction   Direction
	Surface     Surface
	Sensitivity Sensitivity
	// Owner is the feature that reads or writes the header.
	Owner string
	// Version is the release the header first shipped in, such as "v0.3".
	Version string
	// Doc says what the header carries, in one sentence.
	Doc string
}

// Registry lists every header the Router reads or writes: each x- header and
// each provider credential header. Standard HTTP fields the Router handles
// only as HTTP, such as content-type or retry-after, and pseudo-headers are
// not part of its contract.
func Registry() []Header { return slices.Clone(registry) }

// Lookup returns the registered header named name, in any letter case.
func Lookup(name string) (Header, bool) {
	header, ok := registryByName[strings.ToLower(strings.TrimSpace(name))]
	return header, ok
}

// KeptFromProviders are the headers a client request may carry that no
// provider receives: every registered header that arrives from clients and is
// not registered to reach providers. The ingress controls are left out: the
// native gateway's edge drops them before routing, and Envoy owns them behind
// an Envoy gateway. Both gateway modes remove these headers from every
// provider-bound request.
func KeptFromProviders() []string {
	var names []string
	for _, header := range registry {
		if header.Direction&FromClient != 0 && header.Direction&ToProvider == 0 && header.Owner != "ingress" {
			names = append(names, header.Name)
		}
	}
	return names
}

// ProviderCredentials are the credential headers a provider request carries
// only as the Router sets them from the upstream's auth. A client's copy of
// each is removed before the Router dispatches to a provider it configures.
func ProviderCredentials() []string {
	var names []string
	for _, header := range registry {
		if header.Owner == "credentials" {
			names = append(names, header.Name)
		}
	}
	return names
}

// DroppedFromClients are the Router's own headers no client may supply:
// every registered x-vsr- header that is not a control header, the route
// key, the internal authentication and the KV hints among them. The Router
// never believes a client's value of one, and removes it from the
// provider-bound request before it sets its own. The authenticator's outputs
// are left out: its delegated credential is trusted like the identity headers,
// whose client copies the gateway in front strips.
func DroppedFromClients() []string {
	var names []string
	for _, header := range registry {
		if strings.HasPrefix(header.Name, VSRPrefix) && header.Surface != SurfaceControl && header.Owner != "authz" {
			names = append(names, header.Name)
		}
	}
	return names
}

// RouterOwned reports whether the Router or Envoy owns a header, which a
// decision's header_mutation therefore may not write: every header in the
// x-vsr- and x-envoy- namespaces, and every internal or secret header the
// registry records, the route key and the provider credentials among them.
func RouterOwned(name string) bool {
	normalized := strings.ToLower(strings.TrimSpace(name))
	if strings.HasPrefix(normalized, VSRPrefix) || strings.HasPrefix(normalized, EnvoyPrefix) {
		return true
	}
	header, ok := registryByName[normalized]
	return ok && (header.Surface == SurfaceInternal || header.Sensitivity != SensitivityNone)
}

var registryByName = func() map[string]Header {
	byName := make(map[string]Header, len(registry))
	for _, header := range registry {
		byName[header.Name] = header
	}
	return byName
}()

var registry = []Header{
	// The response contract.
	{VSRSchemaVersion, ToClient, SurfacePublic, SensitivityNone, "response_contract", "v0.4", "Response-header contract revision; currently `3`."},
	{VSRResponsePath, ToClient, SurfacePublic, SensitivityNone, "response_contract", "v0.4", "How the response was produced: `upstream`, `cache`, `fast_response`, `looper`, `blocked`, `rate_limited`, `error`, `fallback` or `search_unavailable`, a call made for a hosted web search that no model it may reach runs, answered with the search's failure."},
	{VSRConfigVersion, ToClient, SurfacePublic, SensitivityNone, "config", "v0.5", "Version of the configuration snapshot that served the request."},
	{VSRConfigTag, ToClient, SurfacePublic, SensitivityNone, "config", "v0.5", "Operator-chosen tag of the document that served (the config's top-level `tag`); omitted when the document sets none."},
	{VSRConfigHash, ToClient, SurfacePublic, SensitivityNone, "config", "v0.4", "SHA-256 of the active runtime document, on routing previews and `GET /api/v1/config`."},
	{VSRWarnings, ToClient, SurfacePublic, SensitivityNone, "response_contract", "v0.5", "Warnings about the response, as an RFC 8941 list: `scan_partial` when a request-stage guard rule read only part of a long input, `guard_overloaded` on the retryable error answered instead of a refusal or a forward that rules unread on an overloaded decision runtime decide, the codes of the `response_guard` rules that annotated the answer, a `passed_over` member for each candidate passed over for one that runs the hosted tool the request is made for, with its `model`, `field` and `reason`, a `search_unavailable` member with its `reason` when no model runs the web search the request is made for, a `signal_failed` member when one or more routing signals failed or timed out at runtime during classification (per-signal details stay in the replay record), a `fallback` member for each model that failed before the fallback candidate that answered, or, when none answered, for each model that failed, with its `model` and HTTP `status`, and one for each candidate the chain passed over, with its `model` and the reason it was `skipped`, such as `circuit_open`, then each `protocol` translation loss with its `action`, `reason` and `field`, and last a `protocol` member for a refused protection release, which `llm_translation_lossy_total` does not count."},

	// Final routing facts.
	{VSRSelectedRecipe, ToClient, SurfacePublic, SensitivityNone, "routing", "v0.4", "Recipe the effective entrypoint selected; omitted for concrete backend models."},
	{VSRSelectedDecision, ToClient, SurfacePublic, SensitivityNone, "routing", "v0.1", "Decision the decision engine selected; omitted when no decision matched."},
	{VSRSelectedModel, ToClient, SurfacePublic, SensitivityNone, "routing", "v0.1", "Model alias the Router selected."},
	{VSRSelectedReasoningEffort, ToClient, SurfacePublic, SensitivityNone, "routing", "v0.5", "Reasoning effort the request was sent to the selected model with, such as `high`: the decision's after `reasoning_effort_policy` and the model's accepted levels, or the client's where it passes through; omitted when the request carries none, as with reasoning off."},
	{VSRLadderMove, ToClient, SurfacePublic, SensitivityNone, "router_learning", "v0.5", "What the request did along its decision's ladder of (model, effort) steps, under Router Learning protection: `effort_up` or `effort_down` (the same model at the next effort), `model_up` or `model_down` (another model), `keep` (the held model at the held effort), `end` (a move that could go no further kept the held step), `hold` (a tool turn, or a turn the agent's harness wrote, held on its instruction's step), `handoff` (a tool turn that gave its loop to the decision's handoff model), `return` (one that gave it back) or `fresh` (a fresh choice of the decision that matched)."},
	{VSRTurnKind, ToClient, SurfacePublic, SensitivityNone, "router_learning", "v0.5", "What the request's newest user turn is: `instruction` (the user's own words), `tool` (tool results, which continue a tool loop), or a turn the agent's harness wrote: `agent_message` (another agent's message, such as a subagent's report), `command` (the echo of a command the user ran locally), `context` (reminders, hook output, notifications or environment context) or `interrupt` (an interrupt marker alone). Under Router Learning protection with `hold_decision_on_tool_turns`, a turn the harness wrote is held on its instruction's step, as a tool turn is."},
	{VSRFinishReason, ToClient, SurfacePublic, SensitivityNone, "routing", "v0.5", "A provider's refusal to answer (Anthropic's `stop_reason: refusal`, an OpenAI `content_filter` stop or a refusal in place of the answer): `refusal` when the client's answer is the refusal, `refusal_retried` when, under `on_refusal: switch_vendor`, the decision's candidate from another vendor answered in its place. Sent when the Router knows it before the response starts: on a buffered answer, on a stream refused before any of its answer, and on one a `response_guard` held and let through; Router Replay records every refusal. Absent from every other answer."},
	{VSRReasoningTokens, ToClient, SurfacePublic, SensitivityNone, "cost", "v0.5", "How many of the output tokens went to reasoning, as the provider's usage reported them (`completion_tokens_details.reasoning_tokens`, `output_tokens_details.reasoning_tokens` or `thinking_tokens`); buffered responses only, omitted when the usage reports none."},
	{RouterReplayID, ToClient, SurfacePublic, SensitivityNone, "router_replay", "v0.2", "Router Replay record id, when the record was persisted."},
	{VSRCost, ToClient, SurfacePublic, SensitivityNone, "cost", "v0.4", "The provider's own charge for the call when its usage reports one (`total_cost`), else the usage priced with the served model's configured pricing; buffered responses and Looper answers only. A Looper answer's cost is the sum of its calls, when every one has a price."},
	{VSRCostCurrency, ToClient, SurfacePublic, SensitivityNone, "cost", "v0.4", "Currency of `x-vsr-cost`, from `pricing.currency` (USD when unset); a billed cost is read in that currency."},
	{VSRCostSource, ToClient, SurfacePublic, SensitivityNone, "cost", "v0.5", "Where `x-vsr-cost` came from: `billed`, the provider's charge its usage reported, or `priced`, the usage at the model's pricing. Not sent on a Looper answer, whose calls may differ."},
	{VSRBudgetRemaining, ToClient, SurfacePublic, SensitivityNone, "cost", "v0.5", "What the tightest spend budget of the request has left, in `global.services.budgets.currency`, on every reply to a request a budget covers: after the call's actual cost on a buffered response and a Looper answer, after a failed call's reservation ends, and after its reservation on a stream and on a `budget_exceeded` refusal."},
	{VSRBudgetScope, ToClient, SurfacePublic, SensitivityNone, "cost", "v0.5", "The spend budget `x-vsr-budget-remaining` reports: `run`, or `user/<rule name>`."},
	{XShouldRetry, ToClient, SurfacePublic, SensitivityNone, "cost", "v0.5", "On a spend budget refusal, whether a retry may succeed: `false` on `budget_unpriced` and on a `budget_exceeded` no retry before the budget's window starts again can clear, `true` on one only calls in flight cause. OpenAI and Anthropic SDKs, Claude Code and Pi follow it."},
	{XCodexPromoMessage, ToClient, SurfacePublic, SensitivityNone, "cost", "v0.5", "The message of an out-of-budget refusal on the Responses API, which Codex shows with the usage limit error it ends the turn on."},
	{AnthropicOverageDisabledReason, ToClient, SurfacePublic, SensitivityNone, "cost", "v0.5", "`budget_exceeded` on an out-of-budget refusal on the Messages API, as Anthropic marks a spend limit refusal: Claude Code on a Claude login or a gateway login then shows the message as it is, rather than as a temporary limit that is not the user's."},
	{RateLimitLimit, ToClient, SurfacePublic, SensitivityNone, "rate_limit", "v0.2", "Limit of the rate-limit window that rejected the request."},
	{RateLimitRemaining, ToClient, SurfacePublic, SensitivityNone, "rate_limit", "v0.2", "Requests or tokens left in that window. A local token window reports `0` when usage reaches or exceeds its limit."},
	{RateLimitReset, ToClient, SurfacePublic, SensitivityNone, "rate_limit", "v0.2", "Unix time the window resets at."},
	{RequestID, FromClient | ToClient | ToProvider, SurfacePublic, SensitivityNone, "observability", "v0.1", "Request correlation id, forwarded to providers; the native gateway adds one when absent, and the management API echoes it."},
	{XContentTypeOptions, ToClient, SurfacePublic, SensitivityNone, "router_replay", "v0.4", "`nosniff` on Router Replay management responses."},
	{EnvoyUpstreamServiceTime, ToClient, SurfacePublic, SensitivityNone, "gateway_parity", "v0.5", "Envoy's upstream time on responses in Envoy mode; gateway-parity checks ignore its value."},
	{EnvoyOverloaded, ToClient, SurfacePublic, SensitivityNone, "upstream", "v0.5", "`true` on the 503 a full circuit breaker returns, as Envoy sets it."},

	// The routing details.
	{VSRTrace, ToClient, SurfaceDebug, SensitivityNone, "debug_headers", "v0.5", "Routing details as an RFC 8941 dictionary of at most 4 KB, for a caller `global.router.headers.debug` allows."},

	// Client controls.
	{VSRSessionID, FromClient, SurfaceControl, SensitivityNone, "session", "v0.5", "Session id the client pins; without it the Router reads the headers `global.router.headers.session_id_headers` names, in order."},
	{XSessionID, FromClient | ToProvider, SurfaceControl, SensitivityNone, "session", "v0.3", "Client session id `session_id_headers` accepts by default, which OpenCode sends on every call; providers receive it."},
	{XClaudeCodeSessionID, FromClient | ToProvider, SurfaceControl, SensitivityNone, "session", "v0.3", "Conversation id Claude Code sends, which `session_id_headers` accepts by default after `x-session-id`; providers receive it."},
	{XLiteLLMSessionID, FromClient | ToProvider, SurfaceControl, SensitivityNone, "session", "v0.5", "Conversation id LiteLLM-compatible clients send, which `session_id_headers` accepts by default after `x-claude-code-session-id`; providers receive it."},
	{XClaudeCodeAgentID, FromClient | ToProvider, SurfaceControl, SensitivityNone, "router_learning", "v0.5", "Subagent id Claude Code sends on a subagent's calls, which protection and Router Replay read as the agent when `identity.headers.agent` is unset; providers receive it."},
	{XClaudeCodeAgentType, FromClient | ToProvider, SurfaceControl, SensitivityNone, "routing", "v0.5", "Subagent type Claude Code sends on a subagent's own turns when `CLAUDE_CODE_GATEWAY_HINT_HEADERS` is set: a built-in agent's name such as `Explore`, `Plan` or `general-purpose`, or `custom`, `teammate` or `fork`; `agent` signal rules match it as a type, and providers receive it."},
	{XClaudeCodeRequestClass, FromClient | ToProvider, SurfaceControl, SensitivityNone, "routing", "v0.5", "Class Claude Code gives every request when `CLAUDE_CODE_GATEWAY_HINT_HEADERS` is set: `main`, `subagent`, `workflow`, `compaction` or `auxiliary`; `agent` signal rules match it as a request class, protection holds a request of any class but `main`, `subagent` and `workflow` under a key of its class beside its agent's, Router Replay reads an `auxiliary` call asking for a JSON object of one `title` field as the session's title request and names its run with the answer, and providers receive it."},
	{CodexSessionID, FromClient | ToProvider, SurfaceControl, SensitivityNone, "router_learning", "v0.5", "Session id Codex sends on every call, which protection and Router Replay read when `identity.headers.session` is unset and the request pins no session; providers receive it."},
	{CodexThreadID, FromClient | ToProvider, SurfaceControl, SensitivityNone, "router_learning", "v0.5", "Thread id Codex sends on every call, which protection and Router Replay read as the agent when `identity.headers.agent` is unset, except on a root thread, where it equals `session-id`, and protection reads as the conversation under `scope: conversation` when the request carries no conversation header; providers receive it."},
	{XOpenAISubagent, FromClient | ToProvider, SurfaceControl, SensitivityNone, "routing", "v0.5", "Kind of child thread Codex sends a request for, `collab_spawn` for a `spawn_agent` child whatever its role and `review` for a review child, which `agent` signal rules match as a type and Router Replay records with the agent; providers receive it."},
	{XCodexTurnMetadata, FromClient | ToProvider, SurfaceControl, SensitivityNone, "router_replay", "v0.5", "Turn metadata Codex sends with each call, its session, thread and turn ids, also in a Responses request's `client_metadata`; Router Replay records each request's thread and turn from it and files an approval review under the session it judged, protection reads its session and thread when `identity.headers` names none and no header carries them, and providers receive it."},
	{XCodexParentThreadID, FromClient | ToProvider, SurfaceControl, SensitivityNone, "router_replay", "v0.5", "Thread that spawned a Codex subagent's thread, which Router Replay records as the agent's parent in its run unless it is the root thread; providers receive it."},
	{XParentSessionID, FromClient | ToProvider, SurfaceControl, SensitivityNone, "router_learning", "v0.5", "Session that spawned an OpenCode subagent's session, which OpenCode sends on every call of the child; the Router reads `x-opencode-parent-session-id` first when OpenCode 1.18.34+ or 2.0.21+ sends it. With `identity.headers` unset and no `x-vsr-session-id`, protection and Router Replay key the call by that session and the child as its agent, and the `agent` signal reads it as a subagent's; providers receive it."},
	{XOpenCodeSessionID, FromClient | ToProvider, SurfaceControl, SensitivityNone, "router_learning", "v0.5", "Session an OpenCode 1.18.34+ or 2.0.21+ call belongs to, a subagent's own child session. The Router reads it before `x-session-id` for a call whose User-Agent names OpenCode. OpenCode 2.0.19 and later send in `x-session-id` the session they share a prompt cache with: the parent for a subagent, the source for a fork. 2.0.19 and 2.0.20 send no `x-opencode-session-id`, so their subagents read as the main agent. Providers receive it."},
	{XOpenCodeParentSessionID, FromClient | ToProvider, SurfaceControl, SensitivityNone, "router_learning", "v0.5", "Session that spawned an OpenCode 1.18.34+ or 2.0.21+ subagent's session, sent on the child's calls only; the Router reads it before `x-parent-session-id` for a call whose User-Agent names OpenCode; providers receive it."},
	{XClientSessionID, FromClient | ToProvider, SurfaceControl, SensitivityNone, "router_learning", "v0.5", "Session id Copilot CLI sends on every call, which protection and Router Replay read for Copilot CLI when `identity.headers.session` is unset and the request pins no session; providers receive it."},
	{XInteractionType, FromClient | ToProvider, SurfaceControl, SensitivityNone, "routing", "v0.5", "Kind of call Copilot CLI sends: `conversation-subagent` puts the call under the one agent its subagents share and `conversation-compaction` makes it the `compaction` request class; providers receive it."},
	{XAgentID, FromClient | ToProvider, SurfaceControl, SensitivityNone, "router_learning", "v0.5", "Chat id Cursor CLI sends on every call, its subagents' included, which protection and Router Replay read as the session for Cursor CLI when `identity.headers.session` is unset and the request pins no session; providers receive it."},
	{XConversationID, FromClient | ToProvider, SurfaceControl, SensitivityNone, "router_learning", "v0.4", "Client conversation id; Router Learning `scope: conversation` protects it, and providers receive it."},
	{VSRMemory, FromClient, SurfaceControl, SensitivityNone, "memory", "v0.5", "`off` keeps Router-managed memory out of the request."},
	{VSRSkipProcessing, FromClient, SurfaceControl, SensitivityNone, "skip_processing", "v0.3", "`true` opts the request out of Router processing when `global.router.skip_processing.enabled` is set."},
	{VSRDebug, FromClient, SurfaceControl, SensitivityNone, "debug_headers", "v0.4", "`true` asks for `x-vsr-trace` on the response; honored only for a caller `global.router.headers.debug` allows."},
	{VSREarlyHints, FromClient, SurfaceControl, SensitivityNone, "routing", "v0.5", "Any non-empty value asks the native gateway for a `103 Early Hints` response once the request is routed, before the provider call: the selected recipe, decision and model, and `x-vsr-trace` for a caller `global.router.headers.debug` allows. Behind Envoy it changes nothing."},
	{VSRCacheControl, FromClient, SurfaceControl, SensitivityNone, "response_cache", "v0.4", "Response-cache directives for the request, when the plugin's `request_controls` allow them."},
	{VSRProbe, FromClient, SurfaceControl, SensitivityNone, "router_replay", "v0.5", "Any value marks a check request, such as those `vllm-sr connect --check` sends: Router Replay records it with `request_kind: probe` and leaves a session of only such requests out of the runs list."},
	{VSRCompressionControl, FromClient, SurfaceControl, SensitivityNone, "context", "v0.4", "Context-compression directives for the request, when the plugin's `request_controls` allow them."},
	{VSRProtectionRelease, FromClient, SurfaceControl, SensitivityNone, "router_learning", "v0.5", "`true` or `1` (case-insensitive) asks router-learning protection for a fresh decision on the request's protection key; other values are ignored, and the Router removes the header whatever its value. `global.router.learning.protection.release.header` can rename it."},
	{VSRBenchExpectedConfigHash, FromClient, SurfaceControl, SensitivityNone, "benchmark", "v0.5", "Configuration hash an evaluation request requires; another active configuration fails it with 412."},
	{VSRBenchMaxInferenceCalls, FromClient, SurfaceControl, SensitivityNone, "benchmark", "v0.5", "Provider-call limit of an evaluation request; only `1` is supported."},

	// Routing and transport internals.
	{VSRRouteModel, FromClient | ToProvider, SurfaceInternal, SensitivityNone, "routing", "v0.5", "Route key: the model whose route the gateway sends the provider request on; the Router drops a client's value and sets its own."},
	{VSRListener, FromClient, SurfaceInternal, SensitivityNone, "routing", "v0.5", "Listener an Envoy gateway received the request on; the generated Envoy listener sets it ahead of ext_proc, replacing a client's value, and the Router applies that listener's `apis`. The standalone gateway ignores it."},
	{VSRUpstreamHost, FromProvider, SurfaceInternal, SensitivityNone, "kv_transfer", "v0.5", "Endpoint Envoy reports on the provider response for KV registry writes; removed before the client."},
	{VSRKVSourcePod, ToProvider, SurfaceInternal, SensitivityNone, "kv_transfer", "v0.4", "Address of the pod that holds the source model's KV cache."},
	{VSRKVCacheID, ToProvider, SurfaceInternal, SensitivityNone, "kv_transfer", "v0.4", "Opaque id of the source KV block."},
	{VSRKVMapperID, ToProvider, SurfaceInternal, SensitivityNone, "kv_transfer", "v0.4", "Mapper artifact for the source and target model pair."},
	{VSRSystemOneBackend, FromClient | ToProvider, SurfaceInternal, SensitivityNone, "systemone", "v0.5", "Marks a System One request one Router forwards to another, which refuses to forward it again."},
	{VSROutcomeSource, FromClient, SurfaceInternal, SensitivityNone, "router_learning", "v0.4", "Outcome provenance a trusted control plane attests to the management API."},
	{XForwardedFor, FromClient | ToProvider, SurfaceInternal, SensitivityNone, "native_gateway", "v0.5", "Client address chain; the native gateway's access log records it, and providers receive it."},
	{XForwardedProto, FromClient | ToProvider, SurfaceInternal, SensitivityNone, "native_gateway", "v0.5", "Scheme of the client connection; the native gateway sets it when absent, as Envoy does."},
	{EnvoyUpstreamRqTimeoutMs, FromClient | ToProvider, SurfaceInternal, SensitivityNone, "reliability", "v0.5", "Route timeout the Router sets from the decision's `reliability` block."},
	{EnvoyUpstreamRqPerTryTimeoutMs, FromClient | ToProvider, SurfaceInternal, SensitivityNone, "reliability", "v0.5", "Per-try timeout the Router sets from the decision's `reliability` block."},
	{EnvoyMaxRetries, FromClient | ToProvider, SurfaceInternal, SensitivityNone, "reliability", "v0.4", "Retry count the Router sets from the decision's `reliability` block, and `0` on evaluation requests."},
	{EnvoyRetryOn, FromClient | ToProvider, SurfaceInternal, SensitivityNone, "reliability", "v0.5", "Retry conditions the Router sets from the decision's `reliability` block."},
	{EnvoyRetriableStatusCodes, FromClient | ToProvider, SurfaceInternal, SensitivityNone, "reliability", "v0.5", "Retriable status codes the Router sets from the decision's `reliability` block."},
	{EnvoyHedgeOnPerTryTimeout, FromClient | ToProvider, SurfaceInternal, SensitivityNone, "benchmark", "v0.4", "`false` on evaluation requests, so a per-try timeout never hedges."},
	{EnvoyInternal, FromClient, SurfaceInternal, SensitivityNone, "ingress", "v0.5", "Envoy's internal-request marker; the edge drops it from client requests."},
	{EnvoyRetriableHeaderNames, FromClient, SurfaceInternal, SensitivityNone, "ingress", "v0.5", "Envoy retry control; the edge drops it from client requests."},
	{EnvoyRetryGRPCOn, FromClient, SurfaceInternal, SensitivityNone, "ingress", "v0.5", "Envoy retry control; the edge drops it from client requests."},
	{EnvoyUpstreamAltStatName, FromClient, SurfaceInternal, SensitivityNone, "ingress", "v0.5", "Envoy stats control; the edge drops it from client requests."},
	{EnvoyUpstreamRqTimeoutAltResponse, FromClient, SurfaceInternal, SensitivityNone, "ingress", "v0.5", "Envoy timeout control; the edge drops it from client requests."},
	{EnvoyExpectedRqTimeoutMs, FromClient, SurfaceInternal, SensitivityNone, "ingress", "v0.5", "Envoy timeout control; the edge drops it from client requests."},
	{EnvoyForceTrace, FromClient, SurfaceInternal, SensitivityNone, "ingress", "v0.5", "Envoy tracing control; the edge drops it from client requests."},
	{EnvoyIPTags, FromClient, SurfaceInternal, SensitivityNone, "ingress", "v0.5", "Envoy IP tagging control; the edge drops it from client requests."},
	{EnvoyOriginalURL, FromClient, SurfaceInternal, SensitivityNone, "ingress", "v0.5", "Envoy redirect control; the edge drops it from client requests."},
	{EnvoyRateLimited, FromProvider, SurfaceInternal, SensitivityNone, "upstream", "v0.5", "Marks a provider response an Envoy rate limit rejected; the native upstream can retry it."},

	// Caller identity, which only the authenticator in front of the Router
	// sets.
	{AuthzUserID, FromClient, SurfaceInternal, SensitivityIdentity, "authz", "v0.2", "Authenticated user id; `identity.user_id_header` names another header."},
	{AuthzUserGroups, FromClient, SurfaceInternal, SensitivityIdentity, "authz", "v0.2", "Authenticated user's groups, comma-separated; `identity.user_groups_header` names another header."},
	{AuthzTeamID, FromClient, SurfaceInternal, SensitivityIdentity, "authz", "v0.4", "Authenticated team id; partitions the response cache."},
	{AuthzTenantID, FromClient, SurfaceInternal, SensitivityIdentity, "authz", "v0.4", "Authenticated tenant id; partitions the response cache."},
	{VSROutcomePrincipal, FromClient, SurfaceInternal, SensitivityIdentity, "router_learning", "v0.4", "Opaque attested identity that isolates outcome-ingest rate limits; never persisted."},

	// Credentials. Per-user keys reach a provider only as its credential.
	{UserOpenAIKey, FromClient, SurfaceInternal, SensitivitySecret, "authz", "v0.2", "Per-user OpenAI key the authenticator injects."},
	{UserAnthropicKey, FromClient, SurfaceInternal, SensitivitySecret, "authz", "v0.2", "Per-user Anthropic key the authenticator injects."},
	{UserAzureOpenAIKey, FromClient, SurfaceInternal, SensitivitySecret, "authz", "v0.2", "Per-user Azure OpenAI key the authenticator injects."},
	{UserBedrockKey, FromClient, SurfaceInternal, SensitivitySecret, "authz", "v0.2", "Per-user AWS Bedrock token the authenticator injects."},
	{UserGeminiKey, FromClient, SurfaceInternal, SensitivitySecret, "authz", "v0.2", "Per-user Google Gemini key the authenticator injects."},
	{UserVertexAIKey, FromClient, SurfaceInternal, SensitivitySecret, "authz", "v0.2", "Per-user Vertex AI token the authenticator injects."},
	{UserMiniMaxKey, FromClient, SurfaceInternal, SensitivitySecret, "authz", "v0.3", "Per-user MiniMax key the authenticator injects."},
	{UserCloudflareWorkersAIKey, FromClient, SurfaceInternal, SensitivitySecret, "authz", "v0.4", "Per-user Cloudflare Workers AI token the authenticator injects."},
	{VSRDelegatedCredential, FromClient, SurfaceInternal, SensitivitySecret, "authz", "v0.5", "The requesting user's credential the authenticator attaches; only an upstream with `auth.credential: delegated` receives its value, under its own auth header, and `delegated_credential.header` names another header."},
	{VSRInternalAuth, FromClient, SurfaceInternal, SensitivitySecret, "looper", "v0.4", "In-process request authentication; the Router drops it from every client request."},
	{Authorization, FromClient | ToProvider, SurfaceInternal, SensitivitySecret, "credentials", "v0.1", "Bearer credential: a client's key for the Router, and the provider credential the Router sets."},
	{APIKey, FromClient | ToProvider, SurfaceInternal, SensitivitySecret, "credentials", "v0.2", "Azure OpenAI key: a client's authenticates to the Router and is removed, and the Router sets the provider's."},
	{XAPIKey, ToProvider, SurfaceInternal, SensitivitySecret, "credentials", "v0.2", "Provider credential of Anthropic-style APIs."},
	{XGoogAPIKey, ToProvider, SurfaceInternal, SensitivitySecret, "credentials", "v0.4", "Provider credential of Google APIs."},
	{APISubscriptionKey, ToProvider, SurfaceInternal, SensitivitySecret, "credentials", "v0.4", "Provider credential a catalog provider names."},
	{OcpApimSubscriptionKey, ToProvider, SurfaceInternal, SensitivitySecret, "credentials", "v0.5", "Azure API Management credential, which a model connection sets through `auth`."},
}
