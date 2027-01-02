package headers

import "slices"

// Package headers provides constants for all custom HTTP headers used in the semantic router.
// All custom headers follow the "x-" prefix convention for non-standard HTTP headers.

// HTTP/2 Pseudo-Headers
// Standard HTTP/2 headers defined in RFC 7540, prefixed with ":".
const (
	// PseudoHeaderPath is the HTTP/2 :path pseudo-header containing the request path and query.
	// Example: "/v1/chat/completions?stream=true"
	PseudoHeaderPath = ":path"
)

// Request Headers
// These headers are used in incoming requests to the semantic router.
const (
	// RequestID is the unique identifier for tracking a request through the system.
	// This header is case-insensitive when read from incoming requests.
	RequestID = "x-request-id"

	// VSRSessionID pins the session a request belongs to. When it is absent,
	// the Router reads global.router.headers.session_id_headers in order.
	VSRSessionID = "x-vsr-session-id"

	// XSessionID, XClaudeCodeSessionID and XLiteLLMSessionID are the
	// client-facing session headers session_id_headers accepts by default;
	// Claude Code and LiteLLM-compatible clients send the last two on every
	// request of a conversation.
	XSessionID           = "x-session-id"
	XClaudeCodeSessionID = "x-claude-code-session-id"
	XLiteLLMSessionID    = "x-litellm-session-id"

	// XClaudeCodeAgentID names the subagent a Claude Code request is for; the
	// main conversation sends none.
	XClaudeCodeAgentID = "x-claude-code-agent-id"

	// XClaudeCodeAgentType names the type of the Claude Code subagent whose
	// turn a request is, and XClaudeCodeRequestClass the class of every
	// request, when CLAUDE_CODE_GATEWAY_HINT_HEADERS is set.
	XClaudeCodeAgentType    = "x-claude-code-agent-type"
	XClaudeCodeRequestClass = "x-claude-code-request-class"

	// CodexSessionID and CodexThreadID are the session and thread Codex sends
	// on every request; a root thread sends its session id as both.
	CodexSessionID = "session-id"
	CodexThreadID  = "thread-id"

	// XOpenAISubagent is the kind of child thread Codex sends a request for:
	// collab_spawn for a spawn_agent child, review for a review child.
	XOpenAISubagent = "x-openai-subagent"

	// XCodexTurnMetadata is the turn metadata Codex sends, its session,
	// thread and turn ids, as a header and in a Responses request's
	// client_metadata.
	XCodexTurnMetadata = "x-codex-turn-metadata"

	// XCodexParentThreadID names the thread that spawned a Codex subagent's
	// thread.
	XCodexParentThreadID = "x-codex-parent-thread-id"

	// XParentSessionID names the session that spawned an OpenCode subagent's
	// session. OpenCode sends it on every call of the child session, whose
	// own id travels in x-session-id before 2.0.19 and in
	// x-opencode-session-id on 1.18.34+ and 2.0.21+.
	XParentSessionID = "x-parent-session-id"

	// XOpenCodeSessionID and XOpenCodeParentSessionID are the session an
	// OpenCode call belongs to and, for a subagent's, the session that spawned
	// it. OpenCode 1.18.34 and later 1.x and 2.0.21+ send them; from 2.0.19 x-session-id
	// carries the session OpenCode shares a prompt cache with instead, the
	// parent for a child and the source for a fork.
	XOpenCodeSessionID       = "x-opencode-session-id"
	XOpenCodeParentSessionID = "x-opencode-parent-session-id"

	// XClientSessionID is the session Copilot CLI sends on every call, and
	// XInteractionType the kind of call: conversation-user,
	// conversation-subagent or conversation-compaction.
	XClientSessionID = "x-client-session-id"
	XInteractionType = "x-interaction-type"

	// XAgentID is the chat Cursor CLI sends on every call, its subagents'
	// calls included.
	XAgentID = "x-agent-id"

	// UserAgent names the client; OpenCode sends opencode/<version>.
	UserAgent = "user-agent"

	// XConversationID is the default header Router Learning protection reads a
	// stable conversation identifier from.
	XConversationID = "x-conversation-id"

	// VSRMemory set to MemoryOff keeps Router-managed memory out of the
	// request, for applications whose SDK already manages memory (Mem0,
	// LangMem or LangGraph), so memory is never injected twice.
	VSRMemory = "x-vsr-memory"
	MemoryOff = "off"

	// VSRRouteModel is the route key: the model whose route the gateway sends
	// the provider request on. The Router sets it; a client's value is dropped.
	VSRRouteModel = "x-vsr-route-model"

	// VSRListener names the listener an Envoy gateway received the request
	// on. The generated Envoy listener sets it ahead of ext_proc, replacing a
	// client's value, and the Router applies that listener's apis.
	VSRListener = "x-vsr-listener"

	// VSRSkipProcessing opts the request out of all router processing when
	// global.router.skip_processing.enabled is true. Value: "true" (case-insensitive).
	// See https://github.com/vllm-project/semantic-router/issues/1808.
	VSRSkipProcessing = "x-vsr-skip-processing"

	// VSRDebug set to "true" (case-insensitive) asks for VSRTrace on the
	// response. The Router honors it only for a caller that
	// global.router.headers.debug allows.
	VSRDebug = "x-vsr-debug"

	// VSREarlyHints asks the native gateway to send the routing decision as a
	// 103 Early Hints response before it calls the provider.
	VSREarlyHints = "x-vsr-early-hints"

	// VSRProtectionRelease asks router-learning protection for a fresh
	// decision on the request's protection key. Only true or 1
	// (case-insensitive) requests it, and the Router removes the header
	// whatever its value; global.router.learning.protection.release.header
	// can rename it.
	VSRProtectionRelease = "x-vsr-protection-release"

	// VSRCacheControl is the default header of the response_cache plugin's
	// request controls; request_controls.header names another.
	VSRCacheControl = "x-vsr-cache-control"

	// VSRCompressionControl is the default header of the context plugin's
	// compress request controls; request_controls.header names another.
	VSRCompressionControl = "x-vsr-compression-control"

	// VSRProbe marks a request a tool sends to check the Router, such as
	// vllm-sr connect --check, rather than a turn of an agent run. Any
	// non-empty value marks it.
	VSRProbe = "x-vsr-probe"
)

// The public response headers. Every routed response carries the ones that
// apply to it, including cache hits and fast responses.
const (
	// VSRSchemaVersion stamps the response-header contract revision so clients
	// know which contract they are parsing. Value: SchemaVersionValue.
	VSRSchemaVersion = "x-vsr-schema-version"

	// SchemaVersionValue is the current response-header contract revision:
	// the public set, x-vsr-warnings and x-vsr-trace.
	SchemaVersionValue = "3"

	// VSRResponsePath names the final path that produced the response.
	// Value is one of the ResponsePath* constants below.
	VSRResponsePath = "x-vsr-response-path"

	// ResponsePath* are the valid values for VSRResponsePath.
	ResponsePathUpstream     = "upstream"      // forwarded to and answered by the upstream model
	ResponsePathCache        = "cache"         // served from semantic cache, no upstream call
	ResponsePathFastResponse = "fast_response" // short-circuited by the fast_response plugin
	ResponsePathLooper       = "looper"        // produced by the agent looper
	ResponsePathBlocked      = "blocked"       // a request a blocking fast_response refused, or an answer the response_guard refused
	ResponsePathRateLimited  = "rate_limited"  // rejected by rate limiting
	ResponsePathError        = "error"         // router-side error response
	ResponsePathFallback     = "fallback"      // produced by upstream error fallback
	// ResponsePathSearchUnavailable is a call made for a hosted web search
	// that no model it may reach runs, answered with the search's failure.
	ResponsePathSearchUnavailable = "search_unavailable"

	// VSRSelectedRecipe identifies the isolated routing profile selected by the
	// inbound virtual model. Concrete backend model requests omit this header.
	VSRSelectedRecipe = "x-vsr-selected-recipe"

	// VSRSelectedDecision is the decision the decision engine selected. It is
	// omitted when no decision matched and the request went to the default model.
	VSRSelectedDecision = "x-vsr-selected-decision"

	// VSRSelectedModel is the model alias the Router selected.
	VSRSelectedModel = "x-vsr-selected-model"

	// VSRSelectedReasoningEffort is the reasoning effort the request was sent
	// to the selected model with, after reasoning_effort_policy and the
	// model's accepted levels: the step of the model's ladder it ran at.
	// Example: "high"
	VSRSelectedReasoningEffort = "x-vsr-selected-reasoning-effort"

	// VSRLadderMove is what the request did along its decision's ladder of
	// (model, effort) steps. Value is one of the LadderMove* constants.
	VSRLadderMove = "x-vsr-ladder-move"

	// LadderMove* are the values of VSRLadderMove.
	LadderMoveEffortUp   = "effort_up"   // the same model at a higher effort
	LadderMoveModelUp    = "model_up"    // another model up the ladder
	LadderMoveEffortDown = "effort_down" // the same model at a lower effort
	LadderMoveModelDown  = "model_down"  // another model down the ladder
	LadderMoveKeep       = "keep"        // the held model at the held effort
	LadderMoveEnd        = "end"         // a move that could go no further kept the held step
	LadderMoveHold       = "hold"        // a tool turn or a harness's turn held on its instruction's step
	LadderMoveFresh      = "fresh"       // a fresh choice of the decision that matched
	LadderMoveHandoff    = "handoff"     // a tool turn that gave its loop to the decision's handoff model
	LadderMoveReturn     = "return"      // a tool turn that gave a handed loop back to the instruction's step

	// VSRFinishReason names a provider's refusal to answer. Value is one of
	// the FinishReason* constants; absent from every other answer.
	VSRFinishReason = "x-vsr-finish-reason"

	// FinishReason* are the values of VSRFinishReason.
	FinishReasonRefusal        = "refusal"         // the client's answer is the provider's refusal
	FinishReasonRefusalRetried = "refusal_retried" // another vendor's model answered in place of a refusal

	// VSRTurnKind is what the request's newest user turn is: the user's own
	// words, tool results, or a turn the agent's harness wrote. Value is one
	// of the TurnKind* constants.
	VSRTurnKind = "x-vsr-turn-kind"

	// TurnKind* are the values of VSRTurnKind.
	TurnKindInstruction  = "instruction"   // the user's own words
	TurnKindTool         = "tool"          // tool results, which continue a tool loop
	TurnKindAgentMessage = "agent_message" // another agent's message, such as a subagent's report
	TurnKindCommand      = "command"       // the echo of a command the user ran locally
	TurnKindContext      = "context"       // reminders, hook output, notifications or environment context
	TurnKindInterrupt    = "interrupt"     // an interrupt marker alone

	// VSRReasoningTokens is how many of the response's output tokens went to
	// reasoning, as the provider's usage reported them. Buffered responses
	// only; omitted when the usage reports none.
	VSRReasoningTokens = "x-vsr-reasoning-tokens" // #nosec G101 -- header name, not a credential

	// RouterReplayID carries the identifier for a captured replay record.
	// Value: opaque replay token
	RouterReplayID = "x-vsr-replay-id"

	// VSRWarnings lists, as an RFC 8941 list, the warnings about the response:
	// scan_partial when a request-stage guard rule read only part of a long
	// input, the codes of the response_guard rules that annotated the answer,
	// in rule order, the candidates passed over for the hosted tools the
	// request is made for, a web search answered as unavailable and the
	// models that failed before a fallback answered, then the protocol
	// translation losses and last any refused protection release. Detail
	// stays in the replay record.
	VSRWarnings = "x-vsr-warnings"

	// VSRCost is the response's cost: the provider's own charge when its
	// usage reports one, else the usage priced with the served model's
	// configured pricing. Buffered responses only; omitted when neither is
	// known.
	VSRCost = "x-vsr-cost"

	// VSRCostCurrency is the currency of VSRCost. Example: "USD"
	VSRCostCurrency = "x-vsr-cost-currency"

	// VSRCostSource says where VSRCost came from: billed, the provider's
	// charge, or priced, the usage at the model's pricing.
	VSRCostSource = "x-vsr-cost-source"

	// VSRBudgetRemaining is what the tightest spend budget the request
	// belongs to has left, in global.services.budgets.currency: after the
	// call's actual cost on a buffered response, after a failed call's
	// reservation ends, after its reservation on a stream and on a refusal.
	// Example: "1.250000"
	VSRBudgetRemaining = "x-vsr-budget-remaining"

	// VSRBudgetScope names that budget: run, or user/<rule name>.
	VSRBudgetScope = "x-vsr-budget-scope"

	// XShouldRetry tells an OpenAI or Anthropic SDK client, Claude Code and
	// Pi whether to retry a failed request, whatever its status: "true" or
	// "false".
	XShouldRetry = "x-should-retry"

	// XCodexPromoMessage is text Codex shows with a usage limit error.
	XCodexPromoMessage = "x-codex-promo-message"

	// AnthropicOverageDisabledReason is the header of Anthropic's spend limit
	// refusal, with which Claude Code shows a 429's message as it is.
	AnthropicOverageDisabledReason = "anthropic-ratelimit-unified-overage-disabled-reason"
)

// Warning codes in VSRWarnings: a request-stage guard rule that read only
// part of a long input; a retryable error answered instead of a refusal or
// a forward that rules unread on an overloaded decision runtime decide; a
// response_guard rule over a hallucination signal (unverified_factual when
// the answer could not be checked), over a response-stage jailbreak signal,
// or over any other signal; a candidate passed over for one that runs the
// hosted tools the request is made for, with its model, field and reason; a
// call made for a hosted web search answered with the search's failure, with
// its reason; a call made for a hosted tool answered by a hosted tool
// executor, with its model and reason; a model that failed before the
// fallback candidate that answered, or in a chain that ended with none
// answering, with its model and HTTP status, and a candidate the chain
// skipped, with its model and why; a protocol translation loss or a refused
// protection release, with its action, reason and field; and the marker of
// warnings left out to keep the header bounded, with their count.
const (
	WarningScanPartial        = "scan_partial"
	WarningGuardOverloaded    = "guard_overloaded"
	WarningHallucination      = "hallucination"
	WarningUnverifiedFactual  = "unverified_factual"
	WarningJailbreak          = "response_jailbreak"
	WarningGuard              = "response_guard"
	WarningPassedOver         = "passed_over"
	WarningSearchUnavailable  = "search_unavailable"
	WarningHostedToolExecutor = "hosted_tool_executor"
	WarningSignalFailed       = "signal_failed"
	WarningThinkingLeftOut    = "thinking_left_out"
	WarningFallback           = "fallback"
	WarningProtocol           = "protocol"
	WarningTruncated          = "truncated"
)

// WarningCode records one code of x-vsr-warnings.
type WarningCode struct {
	Code string `json:"code"`
	// Doc says what the code reports, in one sentence.
	Doc string `json:"doc"`
}

// WarningCodes lists the codes of x-vsr-warnings: the request's scan
// warning, the response_guard codes, the passed-over, search-unavailable,
// hosted-tool-executor and fallback members, then the protocol and
// truncation members.
func WarningCodes() []WarningCode { return slices.Clone(warningCodes) }

var warningCodes = []WarningCode{
	{WarningScanPartial, "A request-stage guard rule (`jailbreak`, `safety` or `pii`) read only some of a long input's windows, or none, and the request was routed on what it read."},
	{WarningHallucination, "A `response_guard` rule over a `hallucination` signal flagged the answer."},
	{WarningUnverifiedFactual, "The answer was factual, but a `hallucination` rule had no context to check it against."},
	{WarningJailbreak, "A `response_guard` rule over a response-stage `jailbreak` signal flagged the answer."},
	{WarningGuard, "A `response_guard` rule over any other signal flagged the answer."},
	{WarningPassedOver, "A candidate of the decision was passed over for one that runs the hosted tool the request is made for, such as Claude Code's web search, with its `model`, the `field` it could not carry and the `reason`."},
	{WarningSearchUnavailable, "No model the request may reach runs the hosted web search it is made for, so the Router answered with the search's failure instead of calling a model, with the `reason`."},
	{WarningHostedToolExecutor, "No candidate of the decision runs the hosted tool the request is made for, so a model of its `hosted_tool_executors` answered it, with the `model` and the `reason`."},
	{WarningSignalFailed, "One or more routing signals failed or timed out at runtime during request classification; per-signal details stay in the replay record."},
	{WarningThinkingLeftOut, "Blocks of thinking in the request's history are bound to another conversation, or encrypted by another provider or account, so the model answered without them, with the number of `blocks`. When the provider refused the request for them and the Router sent it again, `changed` names what differs from when they were written: `system`, `tools`, `messages`, `provider` or `unknown`. The session's later answers have `remembered` in its place."},
	{WarningFallback, "A model failed before the fallback candidate that answered, or in a chain that ended with no candidate answering, with its `model` and HTTP `status`; a candidate the chain passed over carries the reason it was `skipped` instead, such as `circuit_open` for a backend whose circuit breaker, or the session's own backoff from it, is open."},
	{WarningProtocol, "Protocol translation changed or dropped part of the request or of the reply, or router-learning protection refused a release (`field` names the release header), with its `action`, `reason` and `field`."},
	{WarningTruncated, "Protocol warnings left out to keep the header within 4 KB, with their `count`."},
}

// VSRTrace is the one debug header: an RFC 8941 dictionary of the routing
// details (TraceMembers) for a caller global.router.headers.debug allows.
const VSRTrace = "x-vsr-trace"

// Auth Backend Injected Headers
// These headers are set by the external authorization service (Authorino, Envoy Gateway JWT,
// oauth2-proxy, etc.) after successful user authentication.
// They carry per-user provider API keys and identity for routing.
const (
	// UserOpenAIKey carries the user's OpenAI API key, injected by the auth backend.
	// Used by the ext_proc when routing requests to OpenAI models.
	UserOpenAIKey = "x-user-openai-key"

	// UserAnthropicKey carries the user's Anthropic API key, injected by the auth backend.
	// Used by the ext_proc when routing requests to Anthropic models.
	UserAnthropicKey = "x-user-anthropic-key"

	// UserAzureOpenAIKey carries the user's Azure OpenAI API key, injected by the auth backend.
	UserAzureOpenAIKey = "x-user-azure-openai-key"

	// UserBedrockKey carries the user's AWS Bedrock bearer token, injected by the auth backend.
	UserBedrockKey = "x-user-bedrock-key"

	// UserGeminiKey carries the user's Google Gemini API key, injected by the auth backend.
	UserGeminiKey = "x-user-gemini-key"

	// UserVertexAIKey carries the user's Vertex AI OAuth token, injected by the auth backend.
	UserVertexAIKey = "x-user-vertex-ai-key"

	// UserMiniMaxKey carries the user's MiniMax API key, injected by the auth backend.
	// Used by the ext_proc when routing requests to MiniMax models.
	UserMiniMaxKey = "x-user-minimax-key"

	// UserCloudflareWorkersAIKey carries the user's Cloudflare Workors AI API token,
	// injected by the auth backend. The endpoint is account-scoped, so the account
	// identifier travels in the operator's base URL and only the token is per user.
	UserCloudflareWorkersAIKey = "x-user-cloudflare-workers-ai-key"

	// AuthzUserID is the default header for the authenticated user's identity.
	// Default for Authorino (K8s Secret metadata.name).
	// Override via authz.identity.user_id_header for other backends:
	//   Envoy Gateway JWT: "x-jwt-sub" (from claim_to_headers)
	//   oauth2-proxy:      "x-forwarded-user"
	// Used by the authz signal classifier for user-level routing,
	// and by memory operations for secure per-user isolation.
	AuthzUserID = "x-authz-user-id"

	// AuthzUserGroups is the default header for comma-separated group memberships.
	// Default for Authorino (K8s Secret annotation authz-groups).
	// Override via authz.identity.user_groups_header for other backends:
	//   Envoy Gateway JWT: "x-jwt-groups" (from claim_to_headers)
	//   oauth2-proxy:      "x-forwarded-groups"
	// Used by the authz signal classifier for group-level routing.
	AuthzUserGroups = "x-authz-user-groups"

	// AuthzTeamID and AuthzTenantID are trusted ext_authz outputs used for
	// response-cache partitioning. Client-provided values must be stripped by
	// the gateway before authorization. Like the user and group headers, they
	// never reach a model backend.
	AuthzTeamID   = "x-authz-team-id"
	AuthzTenantID = "x-authz-tenant-id"

	// VSRDelegatedCredential is the default header through which the
	// deployment authenticator hands the Router the requesting user's
	// credential for delegated upstreams (global.services.authz
	// .delegated_credential). It is a trusted authentication output like the
	// identity headers: the gateway strips client-supplied copies, the Router
	// removes it from every upstream request, and only an upstream whose auth
	// is credential: delegated receives its value, under that upstream's auth
	// header. See issue #2286.
	VSRDelegatedCredential = "x-vsr-delegated-credential" // #nosec G101 -- header name, not a credential
)

// Internal Request Authentication
const (
	// VSRInternalAuth authenticates in-process request context that must not
	// be accepted from external callers or forwarded to model backends.
	VSRInternalAuth = "x-vsr-internal-auth"

	// VSROutcomeSource carries server-attested outcome provenance between a
	// trusted control plane and the Router management API. External callers
	// must not be allowed to supply this header through a proxy.
	VSROutcomeSource = "x-vsr-outcome-source"

	// VSROutcomePrincipal carries an opaque, server-attested identity used to
	// isolate outcome-ingest rate limits. It is not persisted with the outcome.
	VSROutcomePrincipal = "x-vsr-outcome-principal"

	// VSRSystemOneBackend marks a System One request one Router forwards to
	// another, so the receiving Router refuses to forward it again. It only
	// restricts the receiving request; it never grants authorization or
	// trusts a caller's identity.
	VSRSystemOneBackend = "x-vsr-systemone-backend"
)

// VSR Cross-Model KV Transfer Request Headers (issue #2976)
// Injected by the KVTransfer Coordinator on upstream dispatch when a model switch
// is eligible for cross-model KV reuse. Consumed by the vLLM KVConnector plugin
// on the target pod.
const (
	// VSRUpstreamHost carries Envoy's %UPSTREAM_HOST% for KV registry writes.
	VSRUpstreamHost = "x-vsr-upstream-host"

	// VSRKVSourcePod is the gRPC address of the pod holding the source model's KV cache.
	// Example: "10.0.1.5:8000"
	VSRKVSourcePod = "x-vsr-kv-source-pod"

	// VSRKVCacheID is the opaque session/cache identifier for the source KV block.
	// Example: "sess-abc123"
	VSRKVCacheID = "x-vsr-kv-cache-id"

	// VSRKVMapperID names the published ridge-mapper artifact for the source→target pair.
	// Example: "qwen3-14b-32b-v1"
	VSRKVMapperID = "x-vsr-kv-mapper-id"
)
