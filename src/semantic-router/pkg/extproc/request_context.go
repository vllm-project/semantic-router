package extproc

import (
	"context"
	"time"

	"go.opentelemetry.io/otel/trace"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/cache"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/codexreview"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/contextcompression"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/decision"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/looper"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/masking"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelruntime/tasks"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/projectiontrace"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/ratelimit"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/retention"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routinginput"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selectiontrace"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// SessionProvenance identifies how RequestContext.SessionID was derived. A
// closed enum: only the values declared below are valid, and callers must
// not construct or compare against any other string. See
// sticky_tool_identity.go for the trust boundary this exists to support.
type SessionProvenance string

const (
	// SessionProvenanceNone means no session ID has been derived yet (the
	// zero value).
	SessionProvenanceNone SessionProvenance = ""
	// SessionProvenanceResponseAPI: SessionID came from server-retained
	// Response API state (ResponseObjectState.SessionTrackingID) — trusted.
	SessionProvenanceResponseAPI SessionProvenance = "response_api"
	// SessionProvenanceHeader: SessionID came from x-vsr-session-id or a
	// header global.router.headers.session_id_headers accepts — trusted
	// only because it is scoped inside AuthenticatedPrincipal's hard
	// namespace by callers that need trust (a header alone is never
	// authentication).
	SessionProvenanceHeader SessionProvenance = "header"
	// SessionProvenanceAnthropicPromptCache: SessionID came from the
	// Anthropic body's metadata.user_id — client-influenced, not trusted for
	// sticky state.
	SessionProvenanceAnthropicPromptCache SessionProvenance = "anthropic_prompt_cache"
	// SessionProvenanceMessageHash: SessionID is a derived fingerprint of
	// message content/structure — a heuristic grouping signal, not an
	// explicit session declaration; not trusted for sticky state.
	SessionProvenanceMessageHash SessionProvenance = "message_hash"
	// SessionProvenanceResponseChain: an id the Router derived from the root
	// of a Responses request's previous_response_id lineage, the conversation
	// such a request belongs to; never the client's own id.
	SessionProvenanceResponseChain SessionProvenance = "response_chain"
	// SessionProvenanceRequestID: SessionID is a per-request pseudo-session
	// derived from the request ID — by construction never repeats across
	// requests, so it cannot carry cross-turn state; not trusted for
	// sticky state.
	SessionProvenanceRequestID SessionProvenance = "request_id"
	// SessionProvenanceHarness: SessionID is the session an agent harness
	// declares in the request body rather than a header, such as the
	// conversation Antigravity names in its system prompt — an explicit
	// declaration, trusted as a header is.
	SessionProvenanceHarness SessionProvenance = "harness"
)

// RequestContext holds the context for processing a request.
type RequestContext struct {
	// sessions reads the state of the request's sessions: every read of it while
	// the request is routed goes through this.
	sessions sessiontelemetry.SessionReader
	// memosRead are the memos the request asked the shared store for
	// (getStoredFor).
	memosRead map[string]bool

	learningPreview           *routerLearningPreviewSnapshot // Request-local, read-only selection state; never used by generation.
	AutomaticCandidateDemands map[string]selection.CandidateDemand
	BenchmarkModelUsage       string // Router-owned bounded accounting receipt; never copied from client or cache.
	// BenchmarkConfigHash is the runtime document hash a config-bound
	// evaluation request was admitted on, and BenchmarkInferenceCalls the
	// provider calls its receipt counts; both ride in x-vsr-trace.
	BenchmarkConfigHash     string
	BenchmarkInferenceCalls int
	// protocolDiagnosticsReported counts the ProtocolDiagnostics an
	// x-vsr-warnings header already carried, which metrics counted.
	protocolDiagnosticsReported int
	// protectionReleaseWarnings are refused protection releases. They ride in
	// x-vsr-warnings after ProtocolDiagnostics but are not translation losses,
	// so llm_translation_lossy_total does not count them.
	protectionReleaseWarnings llmprotocol.Diagnostics
	// hostedToolPassOvers are the candidates selection passed over for one
	// that runs the request's hosted tools, for x-vsr-warnings and Replay.
	hostedToolPassOvers []hostedToolPassOver
	// searchUnavailableReason is why a call made for a hosted web search was
	// answered with the search's failure, for x-vsr-warnings.
	searchUnavailableReason string
	// hostedToolExecution is why a hosted tool executor answers the request,
	// for x-vsr-warnings and Replay; nil when a candidate does.
	hostedToolExecution *hostedToolExecution

	// ConfigVersion is the version of the configuration snapshot that serves
	// the request; 0 when the router serves without the lifecycle.
	ConfigVersion uint64
	// ConfigTag is the operator-chosen tag of the document that
	// serves the request; "" when it sets none.
	ConfigTag string
	Headers   map[string]string
	RequestID string
	// IngressBodyBytes records only transport size. Source bytes live in the
	// bounded, ephemeral protocol envelope and are never general-purpose state.
	IngressBodyBytes  int
	RequestModel      string
	RequestQuery      string
	CacheRequestModel string
	// RoutingInput records what the routing text of this request leaves out,
	// as the agent's harness wrote it or global.router.routing_input names it;
	// UserContent holds that text.
	RoutingInput routinginput.Outcome
	// CacheQuery is the semantic-cache lookup key (may include user scope); empty means fall back to RequestQuery.
	CacheQuery                    string
	CacheExactFingerprint         string
	CacheCompatibilityFingerprint string
	CacheIdentity                 cache.CacheIdentity
	// CacheLease is the lookup's singleflight lease; Process releases it when
	// the request ends, unless a store completed its key first.
	CacheLease                   cache.SingleflightLease
	CacheSelectedModel           string
	CacheSemanticSafe            bool
	CacheReadBypass              bool
	CacheWriteBypass             bool
	CacheMaxAgeSeconds           *int
	CacheWriteTTLSeconds         *int
	ContextCompressionApplied    bool
	ContextCompressionBefore     int
	ContextCompressionAfter      int
	ContextCompressionMessages   int
	ContextCompressionFormat     string
	ContextCompressionOmitted    int
	ContextCompressionSkipReason string
	StartTime                    time.Time
	ProcessingStartTime          time.Time
	RoutingLatency               time.Duration
	RequestCost                  float64
	RequestCostCurrency          string
	RequestCostPriced            bool
	// RequestCostSource is where RequestCost came from: billed or priced.
	RequestCostSource string
	// reasoningTokens are the output tokens the response's usage says went
	// to reasoning, which x-vsr-reasoning-tokens reports on a buffered
	// response.
	reasoningTokens int
	// spend is the request's place in the spend budgets; nil without any.
	spend *requestSpend
	// sessionTokens is what the turn holds in its session's token budget; nil
	// without one, and once its usage settled it.
	sessionTokens *sessionTokenHold
	// Streaming detection
	ExpectStreamingResponse bool // set from request Accept header or stream parameter
	IsStreamingResponse     bool // set from response Content-Type
	// UpstreamBodyStreamed reports the provider body's own mode. A client that
	// asked for a stream gets IsStreamingResponse even when the provider
	// answered with one JSON object, and that body has to be read whole.
	UpstreamBodyStreamed bool

	// Semi-streaming body handler (non-nil when Envoy sends STREAMED body chunks)
	StreamedBody          *StreamedBodyHandler
	FullDuplexRequestBody bool // true when the data plane negotiated FULL_DUPLEX_STREAMED
	SkipProcessing        bool // the configured opt-out header, or a count_tokens answer passed back unchanged
	BufferedRequestBody   bool // true when the data plane negotiated BUFFERED or BUFFERED_PARTIAL
	// Arrival diagnostics, set at end of stream in STREAMED modes only.
	StreamedBodyStats StreamedBodyStats
	// A guard rejection ends the request even after its handler returns to the pool.
	streamedBodyRejected bool

	// Request header reply held until a full-duplex body is routed.
	fullDuplexHold *fullDuplexHeaderHold

	// streamCut is what the upstream's streamed body broke off with, once it did.
	streamCut *llmprotocol.ProtocolError
	// passedInsideEvent: what the client has of a stream that is passed on as it
	// comes ends inside an event.
	passedInsideEvent bool

	StreamingComplete      bool // True after neutral stream finalization runs once.
	StreamingAborted       bool // True if the neutral stream ended abnormally.
	ProtocolResponseStream *protocolcodec.StreamEngine
	PublicChatUsageFilter  *protocolcodec.ChatUsageStreamFilter
	SemanticStreamState    *semanticResponseStreamState

	// UpstreamStatusCode is the HTTP status the upstream returned, captured at
	// the response-header phase. Zero means the status was never observed for
	// this request (e.g. response headers not processed). The cache-write path
	// reads it to avoid caching non-2xx error bodies (cache poisoning).
	UpstreamStatusCode int
	// UpstreamResponseGzip is set at every response-header phase from that
	// reply's Content-Encoding. The response-body phase decodes a gzip reply
	// before any phase reads it.
	UpstreamResponseGzip bool
	// UpstreamContentType is that reply's Content-Type, which describes an
	// error reply the Router cannot read.
	UpstreamContentType string
	// upstreamRetryHint is what that reply says about sending a failed request
	// again.
	upstreamRetryHint retryHint

	// ToolResultFailed is a request-scoped fact: the live semantic request
	// carries a structured tool-result failure (ToolResult.IsError=true).
	// Free-form tool text never sets this.
	ToolResultFailed bool

	// UpstreamBackendAddress is the Envoy-selected upstream host:port for this request.
	UpstreamBackendAddress string
	// ResponseHeadersContinued indicates whether response headers were forwarded
	// downstream to the client. Once true, response headers are committed and no
	// subsequent replacement or fallback response may be attempted.
	ResponseHeadersContinued bool

	// TTFT tracking
	TTFTRecorded bool
	TTFTSeconds  float64

	// InflightToken identifies the current admission. Zero means there is
	// no active admission to release.
	InflightToken uint64

	// InflightModel follows the token across fallback attempts, even before
	// the candidate's response updates the selected model.
	InflightModel string

	// Session-aware transition metadata
	SessionID string // Derived from ConversationID (Response API) or message hash (Chat Completions)
	// SessionProvenance records how SessionID was derived. Only
	// SessionProvenanceResponseAPI, SessionProvenanceHeader and
	// SessionProvenanceHarness are trusted enough for session-scoped sticky
	// tool-set selection (issue #3347) to bind state to — the others are
	// heuristic/derived signals a caller could influence or collide, not an
	// explicit session declaration. See ResolveStickyToolIdentity in
	// sticky_tool_identity.go.
	SessionProvenance SessionProvenance
	// SessionIDHeader names the header that pinned SessionID, when one did,
	// of the sessionIDHeaders the Router reads in order.
	SessionIDHeader  string
	sessionIDHeaders []string
	// conversationStartID is read through conversationStart, which takes it
	// once per request.
	conversationStartID    string
	conversationStartTaken bool
	// antigravityIdentity is read through antigravity, which takes it once
	// per request.
	antigravityIdentity antigravityIdentity
	antigravityTaken    bool
	// turnKindValue is read through turnKind, which takes it once per request.
	turnKindValue string
	turnKindTaken bool
	// noReadingCause is why the decision model gave the instruction no
	// reading when its recipe's no_reading policy routed it (noReadingHold),
	// such as systemone_timeout or below_threshold.
	noReadingCause string
	// providerRefusal is the provider's refusal of the request's answer and
	// what the Router did with it, nil when no provider refused.
	providerRefusal *providerRefusal
	// thinkingLeftOut is the thinking the request was sent again without, nil
	// when its provider refused none.
	thinkingLeftOut *thinkingLeftOut
	// identity names the headers the Router reads the caller's user and
	// groups from: global.services.authz.identity, else the x-authz-* names.
	identity config.IdentityConfig
	// protection is global.router.learning.protection, which names the
	// headers the request's session and agent are read from.
	protection config.RouterLearningProtectionConfig
	// AuthenticatedPrincipal is the trusted gateway-authenticated user ID
	// (from the configured authz header, via authHeaderUserID) — never a
	// client-supplied or derived value. Empty when the request carries no
	// trusted authentication. A header's mere presence is not
	// authentication; this field must only ever be populated from the
	// configured auth gateway header, never from request-body content.
	AuthenticatedPrincipal string
	// delegatedCredential is the requesting user's credential the deployment
	// authenticator attached for delegated upstreams, taken off the headers at
	// capture (see captureDelegatedCredential). Unexported so no
	// serialization or dump of the context carries it; read it through
	// requestDelegatedCredential.
	delegatedCredential string
	// callerCredential is the provider login the client sent, kept for a
	// backend whose auth is credential: caller (see captureCallerCredential).
	callerCredential    callerCredential
	TurnIndex           int     // Number of prior turns in this session (0 = first turn)
	PreviousModel       string  // Model used in the immediately preceding turn; empty on first turn
	CacheWarmthEstimate float64 // [0,1] from EstimateCacheProbability; 0.5 = unknown
	SessionIdleSeconds  float64 // Seconds since the last locally observed turn for this session
	SessionIdleKnown    bool    // True when SessionIdleSeconds came from local session observation

	// responseThread holds only the base selector's observations. Protocol
	// state and Protection keep their own session identities.
	responseThread *responseThread

	// HistoryTokenCount is the estimated token count of conversation history,
	// excluding the current turn. Source priority: the newest retained
	// response's billed usage (InputTokens + OutputTokens) > char/4 text
	// fallback.
	HistoryTokenCount int

	// PreviousResponseID is the Response API previous_response_id field.
	// Non-empty value is a strong explicit continuation signal even when
	// HistoryTokenCount is zero (server-side conversation state).
	PreviousResponseID string

	// Routing is the single source of truth for entrypoint resolution. A
	// resolved context with no recipe represents concrete-model passthrough.
	Routing RequestRoutingContext
	// entrypoint is the entrypoint the request's model names, resolved before
	// the ingress decode; nil for a concrete model. A hop takes its client
	// request's. Its accepted losses are the request's (acceptedLosses).
	entrypoint *config.EntrypointMapping

	// VSR decision tracking
	VSRSelectedCategory                 string                               // The category from domain classification (MMLU category)
	VSRSelectedDecisionName             string                               // The decision name from DecisionEngine evaluation
	VSRSelectedDecisionConfidence       float64                              // Confidence score from DecisionEngine evaluation
	VSRSelectedDecisionConfidenceScored bool                                 // False for structural and error-policy matches without model scores
	VSRReasoningMode                    string                               // "on" or "off" - whether reasoning mode was determined to be used
	VSRReasoningReason                  string                               // Why VSRReasoningMode is not the decision's choice, such as "output_budget"
	VSRSelectedModel                    string                               // The model selected by VSR
	VSRSelectionMethod                  string                               // Model selection algorithm used (e.g., "static", "systemone", "escalate")
	VSRSelectionReasoning               string                               // Bounded human-readable selector rationale for replay
	VSRSelectionTrace                   *selectiontrace.MultiFactorObjective // Base objective evidence, before Router Learning
	dispatchSelection                   *selection.SelectionResult
	VSRFusionQuorum                     *routerreplay.FusionQuorumDiagnostics       // Content-free Fusion panel quorum evidence for replay
	VSRLooperDiagnostics                *routerreplay.LooperDiagnostics             // Content-free Looper attempt evidence for replay
	VSRLearningPolicy                   *routerLearningPolicy                       // Primary Router Learning trace
	VSRLearningPolicies                 routerLearningPolicies                      // Router Learning traces by component
	VSRLearningProtectionPreflight      *routerreplay.LearningProtectionDiagnostics // Protection preflight trace for replay
	VSRLearningSessionID                string                                      // Router Learning memory key used for this request
	VSRLearningConversationID           string                                      // Client-declared conversation identity used by Router Learning
	VSRProgressGateConfig               *config.ProgressGateConfig
	VSRProgressOutcomeRecorded          bool
	VSRProgressGateError                error
	VSRCacheHit                         bool    // Whether this request hit the cache
	VSRCacheSimilarity                  float32 // Similarity score from last cache lookup (0 = no lookup performed)
	VSRCacheHitKind                     string
	VSRCacheSource                      string
	VSRCacheEntryAgeSeconds             float64
	VSRCacheTTLSeconds                  int
	VSRInjectedSystemPrompt             bool // Whether a system prompt was injected into the request
	PromptCacheAction                   string
	PromptCacheReason                   string
	PromptCacheInserted                 int
	PromptCachePreserved                int
	VSRSelectedDecision                 *config.Decision // The decision object selected by DecisionEngine (for plugins)
	// VSREligibleModelRefs is the selected decision's model set after applying
	// request contracts. Loopers consume this exact set; broader Router Learning
	// candidate sets must independently apply the same request contracts.
	VSREligibleModelRefs []config.ModelRef
	// withoutImages are the candidates that the request's images alone keep from
	// VSREligibleModelRefs, where others read them. The fallback goes to them last
	// (goOnWithoutImages).
	withoutImages []config.ModelRef
	// VSRPolicyEligibleModelRefs is a selector's hard eligibility envelope.
	// Unlike context-only filtering, it also constrains tier/global learning.
	VSRPolicyEligibleModelRefs []config.ModelRef

	// VSRSelectedCandidate is the exact post-policy choice used at dispatch.
	// Never recover its reasoning settings by searching model names again.
	VSRSelectedCandidate *config.ModelRef
	// primaryBackendName is the exact provider backend selected for the primary
	// dispatch. It is separate from VSRSelectedModel, which preserves the
	// client-facing logical model or LoRA identity for telemetry and headers.
	primaryBackendName string
	// replayUpstream is the backend whose reply the request reads, as Replay
	// names it: the primary dispatch's until a fallback candidate answers.
	replayUpstream routerreplay.UpstreamAttribution

	// FallbackRecord tracks bounded cross-candidate execution attempts and token accounting.
	FallbackRecord        *fallback.ExecutionRecord
	FallbackAuditRecorded bool
	// fallbackExecutedByCaller is set when the native gateway runs the
	// request's fallback chain; the response phases then never fall back.
	fallbackExecutedByCaller bool
	// nativeFallbackResponse awaits validation after a candidate's 2xx headers.
	nativeFallbackResponse *nativeFallbackResponse
	// nativeFallbackAnswer is how many attempts the native fallback chain had
	// recorded when the candidate whose answer the response phases settle
	// sent its headers. It outlives the pending response: that candidate's
	// own attempt, recorded once its answer closes, may be a failure.
	nativeFallbackAnswer int
	// fallbackLastFailure is the last fallback candidate's failed upstream
	// answer; a chain that ends without a success answers the client with it.
	fallbackLastFailure *failedAttempt

	// contextCounts holds the Router's counts of the request's prompt and
	// contextBounds its byte bounds (context_window_count.go);
	// contextWindowKept names the models the window filter kept although
	// only the estimate said they do not fit, and contextInBand those whose
	// windows the count falls within the margin of.
	contextCounts     map[contextCountKey]contextCount
	contextBounds     map[contextCountKey]int
	contextWindowKept map[string]struct{}
	contextInBand     map[string]struct{}
	// heldLoopModel is the model protection holds the request's tool loop on,
	// read once, when an estimate first exceeds a window (loopRunsOn).
	heldLoopModel *string
	// contextTokenizers fixes the tokenizer of each model the request is
	// counted for; contextVerdicts names the model and prompt shape pairs
	// whose window check is logged and counted.
	contextTokenizers map[string]modelTokenizer
	contextVerdicts   map[string]struct{}
	// contextPreview marks a Preview request, whose window checks decide as
	// live routing's do but log and count nothing.
	contextPreview bool
	// contextAdmission counts a request whose bytes could exceed a window it
	// can reach, beside its signals (context_window_parallel.go).
	contextAdmission *contextAdmission
	// fallbackMinWindow is the widest window whose backend refused the
	// request for its length; fallback goes on only to wider windows.
	fallbackMinWindow int

	// Selection stages ownership; only a validated provider continuation commits it.
	pendingSessionDecision *sessiontelemetry.SessionDecisionParams
	// toolTurnHold is the decision and model a tool-loop continuation, or a
	// turn the agent's harness wrote, reuses instead of evaluating signals
	// (hold_decision_on_tool_turns).
	toolTurnHold *toolTurnHold
	// compactionContinuity is the conversation the request goes on with,
	// resolved once for the request (continueConversation).
	compactionContinuity *compactionContinuity
	// compacts marks an agent's summary of its session. It is noted as the request
	// comes in: a decision's system prompt goes before the words it is known by.
	compacts bool
	// retentionMoves are where the retention.move decisions the request can
	// take route it, by decision name.
	retentionMoves map[string]retentionMove
	// ladderMove is what the request did along its decision's ladder (a
	// headers.LadderMove* value); empty for a request no ladder move or hold
	// routed.
	ladderMove string
	// refusedBeforeRouting marks a request refused for a reason that does not
	// depend on its route, such as outgrowing the context window of every
	// model it can reach: its reply opens no routed replay record, whether or
	// not its decision finished first.
	refusedBeforeRouting bool
	// protectionKeyApart marks a request protection holds under a key of its
	// own in its routing session: a side request's. A subagent routes in a
	// session of its own (routingSessionComponents).
	protectionKeyApart bool
	// routingMemory is the request's view of its session's routing memory,
	// nil when the session policy keeps none for it.
	routingMemory *routingMemoryRequest
	// stages times the request's stages for Replay.
	stages stageClock
	// routingSignalsRead is whether the request read its signals to route,
	// not only toolTurnSignals, those of a held tool turn's guards.
	routingSignalsRead bool
	toolTurnSignals    map[string]bool
	// dispatchReasoningMode and dispatchReasoningEffort are the reasoning the
	// request's provider dispatch carried; empty while nothing was sent.
	dispatchReasoningMode   string
	dispatchReasoningEffort string
	// clientReasoningEffort is the effort the client's own request set, read
	// before the Router changed it; "" when it set none. keptClientEffort
	// records that the request went with it instead of its decision's.
	clientReasoningEffort string
	// clientCarries says that the client asked for what it returns to its model:
	// thinking on the Messages API, whatever the decision makes of that, and
	// encrypted reasoning on the Responses API.
	clientCarries    bool
	keptClientEffort bool
	// committedSessionDecision is the ownership the dispatch committed, which a
	// fallback candidate that answers takes over.
	committedSessionDecision *sessiontelemetry.SessionDecisionParams
	// failoverAnchor is the model a fallback candidate that answered took the
	// session's instruction from; anchorRestored the anchor a new instruction
	// was given back after its vendor cooled down; anchorCoolingDown the
	// failover note of an instruction kept off its anchor while it cools down.
	failoverAnchor    *config.ModelRef
	anchorRestored    *anchorRestore
	anchorCoolingDown *heldFailover

	// ResponsePath records how the final response was produced, surfaced as the
	// v0.4 keystone x-vsr-response-path header (one of the headers.ResponsePath*
	// values). It defaults to "upstream"; immediate-response paths (cache,
	// fast_response, looper, rate-limit, error) set it explicitly so the
	// emitted path is accurate. See issue #2203.
	ResponsePath string

	// RequestDemandSnapshots retains at most one content-free demand estimate for
	// each stable request stage. It is observe-only until final admission lands.
	RequestDemandSnapshots []routerreplay.RequestDemandSnapshot

	// VSR signal tracking - stores all matched signals for response headers
	VSRMatchedKeywords        []string // Matched keyword rule names
	VSRMatchedDomains         []string // Matched domain rule names
	VSRMatchedFactCheck       []string // Matched fact-check signals
	VSRMatchedUserFeedback    []string // Matched user feedback signals
	VSRMatchedTurnRelation    []string // Matched turn_relation rules and rule:label references
	VSRMatchedLanguage        []string // Matched language signals
	VSRMatchedContext         []string // Matched context rule names (e.g. "low_token_count")
	VSRContextTokenCount      int      // Conservative request-context token estimate used for routing
	VSRContextEquivalentBytes int      // Content-free byte equivalent of the conservative routing floor
	VSRMatchedComplexity      []string // Matched complexity rules with difficulty level (e.g. "code_complexity:hard")
	VSRMatchedModality        []string // Matched modality rule names
	VSRMatchedAuthz           []string // Matched authz rule names for user-level routing
	VSRMatchedJailbreak       []string // Matched jailbreak rule names (confidence >= threshold)
	VSRMatchedSafety          []string // Matched safety rule names (confidence >= threshold)
	VSRMatchedPII             []string // Matched PII rule names (denied PII types detected)
	VSRMatchedConversation    []string // Matched conversation-shape signal names
	VSRMatchedMetadata        []string // Matched untrusted request metadata signal names
	VSRMatchedInputModality   []string // Matched structural input-modality signal names
	VSRMatchedAgent           []string // Matched agent signal names: the request's agent role, harness and type
	VSRMatchedDecisionModel   []string // Matched decision-model signals (rule or rule:choice)
	VSRConversationFacts      classification.ConversationFacts
	VSRMatchedProjection      []string // Matched projection mapping outputs
	VSRProjectionScores       map[string]float64
	VSRSignalConfidences      map[string]float64
	VSRSignalValues           map[string]float64
	VSRSignalDeployments      map[string]string
	VSRSignalErrorDeployments map[string]string
	VSRSignalErrors           map[string]string
	VSRSignalErrorMatches     map[string]bool
	// VSRGuardOverload are the rules ("type:name") unread on an overloaded
	// decision runtime that decide the request: alone they refuse it, or one
	// would refuse it. It then gets a retryable error instead
	// (global.model_catalog.on_signal_overload).
	VSRGuardOverload []string
	// guardOverloadAnswered is whether the request got that retryable error.
	guardOverloadAnswered bool
	// VSRScanCoverage is how much of their input the guard rules that read
	// it in windows read, by "type:name".
	VSRScanCoverage map[string]string
	// VSRSkippedQuestions are the used decision-model questions the request's
	// signals did not ask, by rule, with why.
	VSRSkippedQuestions map[string]string
	// RoutedSignals is the decision engine's view of the request-stage
	// signals, which the selected decision's response_guard reads once the
	// model has answered.
	RoutedSignals *decision.SignalMatches
	// ResponseStage is what response-stage rules read about the request; the
	// answer and its grounding context join it once the model has answered.
	ResponseStage classification.ResponseInput
	// responseGroundingRequest holds the projected input of the backend that
	// answers the request.
	responseGroundingRequest *llmprotocol.Request
	// ResponseGuard is what the selected decision's response_guard made of
	// the answer, nil until it ran.
	ResponseGuard *responseGuardRun
	// ResponseGuardHold is the streamed answer the Router holds until the
	// guard has read all of it, or until the structured output pass knows
	// the answer; nil for an answer it does not hold.
	ResponseGuardHold *responseGuardHold
	// sentPrompt is the request as the provider of a model that keeps its
	// prompts warm was last sent it, until the answer settles.
	sentPrompt *sentPrompt
	// placedEffort is where the request encoded last sets its effort.
	placedEffort *placedEffort

	// contentHold is what a stream sends its client before the model's first
	// answer; nil until the stream's first part.
	contentHold *contentHold
	// structuredOutputPass is the turn whose output format the primary
	// dispatch held back while its tools were callable; nil for any other.
	structuredOutputPass   *structuredOutputPass
	VSRDecisionDiagnostics decision.EvaluationDiagnostics
	VSRProjectionTrace     *projectiontrace.Trace

	// VSRContextReserveTokens is the reserve part of VSRContextTokenCount
	// (llmprotocol.InputEstimate.ReserveTokens). Refusals rest on the count
	// without it; once a decision needs that count, the Router drops the
	// reserve from VSRContextTokenCount for the rest of the request.
	VSRContextReserveTokens int

	// Fact-check state that memory admission and RAG read.
	FactCheckNeeded      bool    // Result of fact-check classification
	FactCheckConfidence  float32 // Confidence score of fact-check classification
	HasToolsForFactCheck bool    // Request has tools that provide context for fact-checking
	UserContent          string  // The routing text the request selected
	RequestAudio         string  // First inline user audio, never a remote URL or local path
	RequestImageURL      string  // First image URL from user messages (for Tier 1 complexity classification)

	// Jailbreak Detection Results (request-level, from signal classification)
	JailbreakDetected       bool   // True if jailbreak was detected in user input
	JailbreakType           string // Type of jailbreak detected
	JailbreakDecision       *tasks.LabelDecision
	JailbreakConfidence     float32 // Confidence score of jailbreak detection
	JailbreakScoreAvailable bool

	// PII Detection Results
	// PIIContentVerified means the classifier fully scanned the available text without PII.
	PIIContentVerified bool
	PIIEvidence        []classification.PrivacyEvidence
	PIIDetected        bool     // True if PII was detected
	PIIEntities        []string // PII entity types detected (e.g., ["EMAIL", "PHONE_NUMBER"])
	PIIBlocked         bool     // True if request was blocked due to PII policy violation

	// Tracing context
	ModelCallMeter    *modelservice.RequestMeter
	TraceContext      context.Context // OpenTelemetry trace context for span propagation
	RequestSpan       trace.Span      // Spans the complete ext_proc request, including streaming
	UpstreamSpan      trace.Span      // Spans provider dispatch through final response body
	TraceReceiveError error           // Receive cancellation may be consumed by Process
	TraceStatusCode   int             // Final client status, including local immediate responses
	TraceTrafficKind  string          // Bounded HTTP route family; never a caller path or query

	// ResponseObjectState is present only when optional Responses object
	// persistence participates in this request. Generation never depends on it.
	ResponseObjectState *ResponseObjectState

	// preparedDispatchReceipt identifies the final primary payload returned to
	// Envoy without retaining its bytes beyond the existing body mutation.
	preparedDispatchReceipt *routerreplay.PreparedDispatchReceipt
	// upstreamError is the first upstream error reply the request got, as
	// Replay keeps it.
	upstreamError          *routerreplay.UpstreamError
	projectionObservations *[]func()
	finalAdmission         *dispatchAdmission
	admissionProposalModel string

	// Router replay context
	RouterReplayID           string                           // ID of the router replay session, if applicable
	RouterReplayPluginConfig *config.RouterReplayPluginConfig // Per-decision plugin configuration for router replay
	RouterReplayRecorder     *routerreplay.Recorder           // The recorder instance for this decision
	// RouterReplayContentOmitted records prompt omission. Response/tool capture
	// separately checks stage-specific evidence and the resolved capture policy.
	RouterReplayContentOmitted bool

	// pendingToolsOutcomes holds the tools plugin's outcomes (its
	// trusted-facts gate and its selection) recorded before Replay created
	// its record; startRouterReplay appends them.
	pendingToolsOutcomes []routerreplay.Outcome
	// ApprovalReview is the agent approval review this request carries, seen
	// at ingress and given its verdict from the response. Observational only:
	// nothing routes, authorizes or masks on it.
	ApprovalReview        *routerreplay.Review
	approvalReviewSettled bool
	// AgentTurn is the Codex turn the request belongs to, read from its turn
	// metadata at ingress. Replay records it; protection and the agent signal
	// read its session and thread when no header carries them.
	AgentTurn codexreview.Turn
	// SessionTitleRequest marks the side request a harness sends to name its
	// session, and sessionName is the name its answer gave. Observational
	// only, like ApprovalReview.
	SessionTitleRequest bool
	sessionName         string
	// titleSession is the run a Codex title thread was matched to, whose
	// first prompt it titles.
	titleSession string
	// cancelAbandonedWork stops request-scoped background work if the response
	// ends early. Completed responses allow that work to finish on its own.
	cancelAbandonedWork      context.CancelFunc
	responseComplete         bool
	bufferedResponseComplete bool

	// Looper context
	LooperRequest   bool                  // True only for a request-graph hop: in process, or token-authenticated
	Hop             *routing.Hop          // The routing context of a hop served in process
	replayRunParent *replayRunParent      // The client request a hop is made for
	LooperIteration int                   // The iteration number if this is a looper request
	LooperLogprobs  *looperLogprobOptions // Native Chat evidence requested by an authenticated internal hop
	// LooperTrace is what the Looper's execution reports in x-vsr-trace.
	LooperTrace *looperTrace
	// ToolsSelection is what the tools plugin's selection did, for
	// x-vsr-trace.
	ToolsSelection            *toolsSelection
	LooperStreamingActive     bool              // True when a native streaming final stage is dispatched through Envoy
	LooperTargetModel         string            // Physical target model executing the streamed final stage
	LooperIntermediateUsage   looper.TokenUsage // Token usage accumulated from intermediate panel/analysis stages
	LooperExecutionTrace      any               // Execution trace from intermediate stages (e.g. *looper.FusionTrace, *workflowTrace, []RoundResponse)
	LooperModelsUsed          []string          // All model identifiers dispatched across intermediate and final streaming stages
	LooperIterations          int               // Total looper call/iteration count including dispatched final streaming stage
	LooperAuditedOutputTokens int               // Estimated output tokens audited from SSE deltas before disconnect
	LooperUsageSettled        bool              // True once terminal or aborted Looper streaming usage has been settled

	// ListenerModels, when set, are the only request models the listener the
	// client request arrived on accepts.
	ListenerModels routing.ListenerModels
	// GatewayListener is the listener an Envoy gateway received the request
	// on, from x-vsr-listener on the ext_proc stream; empty when it names
	// none, and always empty for an in-process session.
	GatewayListener string
	// APIPath, when set, reads the request's path under the API prefixes of the
	// listener it arrived on, so a prefix mounts an API only there.
	APIPath func(path string) string
	// UnservedModelRoute, when set, is the model a request naming a model
	// the listener does not accept or the Router does not serve is routed
	// as, and RequestedModel the name such a request gave.
	UnservedModelRoute string
	RequestedModel     string

	// SourceFormat and SemanticRequest are the authoritative public protocol
	// contract and neutral request.
	SourceFormat    llmprotocol.WireFormat
	TargetFormat    llmprotocol.WireFormat
	SemanticRequest *llmprotocol.Request
	// FallbackRequest preserves the input before candidate-specific compression.
	FallbackRequest          *llmprotocol.Request
	fallbackNeedsCompression bool
	// firstDispatch has what the client asked for before anything was written for a
	// model. Every model that is asked after the first one starts from that.
	firstDispatch            *providerDispatch
	OriginalContextHistory   *contextcompression.HistorySnapshot
	ContextRequestIR         *contextcompression.RequestIR
	ContextHistorySteps      []contextcompression.TransformationStep
	ProtectedContextMessages map[int]contextcompression.Protection
	SemanticResponse         *llmprotocol.Response
	// PrimaryOutputDigest hashes the answer the selected model produced, taken
	// before any response-stage plugin rewrites it. A body warning prepends
	// router text to SemanticResponse in place, so hashing that later would
	// attribute the warning to the model and stop the digest comparing with a
	// shadow arm's.
	PrimaryOutputDigest      string
	PrimaryOutputChars       int
	PrimaryOutputStop        llmprotocol.StopReason
	ProtocolEnvelope         llmprotocol.Envelope
	ResponseEnvelope         llmprotocol.Envelope
	ResponseBodyNeedsRewrite bool // The decoded client wire differs from the provider body.
	ProtocolDiagnostics      llmprotocol.Diagnostics
	replyLosses              llmprotocol.Diagnostics // what the client misses of the reply at hand if the Router renders it (appendReplyLosses)
	ResponseVendor           llmprotocol.ResponseVendor
	ResponseUnknownFields    bool // Upstream response carried members its wire contract does not declare
	// ResponseClientBodyReplayed is set by the client-facing encodeClientResponse
	// call. It is true when that call replayed the envelope's upstream bytes (a
	// pristine same-format forward or an in-place patch such as the answer
	// separator trim) rather than rendering a fresh wire body from the neutral
	// response, so the result may still carry members the wire contract does
	// not declare.
	ResponseClientBodyReplayed bool
	ImmediateProtocolError     *llmprotocol.ProtocolError
	ImmediateResponseEncoded   bool

	// Masking is the request-scoped placeholder allocator: created on the
	// first masked dispatch, never persisted, logged or shared (D5).
	Masking      *masking.Allocator
	maskingScans maskingScanCache

	// RAG (Retrieval-Augmented Generation) tracking
	RAGRetrievedContext string  // Retrieved context of the context plugin's rag source
	RAGBackend          string  // Backend used for retrieval ("milvus", "external_api", "hybrid", ...)
	RAGSimilarityScore  float32 // Best similarity of the documents kept
	RAGRetrievalLatency float64 // Retrieval latency in seconds
	RAGToolCallIDs      map[string]struct{}
	// contextPrefixBlocks counts the system-prompt blocks the context plugin
	// prepended, so each source's lands after the ones before it.
	contextPrefixBlocks int

	// Memory retrieval tracking
	// Stores formatted memory context to be injected after system prompt
	MemoryContext        string // Formatted memory context (empty if no memories retrieved)
	MemoryBackend        string
	MemoryStatus         string
	MemoryReason         string
	MemoryFallbackReason string
	MemoryFailOpen       bool
	MemoryResultCount    int
	MemoryToolCallIDs    map[string]struct{}

	// PluginBackendModel is the model selected before plugins run, and
	// PluginSkips lists the plugins that capability gating kept from running.
	PluginBackendModel string
	PluginSkips        []pluginSkip

	// RequestAutoStore snapshots the client's memory persistence override before
	// provider preparation removes router controls. Nil uses configured defaults.
	RequestAutoStore *bool
	// routeOutputLimit reports that the client named no output limit, so the
	// one its request goes out with is the route's.
	routeOutputLimit bool
	// unstatedReasoningOutputLimit snapshots the output limit of a client
	// request that states no reasoning preference, before dispatch sets the
	// reasoning controls; see outputBudgetTurnsReasoningOff.
	unstatedReasoningOutputLimit *int64
	// unstatedReasoningStopSequences snapshots whether such a request sets
	// stop sequences; see stopSequencesTurnReasoningOff.
	unstatedReasoningStopSequences bool

	ContextCompressionTargetTokens *int
	ContextCompressionRecoveryKeys []string
	ContextCompressionStrategy     string
	ContextCompressionBudgetMode   string
	ContextCompressionTokenSource  string
	ContextCompressionTrigger      string
	ContextCompressionRevision     string
	ContextCompressionQuality      string
	ContextCompressionFallback     string
	ContextCompressionCostSaved    float64

	// RateLimitCtx is retained for the existing optional data-plane limiter.
	// Protocol codecs never read or mutate admission state.
	RateLimitCtx         *ratelimit.Context
	rateLimitReservation *ratelimit.Reservation
	immediateCharges     ratelimit.LocalCharges

	// Retention is a deep-clone snapshot of the matched Decision's retention
	// attribute. The clone owns its own pointer fields so that any later
	// mutation does not poison the read-only config tree. nil means the
	// matched decision declares no retention.
	Retention *config.DecisionRetention
	// RetentionOutcome is the provider-neutral backend acknowledgement receipt.
	// It is explicit when no adapter is available and never claims enforcement.
	RetentionOutcome *retention.Outcome
}

// embeddingContext returns the request-scoped context for outbound embedding
// calls, so a client disconnect cancels in-flight remote embedding RPCs.
func (ctx *RequestContext) embeddingContext() context.Context {
	if ctx == nil || ctx.TraceContext == nil {
		return context.Background()
	}
	return ctx.TraceContext
}

// HasPersonalizedContext returns true if the request/response is tainted with user-specific
// context (RAG, memory, PII) that should prevent caching the response.
// The second return value is the canonical reason for observability (metrics/tracing).
//
// Note: VSRInjectedSystemPrompt is intentionally excluded. System prompts are
// per-decision, not per-user — all users hitting the same decision get the same
// system prompt, so the response is not "personalized" in the cross-user-leak sense.
func (ctx *RequestContext) HasPersonalizedContext() (bool, string) {
	if ctx == nil {
		return false, ""
	}
	if ctx.RAGRetrievedContext != "" {
		return true, "rag_context"
	}
	if ctx.MemoryContext != "" {
		return true, "memory_context"
	}
	if ctx.PIIDetected {
		return true, "pii_detected"
	}
	return false, ""
}
