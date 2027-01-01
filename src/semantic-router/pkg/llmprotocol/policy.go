package llmprotocol

import (
	"encoding/json"
	"slices"
)

type UnknownFieldPolicy string

const (
	UnknownReject             UnknownFieldPolicy = "reject"
	UnknownPreserveSameFormat UnknownFieldPolicy = "preserve_same_format"
)

type LossyPolicy string

const (
	LossyReject              LossyPolicy = "reject"
	LossyAllowWithDiagnostic LossyPolicy = "allow_with_diagnostic"
)

// LossyFieldToolResultError names the Anthropic tool-result failure flag, which
// OpenAI request formats cannot carry.
const LossyFieldToolResultError = "tool_result.is_error"

// LossyFieldSystemMessageRole names the role of system and developer
// messages, which ProjectSystemMessages sends a Chat backend as one leading
// system message and, inside the conversation, as user text.
const LossyFieldSystemMessageRole = "messages[].role"

// LossyFieldUnreadableFile names files in the conversation when the selected
// model declares no file input. Accepting the loss sends each such file as a
// short note, which ProjectUnreadableFiles writes.
const LossyFieldUnreadableFile = "content.file"

// LossyFieldToolDeferLoading names a tool's request to be loaded on demand
// through the provider's tool search. Accepting the loss sends the tool with its
// full definition, as a backend without tool search would see it.
const LossyFieldToolDeferLoading = "tools.defer_loading"

// LossyFieldReasoningSignature names the signature an Anthropic backend puts
// on its thinking, which Chat Completions and Responses clients cannot carry.
const LossyFieldReasoningSignature = "reasoning.signature"

// LossyFieldReasoningBudget names a neutral Chat reasoning budget sent to a
// provider that cannot honor it.
const LossyFieldReasoningBudget = "reasoning_budget_tokens"

// LossyFieldStore names a request's store: true, which asks the provider to
// keep the completion. Accepting the loss sends the request without it to a
// backend whose wire format keeps no completions, which ProjectUnstoredRequest
// writes.
const LossyFieldStore = "store"

// LossyFieldWebSearchTool names a request's web search tool: OpenAI's hosted
// one, which Codex declares on every call unless web search is off, or
// Anthropic's. A backend that runs either vendor's search receives it as its
// own; accepting the loss sends any other backend the request without it, so
// the model answers without searching.
const LossyFieldWebSearchTool = "tools.web_search"

// LossyFieldCustomToolFormat names the grammar of a free-form custom tool,
// such as Codex's apply_patch and code mode's exec. A Messages backend takes a
// custom tool as a function with one string input and cannot hold that input
// to the grammar. Accepting the loss sends the grammar in the input's
// description instead.
const LossyFieldCustomToolFormat = "tools.custom.format"

// OptInLossyFields lists the losses an operator may accept while every other
// lossy translation keeps failing closed.
func OptInLossyFields() []string {
	return []string{LossyFieldToolResultError, LossyFieldSystemMessageRole, LossyFieldUnreadableFile, LossyFieldToolDeferLoading, LossyFieldReasoningSignature, LossyFieldReasoningBudget, LossyFieldStore, LossyFieldWebSearchTool, LossyFieldCustomToolFormat}
}

// OptInHint is what a refusal of field adds when an operator may accept that
// loss: the settings that list it. It is empty for every other field.
func OptInHint(field string) string {
	if !slices.Contains(OptInLossyFields(), field) {
		return ""
	}
	return "; an operator can accept this loss by listing " + field + " in global.router.allow_lossy_translation" +
		" or, for an entrypoint that sets its own list, in that entrypoint's allow_lossy_translation"
}

type MissingIDPolicy string

const (
	MissingIDReject         MissingIDPolicy = "reject"
	MissingIDGenerateStable MissingIDPolicy = "generate_stable"
)

type SourcePreservationPolicy string

const (
	SourceDisabled          SourcePreservationPolicy = "disabled"
	SourceBoundedSameFormat SourcePreservationPolicy = "bounded_same_format"
)

// ResponseVendor identifies a provider whose failures arrive in an envelope
// other than its wire format's canonical error object. The backend's provider
// type selects it; members a wire contract does not declare are tolerated for
// every backend and need no vendor.
type ResponseVendor string

// ResponseVendorCloudflare decodes Cloudflare Workers AI failures: a top-level
// errors[] array with Workers AI's own integral codes instead of the canonical
// OpenAI error object.
const ResponseVendorCloudflare ResponseVendor = "cloudflare"

// ResponseVendorSnowflake decodes Snowflake Cortex AI failures: a flat object
// carrying the vendor's own string code instead of the canonical OpenAI error
// object. Accepted responses use the canonical contract.
const ResponseVendorSnowflake ResponseVendor = "snowflake"

// ResponseVendorOpenRouter decodes OpenRouter failures: the canonical OpenAI
// error object without a type, plus a provider metadata object and a
// top-level user_id. Accepted responses use the canonical contract.
const ResponseVendorOpenRouter ResponseVendor = "openrouter"

type Policy struct {
	UnknownFields      UnknownFieldPolicy
	LossyFeatures      LossyPolicy
	MissingStableIDs   MissingIDPolicy
	SourcePreservation SourcePreservationPolicy
	Limits             Limits
	// ResponseVendor selects a provider's own failure envelope at the response
	// boundary. Empty decodes the wire format's canonical error object.
	ResponseVendor ResponseVendor
	// RejectUnknownUpstreamFields fails an upstream response, stream frame or
	// error envelope that carries a member its wire contract does not declare,
	// instead of dropping and reporting the member. Conformance tests set it so
	// the Router's own fixtures and provider simulator cannot drift from the
	// modelled contracts. The Router never sets it, and configuration cannot
	// reach it.
	RejectUnknownUpstreamFields bool
	// ProviderStopSequences lets a decoder report a provider's non-standard
	// matched stop sequence (vLLM's choices[].stop_reason) as a stop_sequence
	// terminal. TranslateResponse and NewStreamWithMutation set it only when
	// the target wire format can carry a matched stop sequence.
	ProviderStopSequences bool
	// RequestOutputLimit is the output token limit the backend received with
	// the request whose reply this policy decodes, 0 when the request set
	// none. A reply that stopped for its tool calls once its output reached
	// the limit decodes as stopped at the limit (ToolCallStopAtOutputLimit).
	RequestOutputLimit int64
	// SummarizedThinking says that the request whose reply this policy decodes
	// asked a Messages backend for a summary, so that is what a thinking block
	// holds, and not the model's own words.
	SummarizedThinking bool
	// AllowedLossyFields are translated with a diagnostic even under
	// LossyReject. Entries come from OptInLossyFields.
	AllowedLossyFields []string
	// AllowedRequestExtensions names top-level request members the wire
	// format does not declare that the Router nevertheless captures at
	// ingress and merges back on same-format dispatch. Entries come from
	// operator configuration; every member not listed keeps failing closed.
	AllowedRequestExtensions []string
}

type Limits struct {
	BodyBytes int
	// SourceEnvelopeBytes is deliberately independent from BodyBytes. Source
	// preservation is optional fidelity state and must never cause a second
	// copy of a large accepted request or response.
	SourceEnvelopeBytes  int
	ModelBytes           int
	Instructions         int
	Messages             int
	Candidates           int
	Alternatives         int
	OutputItems          int
	ContentBlocks        int
	Citations            int
	CitationURLBytes     int
	CitationTitleBytes   int
	JSONDepth            int
	ToolResultDepth      int
	Tools                int
	ToolNameBytes        int
	ToolDescriptionBytes int
	IdentifierBytes      int
	// ToolCallIDBytes bounds a tool call's ID and the call ID of its result.
	// A gateway can carry provider state in the ID, such as Gemini's thought
	// signature, which outgrows IdentifierBytes.
	ToolCallIDBytes      int
	SchemaBytes          int
	MetadataBytes        int
	MetadataEntries      int
	MetadataKeyBytes     int
	MetadataValueBytes   int
	ToolArgumentsBytes   int
	ReasoningEffortBytes int
	StopSequences        int
	StopBytes            int
	LogitBiasEntries     int
	TextBytes            int
	MediaReferenceBytes  int
	MediaDataBytes       int
	SSEFrameBytes        int
	UnfinishedArguments  int
	Events               int
	Diagnostics          int
	// RequestExtensionBytes bounds the total captured extension member
	// value bytes; RequestExtensionMembers bounds their count.
	RequestExtensionBytes   int
	RequestExtensionMembers int
}

// MaxRequestTools is the most tools a request may declare for the codecs to
// decode it at all. The Router admits fewer, as many as its configuration
// allows (config.DefaultMaxToolsPerRequest unless set).
const MaxRequestTools = 4096

func DefaultPolicy() Policy {
	return Policy{
		UnknownFields: UnknownReject, LossyFeatures: LossyReject,
		MissingStableIDs:   MissingIDGenerateStable,
		SourcePreservation: SourceBoundedSameFormat,
		Limits: Limits{
			BodyBytes: 64 << 20, SourceEnvelopeBytes: 256 << 10,
			ModelBytes: 1024, Instructions: 256, Messages: 4096, Candidates: 32,
			Alternatives: 32, OutputItems: 4096, ContentBlocks: 16_384,
			Citations: 256, CitationURLBytes: 16 << 10, CitationTitleBytes: 16 << 10,
			JSONDepth: 128, ToolResultDepth: 8,
			Tools: MaxRequestTools, ToolNameBytes: 256, ToolDescriptionBytes: 256 << 10,
			IdentifierBytes: 1024, ToolCallIDBytes: 256 << 10, SchemaBytes: 4 << 20, MetadataBytes: 64 << 10,
			MetadataEntries: 256, MetadataKeyBytes: 256, MetadataValueBytes: 8 << 10,
			ToolArgumentsBytes: 4 << 20, ReasoningEffortBytes: 32,
			StopSequences: 16, StopBytes: 64 << 10, LogitBiasEntries: 16_384, TextBytes: 16 << 20,
			MediaReferenceBytes: 16 << 10, MediaDataBytes: 48 << 20,
			SSEFrameBytes: 1 << 20, UnfinishedArguments: 4 << 20,
			Events: 1_000_000, Diagnostics: 64,
			RequestExtensionBytes: 256 << 10, RequestExtensionMembers: 16,
		},
	}
}

type DiagnosticAction string

const (
	DiagnosticDropped      DiagnosticAction = "dropped"
	DiagnosticApproximated DiagnosticAction = "approximated"
	DiagnosticGenerated    DiagnosticAction = "generated"
	DiagnosticTruncated    DiagnosticAction = "truncated"
)

type Diagnostic struct {
	Source WireFormat
	Target WireFormat
	Field  string
	Action DiagnosticAction
	Reason string
}

// Diagnostics say what a client or a provider does not get of what the other
// sent, or gets changed. A member that is null or empty was not there, and one
// that only describes a reply is not missed: who served it and how fast, what
// the request had set, how its usage splits.
type Diagnostics []Diagnostic

// ResponseRenderContext is bounded request context that a response wire
// contract may echo. It is not model output and must never be retained as
// provider state.
type ResponseRenderContext struct {
	PreviousResponseID string
	// RequestEcho is a JSON object of the request members, as the client sent
	// them, that the request format's response object repeats. The request
	// codec writes it, and only the same format's response encoder reads it.
	RequestEcho json.RawMessage
}

// Envelope is bounded, ephemeral wire fidelity and rendering state. It must
// never be serialized into logs, snapshots, YAML, or usage records.
type Envelope struct {
	Format                   WireFormat
	Generation               uint64
	Request                  []byte
	Response                 []byte
	ResponseReencodeRequired bool // Provider decorations must not be replayed to a same-format client.
	// UndeclaredMembers says that the reply carries values in members its wire
	// contract does not declare. Its bytes are then not canonical: a caller that
	// keeps the reply for other clients stores the canonical encoding instead.
	UndeclaredMembers bool
	SourceStop        string
	ResponseRender    ResponseRenderContext
	// OutputLimitField is the member a Chat request set its output limit with,
	// max_tokens or max_completion_tokens, so an error about the limit names
	// the one the client sent.
	OutputLimitField string
	// RequestPassthrough carries top-level request fields that the neutral
	// contract does not model. It lets a same-format encoder forward fields
	// such as logprobs or provider-specific extensions after a semantic
	// mutation changed the request generation. It is request-only state.
	// Per-message unknown fields are not held here: they ride the neutral
	// messages themselves (Message.Unknown) so reordering mutations cannot
	// detach them from their message.
	RequestPassthrough map[string]json.RawMessage
	// ResponsePassthrough carries top-level provider response fields that the
	// neutral contract does not model, plus modelled execution fields it only
	// observes as null. A same-format encode that must re-render the response
	// (provider decorations, response-id rewrite) merges them back; an
	// unchanged response replays its source bytes and never consults them.
	ResponsePassthrough map[string]json.RawMessage
}

// RequestCarriesMessagePassthrough reports whether any request message or
// instruction still holds captured unknown fields. Same-format encoding
// merges them back; translating such a request across formats must fail
// loudly instead of silently erasing them.
func RequestCarriesMessagePassthrough(request Request) bool {
	for _, instruction := range request.Instructions {
		if len(instruction.Unknown) > 0 {
			return true
		}
	}
	for _, message := range request.Messages {
		if len(message.Unknown) > 0 {
			return true
		}
	}
	return false
}

func (envelope Envelope) CanReplay(format WireFormat, generation uint64, policy Policy, response bool) bool {
	if policy.SourcePreservation != SourceBoundedSameFormat || envelope.Format != format ||
		envelope.Generation == 0 || envelope.Generation != generation {
		return false
	}
	if response {
		if envelope.ResponseReencodeRequired {
			return false
		}
		if envelope.ResponseRender.PreviousResponseID != "" || len(envelope.ResponseRender.RequestEcho) > 0 {
			return false
		}
		return len(envelope.Response) > 0
	}
	return len(envelope.Request) > 0
}
