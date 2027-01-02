// Package llmprotocol defines the protocol-neutral semantic contract used by
// inference ingress, routing, backend dispatch, streaming, and accounting.
// Wire JSON belongs to codecs; it must not leak into this package.
package llmprotocol

import (
	"encoding/json"
	"math"
	"slices"
	"time"
)

// WireFormat is a stable wire contract identifier, not a provider product.
type WireFormat string

// Values of Request.Truncation. Only TruncationAuto needs the target to keep
// conversation state; TruncationDisabled is the default and drops nothing.
const (
	TruncationDisabled = "disabled"
	TruncationAuto     = "auto"
)

const (
	OpenAIChatV1        WireFormat = "openai.chat.v1"
	OpenAIResponsesV1   WireFormat = "openai.responses.v1"
	AnthropicMessagesV1 WireFormat = "anthropic.messages.v1"
	// OpenAIImagesV1 is the DALL-E-compatible image-generation dialect exposed
	// by diffusion-style backends (e.g. vLLM-Omni image servers). It is a
	// sink dialect: a responses hosted image_generation request is re-encoded
	// to /v1/images/generations, and the generated image is decoded back into
	// the protocol-neutral GeneratedImage output item.
	OpenAIImagesV1 WireFormat = "openai.images.v1"
	// OpenAIImageEditsV1 is the OpenAI image-edit multipart dialect
	// (POST /v1/images/edits) served by diffusion edit backends such as
	// vLLM-Omni Qwen-Image-Edit.
	OpenAIImageEditsV1 WireFormat = "openai.image_edits.v1"
	// OpenAISpeechV1 is the OpenAI Speech API dialect (POST /v1/audio/speech)
	// served by TTS backends such as vLLM-Omni. It is a sink dialect: the
	// router reads the input text and forwards the other request fields, and
	// the audio response bypasses the neutral response.
	OpenAISpeechV1 WireFormat = "openai.speech.v1"
)

// APIName is the API a wire format serves, as clients and operators call it;
// the identifier itself is not client-facing.
func (format WireFormat) APIName() string {
	switch format {
	case OpenAIChatV1:
		return "Chat Completions"
	case OpenAIResponsesV1:
		return "Responses"
	case AnthropicMessagesV1:
		return "Anthropic Messages"
	case OpenAIImagesV1:
		return "Images"
	case OpenAIImageEditsV1:
		return "Image Edits"
	default:
		return string(format)
	}
}

type Role string

const (
	RoleSystem    Role = "system"
	RoleDeveloper Role = "developer"
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
	RoleTool      Role = "tool"
)

type ContentKind string

// ReasoningScope preserves whether a provider exposed full reasoning text,
// a user-facing summary, or opaque redacted state. An empty scope means the
// source format did not make that distinction; codecs must not guess that
// unspecified reasoning is a summary.
type ReasoningScope string

const (
	ContentText       ContentKind = "text"
	ContentRefusal    ContentKind = "refusal"
	ContentImage      ContentKind = "image"
	ContentAudio      ContentKind = "audio"
	ContentVideo      ContentKind = "video"
	ContentFile       ContentKind = "file"
	ContentToolCall   ContentKind = "tool_call"
	ContentToolResult ContentKind = "tool_result"
	ContentReasoning  ContentKind = "reasoning"
	// ContentGeneratedImage represents one image-generation operation and its
	// result. It is intentionally distinct from ContentImage: the latter is an
	// image supplied as model input, while this kind preserves the lifecycle of
	// a model-hosted image generation tool.
	ContentGeneratedImage ContentKind = "generated_image"
	// ContentServerTool is a call or a result of a tool the provider runs
	// itself, such as Anthropic's web search. Raw holds the block as the
	// provider wrote it, which only the same wire format can carry.
	ContentServerTool ContentKind = "server_tool"
)

const (
	ReasoningScopeText    ReasoningScope = "text"
	ReasoningScopeSummary ReasoningScope = "summary"
	// ReasoningScopeRedacted marks opaque reasoning that the provider hid. Its
	// payload lives in Signature and has no text-only approximation, so only a
	// wire format that can carry the same opacity may accept it.
	ReasoningScopeRedacted ReasoningScope = "redacted"
)

// Content is one ordered semantic block. Fields are closed by Kind. Data and
// references are never fetched by a codec.
type Content struct {
	Kind           ContentKind
	Text           string
	Citations      []Citation
	Cache          *CacheDirective
	MediaType      string
	URL            string
	Data           string
	FileID         string
	Filename       string
	Detail         string
	ToolCall       *ToolCall
	ToolResult     *ToolResult
	GeneratedImage *GeneratedImage
	Signature      string
	Reasoning      ReasoningScope
	// ReasoningDetail is a typed continuity block, distinct from display text.
	// Its identity and opaque payload must survive routing and tool turns.
	ReasoningDetail *ReasoningDetail
	// Raw is a ContentServerTool block as written, and for text the
	// citations a server tool attached to it, as a JSON array. Neither has a
	// neutral form, so only the wire format they came from carries them.
	Raw json.RawMessage `json:",omitempty"`
	// RawFormat is the wire format a ContentServerTool block is written in.
	// Empty is Anthropic Messages, whose server tools were the first carried.
	RawFormat WireFormat `json:",omitempty"`
	// ToolReference is the deferred tool that an Anthropic tool_reference block
	// names. Text holds the name too, for a backend without such blocks
	// (ProjectConversationChanges).
	ToolReference string `json:",omitempty"`
}

// CacheDirective marks a request block or tool definition as an explicit
// prompt-cache boundary. It is semantic request state rather than an opaque
// provider extension, so same-format routing mutations cannot silently erase
// it. A target format without cache directives must reject the translation
// unless a narrow cross-format projection reports the omitted boundaries.
type CacheDirective struct {
	Type string
	TTL  string
}

// Citation is bounded, protocol-neutral attribution attached to a text block.
// Offsets are Unicode code-point indexes into Content.Text.
type Citation struct {
	URL        string
	Title      string
	StartIndex int64
	EndIndex   int64
}

type Message struct {
	ID      string
	Role    Role
	Content []Content
	// ReasoningEffort is the effort from this system message on: Anthropic's
	// per-message output_config.effort, OpenAI's configuration_update.
	ReasoningEffort string
	Name            string // Chat Completions participant name; formats without one drop it.
	// Phase is the Responses label of an assistant message: commentary or
	// final_answer. Formats without one drop it.
	Phase MessagePhase `json:",omitempty"`
	// WithToolResults marks user content the client sent in the same message
	// as tool results, which decoding splits into a message of its own: text
	// next to an Anthropic tool_result block. Decoding also sets it on a
	// ToolResultMedia message. It continues the tool loop rather than
	// starting a user turn. It is not a wire field.
	WithToolResults bool `json:",omitempty"`
	// ToolResultMedia marks a user message that only carries a tool result's
	// media: a client whose format cannot put an image or a file in a tool
	// result sends it in a user message right after the tool results
	// (MarkToolResultMedia). Its text is the client's label for the media,
	// not the user's, and it opens no turn. It is not a wire field.
	ToolResultMedia bool `json:",omitempty"`
	// SourcePosition is the client message this one was decoded from, counted
	// from one, so a refusal can name the client's own field. Only Anthropic
	// Messages decoding sets it; zero means unknown, as for a message the
	// Router added. It is not a wire field.
	SourcePosition int `json:",omitempty"`
	// ToolChanges are the tool_addition and tool_removal blocks of an Anthropic
	// system message: this one's own, or those of a system message with nothing
	// else in it, which stood right after this message
	// (ProjectConversationChanges).
	ToolChanges []ToolChange `json:",omitempty"`
	// JoiningTools names those of Request.Tools that join the conversation right
	// after this message, for a Responses backend that takes an additional_tools
	// item there (ConversationForms.AdditionalTools). A backend projection sets it.
	JoiningTools []string `json:",omitempty"`
	// ClearAt is when a turn-scoped Anthropic system message stops being read:
	// next_user_message, or never.
	ClearAt string `json:",omitempty"`
	// ExtraContent is the Chat extra_content object of an assistant message a
	// client sends back. Gemini puts the thought signature of a text answer
	// there. Like ToolCall.ExtraContent, it is no part of the conversation.
	ExtraContent json.RawMessage `json:"-"`
}

type InstructionBlock struct {
	Role    Role
	Content []Content
	Name    string // Chat Completions participant name; formats without one drop it.
	// Position is how many conversation messages came before the instruction
	// where the client sent it, zero for one that leads the conversation.
	// Chat and Responses decoding keep later instructions in Messages; an
	// instruction explicitly positioned here is also supported by the system
	// message projection. Code that inserts or removes messages keeps it with InsertMessages and
	// KeepInstructionPositions. It is not a wire field.
	Position int `json:",omitempty"`
}

type ToolCall struct {
	// Kind is empty for a function call. A custom call carries the model's
	// free-form input in Arguments instead of a JSON object.
	Kind ToolKind
	// KindKnown distinguishes a streamed function declaration from an early
	// fragment that has not yet declared its kind. It is not a wire field.
	KindKnown bool `json:"-"`
	ID        string
	Name      string
	Arguments string
	// Namespace is the Responses namespace the client knows the tool under, and
	// Name is then the tool's name inside it. A backend receives it only where
	// the request keeps namespaces; others get the flat name of the tool.
	Namespace string
	// ExtraContent is the Chat extra_content object a provider put on the call,
	// where Gemini puts its thought signature. It is provider state and no part
	// of the conversation, so whatever serializes a neutral request or response,
	// such as a cache identity or a token count, leaves it out.
	ExtraContent json.RawMessage `json:"-"`
}

// HasExtraContent reports whether ExtraContent says anything. A stream can open
// a call with an empty object, {} or {"google":{}}, and bring the signature in
// a later chunk, and a client can keep the empty one.
func (call ToolCall) HasExtraContent() bool {
	var object map[string]any
	return len(call.ExtraContent) > 0 && json.Unmarshal(call.ExtraContent, &object) == nil && saysAnything(object)
}

func saysAnything(value any) bool {
	switch value := value.(type) {
	case nil:
		return false
	case string:
		return value != ""
	case map[string]any:
		for _, member := range value {
			if saysAnything(member) {
				return true
			}
		}
		return false
	case []any:
		return slices.ContainsFunc(value, saysAnything)
	}
	return true
}

type ToolResult struct {
	// Kind preserves the call's wire kind when a Responses tool output is
	// supplied without its call (for example with previous_response_id).
	Kind    ToolKind
	CallID  string
	Content []Content
	IsError *bool
	// DeferredLink means the referenced call belongs to retained conversation
	// state identified by PreviousResponseID instead of this request body. It is
	// semantic validation state and is never accepted without that continuation
	// reference.
	DeferredLink bool
}

// ToolKind separates JSON Schema function tools, the empty kind, from OpenAI
// custom tools, which take free-form text that a grammar may constrain.
type ToolKind string

const ToolKindCustom ToolKind = "custom"

// ToolKindServer is a tool its provider defines, such as Anthropic's
// web_search_20250305 or OpenAI's hosted web_search. Raw holds the definition
// as the client sent it, in RawFormat.
const ToolKindServer ToolKind = "server"

type Tool struct {
	Kind        ToolKind
	Name        string
	Description string
	Strict      *bool
	InputSchema json.RawMessage
	// CustomFormat constrains a custom tool's input. Nil means unconstrained text.
	CustomFormat *CustomToolFormat
	Cache        *CacheDirective
	// Namespace and LocalName record where a tool flattened from a Responses
	// namespace came from. Name holds the flat name a backend receives unless
	// the request keeps namespaces. Description then begins with the
	// namespace's own, NamespaceDescription.
	Namespace            string
	LocalName            string
	NamespaceDescription string
	// Raw is a ToolKindServer definition as sent, in the source wire format.
	Raw json.RawMessage `json:",omitempty"`
	// RawFormat is the wire format Raw is written in. Empty is Anthropic
	// Messages, whose server tools were the first carried.
	RawFormat WireFormat `json:",omitempty"`
	// InputItem is the 1-based index in Request.InputToolItems of the
	// additional_tools item that declared the tool, 0 for a top-level tool.
	InputItem int `json:",omitempty"`
	// Replaced is the top-level definition of the same name that this later
	// one takes the place of, which a backend that receives the items in place
	// still receives among the top-level tools.
	Replaced *Tool `json:",omitempty"`
	// DeferLoading keeps an Anthropic tool out of the model's sight until a tool
	// search or a system message names it (ProjectConversationChanges).
	DeferLoading bool `json:",omitempty"`
}

type CustomToolFormat struct {
	Syntax     string
	Definition string
}

type ToolChoiceMode string

const (
	ToolChoiceAuto            ToolChoiceMode = "auto"
	ToolChoiceNone            ToolChoiceMode = "none"
	ToolChoiceRequired        ToolChoiceMode = "required"
	ToolChoiceNamed           ToolChoiceMode = "named"
	ToolChoiceImageGeneration ToolChoiceMode = "image_generation"
)

type ToolChoice struct {
	Mode ToolChoiceMode
	Name string
	// Kind distinguishes a named free-form custom tool from a function.
	Kind ToolKind
}

type OutputFormatKind string

const (
	OutputText       OutputFormatKind = "text"
	OutputJSONObject OutputFormatKind = "json_object"
	OutputJSONSchema OutputFormatKind = "json_schema"
)

type OutputFormat struct {
	Kind        OutputFormatKind
	Name        string
	Description string
	Strict      *bool
	Schema      json.RawMessage
}

type ReasoningMode string

const (
	ReasoningModeEnabled  ReasoningMode = "enabled"
	ReasoningModeDisabled ReasoningMode = "disabled"
	ReasoningModeAdaptive ReasoningMode = "adaptive"
	// ReasoningModeBetweenTools is no thinking up front, but updates beside the tool
	// calls. Claude Sonnet 5.5 has it, and for any other model it is adaptive:
	// https://platform.claude.com/docs/en/build-with-claude/thinking/reference/configuration
	ReasoningModeBetweenTools ReasoningMode = "between_tools"
)

type Sampling struct {
	Temperature       *float64
	TopP              *float64
	TopK              *int64 // -1 disables the limit for supporting providers.
	MinP              *float64
	LogitBias         map[string]float64 // Token ID to a bias from -100 to 100.
	RepetitionPenalty *float64
	MaxOutputTokens   *int64
	Seed              *int64
	FrequencyPenalty  *float64
	PresencePenalty   *float64
	Stop              []string

	// AutomaticOutput is router policy, never populated from or encoded onto
	// a provider wire. Retaining it permits recalculation after model reroutes.
	AutomaticOutput      bool
	AutomaticOutputCap   *int64
	AutomaticInputTokens *int64
}

// StreamOptions contains public response-stream preferences. These options
// belong to the client contract rather than model semantics: Router dispatch
// may request additional accounting data from a backend without changing what
// the public stream exposes.
type StreamOptions struct {
	IncludeUsage       *bool
	IncludeObfuscation *bool
}

// TrustedMetadata is populated by the Router after transport authentication.
// Codecs never populate trusted fields from client headers.
type TrustedMetadata struct {
	NamespaceID   string
	ActorID       string
	SubjectID     string
	SessionID     string
	AgentID       string
	TaskID        string
	TurnID        string
	CorrelationID string
	SourceFormat  WireFormat
}

type Request struct {
	Generation      uint64
	Model           string
	Instructions    []InstructionBlock
	Messages        []Message
	Tools           []Tool
	ImageGeneration *ImageGenerationOptions
	// SpeechGeneration is set for a Speech API request. Its presence requires
	// CapabilitySpeechGeneration. The text to speak is the last user message.
	SpeechGeneration  *SpeechGenerationOptions
	ToolChoice        ToolChoice
	ParallelToolCalls *bool
	CandidateCount    *int64
	Sampling          Sampling
	OutputFormat      OutputFormat
	// TextVerbosity is the OpenAI output detail control: low, medium or high.
	TextVerbosity         string
	ReasoningMode         ReasoningMode
	ReasoningEffort       string
	ReasoningBudgetTokens *int64
	// ReasoningSummary asks a Responses provider for a reasoning summary: auto,
	// concise or detailed. A Messages provider is asked in ReasoningDisplay, and
	// Chat Completions cannot ask.
	ReasoningSummary string
	// ReasoningContext tells a Responses provider which turns' reasoning the
	// model reads: auto, current_turn or all_turns. Chat Completions and
	// Messages cannot carry it.
	ReasoningContext string
	// IncludeEncryptedReasoning requests Responses encrypted continuation state.
	IncludeEncryptedReasoning bool
	// IncludeWebSearchSources asks a Responses provider for the sources each
	// hosted web search consulted.
	IncludeWebSearchSources bool
	// ReasoningDisplay controls whether a provider returns summarized reasoning
	// content or only its signed continuation token. It is distinct from whether
	// reasoning itself is enabled.
	ReasoningDisplay string
	// ReasoningPrefixMismatch tells an Anthropic provider what to do with
	// thinking whose prefix is not what it was written after: error or
	// drop_block. Other wire formats report its omission.
	ReasoningPrefixMismatch string
	Stream                  bool
	StreamOptions           StreamOptions
	Metadata                map[string]string
	EndUserID               string
	PreviousResponseID      string
	ConversationID          string
	Truncation              string
	Store                   *bool
	AutoStore               *bool
	Trusted                 TrustedMetadata
	// ChatTemplateKwargs carries provider-specific chat template arguments
	// (e.g. vLLM enable_thinking) opaquely from decode to encode. It is not
	// interpreted by the router.
	ChatTemplateKwargs json.RawMessage
	// ContextManagement carries Anthropic context edits through routing and
	// same-format re-encoding. Other wire formats must reject or report its loss.
	ContextManagement json.RawMessage
	// Safeguards carries the context Claude Code's auto mode sends for
	// Anthropic's server-side classifier review, as sent. Only Anthropic
	// Messages re-encodes it; other wire formats report its omission.
	Safeguards json.RawMessage
	// CacheSalt isolates backend prefix-cache entries; it is never prompt text.
	CacheSalt *string
	// PromptCacheKey is an OpenAI cache-routing hint. It never changes model
	// output, but targets that cannot carry it must reject it, not drop it.
	PromptCacheKey string
	// PromptCacheRetention is an OpenAI prompt-cache retention hint, in_memory
	// or 24h. Like PromptCacheKey it never changes model output.
	PromptCacheRetention string
	// ExtensionFields holds operator-whitelisted top-level request members
	// the wire format does not declare (Policy.AllowedRequestExtensions),
	// captured opaquely at ingress. Same-format dispatch merges them back;
	// crossing formats drops them with a diagnostic. The Router never
	// interprets their values.
	ExtensionFields map[string]json.RawMessage
	// ExtensionFieldsFormat is the wire format the members were captured from.
	ExtensionFieldsFormat WireFormat
	// ToolNameOrigins is decode state that no wire carries. A request that
	// flattened a Responses namespace keeps where each tool name came from, so
	// retained history prepended later is checked against the same names.
	ToolNameOrigins ToolNameOrigins
	// KeepToolNamespaces sends each tool and call flattened from a Responses
	// namespace under that namespace again, to a Responses backend that reads
	// namespaces. A backend projection sets it; no wire carries it.
	KeepToolNamespaces bool
	// BlankReasoning has a Chat request carry a space as the reasoning of a
	// reply that has none, for a backend that refuses a reply without
	// (ReasoningHistoryRequired). A backend projection sets it; no wire carries
	// it.
	BlankReasoning bool
	// InputToolItems are the additional_tools items of a Responses input, as
	// sent. Their tools are among Tools as well, marked with InputItem, so
	// every backend and routing signal sees them. A Responses backend that
	// keeps namespaces receives the items themselves, in place.
	InputToolItems []InputToolItem
	// ToolChanges says how the system messages of a Messages client changed its
	// tools, nil if they did not.
	ToolChanges *ToolChanges `json:",omitempty"`
	// KeepConversationForms are the forms of ToolChanges, of deferred tools and of
	// turn-scoped system messages that the backend takes as the client sent them.
	// A backend projection sets it; no wire carries it.
	KeepConversationForms ConversationForms `json:",omitzero"`
	// KeepMessageEfforts sends the efforts that messages set (Message.
	// ReasoningEffort) to a Responses backend that takes such a change in the
	// conversation. A backend projection sets it; no wire carries it. A Messages
	// backend always gets them.
	KeepMessageEfforts bool `json:",omitempty"`
}

// InputToolItem is a Responses additional_tools input item as sent, and where
// it stood: after Instructions instruction blocks when no message came before
// it, else after Messages messages.
type InputToolItem struct {
	Raw          json.RawMessage
	Instructions int
	Messages     int
	// Names are the flat names of the tools the item declares.
	Names []string
}

type StopReason string

const (
	StopEndTurn       StopReason = "end_turn"
	StopMaxTokens     StopReason = "max_tokens"
	StopSequence      StopReason = "stop_sequence"
	StopToolCall      StopReason = "tool_call"
	StopContentFilter StopReason = "content_filter"
	StopPaused        StopReason = "paused"
	StopContextWindow StopReason = "context_window_exceeded"
	StopCanceled      StopReason = "canceled"
	StopError         StopReason = "error"
	StopUnknown       StopReason = "unknown"
)

type UsageProvenance string

const (
	UsageAuthoritative UsageProvenance = "authoritative"
	UsageDerived       UsageProvenance = "derived"
	UsageEstimated     UsageProvenance = "estimated"
	UsageUnknown       UsageProvenance = "unknown"
)

// TokenCount uses a pointer so absent and an authoritative zero remain
// distinguishable.
type TokenCount struct {
	Value      *int64
	Provenance UsageProvenance
}

type Usage struct {
	State             UsageState
	InputUncached     TokenCount
	InputCacheRead    TokenCount
	InputCacheWrite   TokenCount
	InputCacheWrite5m TokenCount
	InputCacheWrite1h TokenCount
	OutputReasoning   TokenCount
	OutputOther       TokenCount
	InputTotal        TokenCount
	OutputTotal       TokenCount
	Total             TokenCount
	// BilledCost is what the provider charged for the call, as a gateway that
	// bills per call reports it beside the token counts, in the currency it
	// bills in. It is never derived from the token counts; nil when none was
	// reported.
	BilledCost *float64
	// ReportedCharge is what a gateway charged for the call in a unit of its
	// own, as an OpenRouter backend reports usage.cost in credits
	// (ResponseVendorOpenRouter). It is kept apart from BilledCost: no price,
	// budget or client reply reads it. Nil when none was reported.
	ReportedCharge *Charge
}

// Charge is an amount a gateway charged, in the unit it charged in.
type Charge struct {
	Amount float64
	Unit   string
}

// ChargeUnitCredits is the unit of OpenRouter's usage.cost.
const ChargeUnitCredits = "credits"

// ProviderBilledCost reads a provider's reported charge for a call. A
// negative or non-finite amount is no charge the Router can use.
func ProviderBilledCost(amount *float64) *float64 {
	if amount == nil || *amount < 0 || math.IsNaN(*amount) || math.IsInf(*amount, 0) {
		return nil
	}
	value := *amount
	return &value
}

// GatewayCharge reads a gateway's charge for a call in unit, under the same
// rule as ProviderBilledCost. A reported zero is a charge of zero.
func GatewayCharge(amount *float64, unit string) *Charge {
	value := ProviderBilledCost(amount)
	if value == nil {
		return nil
	}
	return &Charge{Amount: *value, Unit: unit}
}

type UsageState string

const (
	UsageAvailable   UsageState = "available"
	UsageUnavailable UsageState = "unknown"
)

type Response struct {
	Generation uint64
	ID         string
	CreatedAt  time.Time
	Model      string
	Output     []OutputItem
	// Alternatives preserves additional, ordered model choices when a source
	// format supports them. A target that cannot represent alternatives must
	// apply the configured lossy policy; it may never silently pick one.
	Alternatives [][]OutputItem
	// AlternativeStopReasons follows Alternatives in order. Chat encoding uses
	// StopReason for any missing or empty entry.
	AlternativeStopReasons []StopReason
	// AlternativeSourceStopReasons follows Alternatives in order, preserving
	// each alternative choice's validated provider finish_reason when present.
	AlternativeSourceStopReasons []string

	StopReason          StopReason
	SourceStopReason    string
	MatchedStopSequence string
	Usage               Usage
	ProviderRequestID   string
	// Reported is what the reply says about who answered it. The Router keeps
	// it for its own records; no encoder writes it into a reply.
	Reported ReportedIdentity
	// Evidence is bounded, protocol-neutral model evidence for Router
	// algorithms. It is never usage evidence and codecs do not publish it unless
	// the target protocol explicitly represents the same semantic field.
	Evidence ResponseEvidence
	Error    *ProtocolError
}

// ReportedIdentity is what a provider's reply says about who answered it: the
// model the reply names and, from a gateway that passes calls on to other
// providers, the provider it names, such as OpenRouter's provider. A field the
// reply leaves out is empty: not reported. A provider a gateway names is its
// claim, not proof of where the call ran.
type ReportedIdentity struct {
	Model    string
	Provider string
}

type ResponseEvidence struct {
	TokenLogprobs []TokenLogprob
}

type TokenLogprob struct {
	Token        string
	Logprob      float64
	Alternatives []TokenLogprobAlternative
}

type TokenLogprobAlternative struct {
	Token   string
	Logprob float64
}

type OutputItem struct {
	ID      string
	Role    Role
	Content []Content
	// Phase is the Responses label of an output message, as Message.Phase.
	Phase MessagePhase `json:",omitempty"`
}

// MessagePhase is how OpenAI's Responses API labels an assistant message:
// commentary for text between tool calls, final_answer for the answer. OpenAI
// asks clients to send the label back, since a model can do worse without it.
type MessagePhase string

const (
	PhaseCommentary  MessagePhase = "commentary"
	PhaseFinalAnswer MessagePhase = "final_answer"
)

func (phase MessagePhase) Valid() bool {
	return phase == PhaseCommentary || phase == PhaseFinalAnswer
}

func Int64(value int64) *int64       { return &value }
func Bool(value bool) *bool          { return &value }
func Float64(value float64) *float64 { return &value }
