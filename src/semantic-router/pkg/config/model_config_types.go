package config

import (
	modelcatalog "github.com/vllm-project/semantic-router/src/semantic-router/pkg/catalog"
)

// GenerationReasoning turns a chat model's reasoning on or off for its
// answers. Family references the shared reasoning-family catalog, which
// says how a request turns reasoning on; a deployment defines no family of
// its own.
type GenerationReasoning struct {
	Family          string `yaml:"family" jsonschema:"required"`
	UseReasoning    *bool  `yaml:"use_reasoning" jsonschema:"required"`
	ReasoningEffort string `yaml:"reasoning_effort,omitempty"`
}

// AdmissionConfig bounds concurrent inference for one Router Model
// deployment. Absent config means no gate and preserves current behavior.
type AdmissionConfig struct {
	MaxConcurrency int    `yaml:"max_concurrency"`
	MaxQueue       int    `yaml:"max_queue,omitempty"`
	QueueTimeoutMs int    `yaml:"queue_timeout_ms,omitempty"`
	OnOverflow     string `yaml:"on_overflow,omitempty"`
}

type VLLMEndpoint struct {
	Name                string `yaml:"name"`
	Address             string `yaml:"address"`
	Port                int    `yaml:"port"`
	Weight              int    `yaml:"weight,omitempty"`
	Type                string `yaml:"type,omitempty"`
	APIKey              string `yaml:"api_key,omitempty" json:"-"`
	ProviderProfileName string `yaml:"provider_profile,omitempty"`
	Model               string `yaml:"model,omitempty"`
	Protocol            string `yaml:"protocol,omitempty"`
	// Telemetry says where the backend's serving engine exposes load metrics;
	// the zero value means the backend has none.
	Telemetry EndpointTelemetry `yaml:"telemetry,omitempty"`
}

type ProviderProfile struct {
	Type               string                          `yaml:"type"`
	Protocol           string                          `yaml:"protocol,omitempty"`
	ReasoningTransport modelcatalog.ReasoningTransport `yaml:"reasoning_transport,omitempty"`
	// ReasoningModes and ReasoningEfforts are catalog-materialized provider API
	// constraints. They are intentionally absent from the public config surface.
	ReasoningModes   []string `yaml:"-"`
	ReasoningEfforts []string `yaml:"-"`
	BaseURL          string   `yaml:"base_url,omitempty"`
	AuthHeader       string   `yaml:"auth_header,omitempty"`
	AuthPrefix       string   `yaml:"auth_prefix,omitempty"`
	// AuthPrefixSet distinguishes an omitted override from an explicit empty
	// prefix after canonical config has been materialized.
	AuthPrefixSet bool              `yaml:"-"`
	ExtraHeaders  map[string]string `yaml:"extra_headers,omitempty"`
	APIVersion    string            `yaml:"api_version,omitempty"`
	ChatPath      string            `yaml:"chat_path,omitempty"`
	// AuthCredential is the backend's credential mode (auth.credential):
	// delegated selects the requesting user's delegated credential as this
	// backend's credential, caller the provider login the client sent; static
	// keys and per-user provider keys are not consulted for either.
	AuthCredential string `yaml:"auth_credential,omitempty"`
	// TLS is how an https backend is verified, its tls block with the default
	// CA applied; nil keeps the system roots and the endpoint's host. Envoy's
	// cluster and the Router's own calls use the same settings.
	TLS *DeploymentTLS `yaml:"tls,omitempty"`
}

// Delegated reports whether the backend takes the requesting user's
// delegated credential instead of a key.
func (p *ProviderProfile) Delegated() bool {
	return p != nil && p.AuthCredential == CredentialDelegated
}

// Caller reports whether the backend takes the client's own provider login
// instead of a key.
func (p *ProviderProfile) Caller() bool {
	return p != nil && p.AuthCredential == CredentialCaller
}

type ModelPricing struct {
	Currency          string   `yaml:"currency,omitempty"`
	PromptPer1M       float64  `yaml:"prompt_per_1m,omitempty"`
	CompletionPer1M   float64  `yaml:"completion_per_1m,omitempty"`
	CachedInputPer1M  *float64 `yaml:"cached_input_per_1m,omitempty"`
	CacheWritePer1M   *float64 `yaml:"cache_write_per_1m,omitempty"`
	CacheWrite1hPer1M *float64 `yaml:"cache_write_1h_per_1m,omitempty"`
}

// UnmarshalYAML reads a written pricing block without a currency as USD, as a
// deployment's is, so a block of zero rates prices a model free instead of
// leaving it for the catalog's list price.
func (p *ModelPricing) UnmarshalYAML(unmarshal func(interface{}) error) error {
	type plain ModelPricing
	if err := unmarshal((*plain)(p)); err != nil {
		return err
	}
	if p.Currency == "" {
		p.Currency = "USD"
	}
	return nil
}

type ModelParams struct {
	Deployment string `yaml:"deployment,omitempty"`
	// Schema is the version of its API the model's backends speak, as the
	// model names it; UpstreamSchema gives the API's default without one.
	Schema             string              `yaml:"schema,omitempty"`
	PreferredEndpoints []string            `yaml:"preferred_endpoints,omitempty"`
	Pricing            ModelPricing        `yaml:"pricing,omitempty"`
	Reliability        ProviderReliability `yaml:"reliability,omitempty"`
	ReasoningFamily    string              `yaml:"reasoning_family,omitempty"`
	// CacheDirectives says that the model's backends read Anthropic's
	// cache_control markers on an API that doesn't define them.
	CacheDirectives bool `yaml:"-" json:"-"`
	// ThoughtSignatures says that they put a thought signature in a tool call's
	// extra_content, as Gemini does, and need it back with the call.
	ThoughtSignatures bool `yaml:"-" json:"-"`
	// ThinkingBlockBinding says that they take thinking.block_binding, which
	// Anthropic's own API does. A gateway in front of a Claude can refuse a
	// request that has it.
	ThinkingBlockBinding bool `yaml:"-" json:"-"`
	// DeferredTools says that they take a Messages client's deferred tools and
	// their references as it sent them, and MidConversationChanges the tool changes
	// in a system message and one that ends by itself as well
	// (llmprotocol.ConversationForms). Anthropic's own API takes all of them.
	DeferredTools          bool `yaml:"-" json:"-"`
	MidConversationChanges bool `yaml:"-" json:"-"`
	// AdditionalTools says that a Responses backend takes an additional_tools item
	// anywhere in the input, where such a tool then joins.
	AdditionalTools bool `yaml:"-" json:"-"`
	// MidConversationEffort says that they take another effort in the middle of a
	// conversation, which leaves the prompt before it cached: OpenAI's
	// configuration_update, Anthropic's per-message output_config.
	MidConversationEffort bool `yaml:"-" json:"-"`
	// ReasoningHistory is what the model's Chat Completions backends do with the
	// reasoning of earlier replies (llmprotocol.ReasoningHistory).
	ReasoningHistory string `yaml:"reasoning_history,omitempty"`
	// SystemMessages is what its Chat Completions and Responses backends do with
	// a system message that is not the first message (llmprotocol.SystemMessages).
	SystemMessages string `yaml:"system_messages,omitempty"`
	// ReasoningEfforts are the only efforts the model's backends take, any if it
	// is empty.
	ReasoningEfforts []string `yaml:"reasoning_efforts,omitempty"`
	// SealedReasoning are the client APIs whose clients carry the model's reasoning
	// for it (SealedReasoningClients).
	SealedReasoning []string `yaml:"sealed_reasoning,omitempty"`
	// Publisher is the model card's publisher, such as Anthropic or OpenAI;
	// empty when the card names none.
	Publisher string `yaml:"-" json:"-"`
	// AuthoredModel preserves the typed user declaration across materialization.
	// Effective catalog defaults must not leak into exported user YAML, and an
	// api_key_env reference must not be replaced by its expanded secret value.
	AuthoredModel        *CanonicalProviderModel                        `yaml:"-" json:"-"`
	LoRAs                []LoRAAdapter                                  `yaml:"loras,omitempty"`
	AccessKey            string                                         `yaml:"access_key,omitempty" json:"-"`
	AccessKeys           map[string]string                              `yaml:"-" json:"-"`
	Catalog              string                                         `yaml:"catalog,omitempty"`
	ParamSize            string                                         `yaml:"param_size,omitempty"`
	ContextWindowSize    int                                            `yaml:"context_window_size,omitempty"`
	MaxOutputTokens      int                                            `yaml:"max_output_tokens,omitempty"`
	APIFormat            string                                         `yaml:"api_format,omitempty"`
	Description          string                                         `yaml:"description,omitempty"`
	Capabilities         []string                                       `yaml:"capabilities,omitempty"`
	Tags                 []string                                       `yaml:"tags,omitempty"`
	IndexResults         map[string]modelcatalog.IndexResult            `yaml:"-" json:"-"`
	IndexResultsByEffort map[string]map[string]modelcatalog.IndexResult `yaml:"-" json:"-"`
	QualityIndex         string                                         `yaml:"-" json:"-"`
	ExternalModelIDs     map[string]string                              `yaml:"external_model_ids,omitempty"`
	Modalities           modelcatalog.Modalities                        `yaml:"modalities,omitempty"`
	// UnsupportedCapabilities are the request capabilities the model's
	// backends lack; the Router leaves their fields out for this model, or
	// sends its developer messages as system messages.
	UnsupportedCapabilities []string `yaml:"unsupported_capabilities,omitempty"`
	// MaxTools is the most tools the model's backends accept in one request;
	// zero sets no limit beyond the Router's.
	MaxTools int `yaml:"max_tools,omitempty"`
	// Tokenizer counts the model's prompts for the context window check;
	// empty counts them with the tokenizer of HubRepo, else with the proxy
	// tokenizer.
	Tokenizer string `yaml:"tokenizer,omitempty"`
	// PromptCache is how the Router marks prompt-cache breakpoints in the
	// requests it sends the model.
	PromptCache ModelPromptCache `yaml:"prompt_cache,omitempty"`
	// HubRepo is the Hugging Face repo the model comes from: the
	// open-weights source of its catalog card, else the id a self-hosted
	// engine serves it under. Empty when it has neither.
	HubRepo string `yaml:"-" json:"-"`
}

// EffectiveTokenizer is the tokenizer that counts the model's prompts for
// the context window check: Tokenizer, else HubRepo; empty leaves them to
// the proxy tokenizer.
func (params ModelParams) EffectiveTokenizer() string {
	if params.Tokenizer != "" {
		return params.Tokenizer
	}
	return params.HubRepo
}

// EvidenceScore resolves a versioned static model index. Missing, failed, and
// not-applicable results return ok=false and are never coerced to zero.
func (params ModelParams) EvidenceScore(index string) (float64, bool) {
	result, ok := params.EvidenceResult(index)
	if !ok {
		return 0, false
	}
	return *result.Score, true
}

// EvidenceResult resolves one available preferred-effort index result and
// returns a defensive copy so callers can inspect coverage safely.
func (params ModelParams) EvidenceResult(index string) (modelcatalog.IndexResult, bool) {
	if index == "" {
		index = params.QualityIndex
	}
	result, ok := params.IndexResults[index]
	if !ok || result.Status != "available" || result.Score == nil {
		return modelcatalog.IndexResult{}, false
	}
	return cloneCatalogIndexResult(result), true
}

// EvidenceScoreAt resolves evidence for the exact configured reasoning effort
// when one is present on the candidate. An empty effort uses the model's
// catalog-preferred result. Scores are never borrowed across efforts.
func (params ModelParams) EvidenceScoreAt(index, reasoningEffort string) (float64, bool) {
	result, ok := params.EvidenceResultAt(index, reasoningEffort)
	if !ok {
		return 0, false
	}
	return *result.Score, true
}

// EvidenceResultAt resolves an available index result for the exact configured
// reasoning effort. Results are never borrowed from another effort.
func (params ModelParams) EvidenceResultAt(index, reasoningEffort string) (modelcatalog.IndexResult, bool) {
	if reasoningEffort == "" {
		return params.EvidenceResult(index)
	}
	if index == "" {
		index = params.QualityIndex
	}
	results, ok := params.IndexResultsByEffort[reasoningEffort]
	if !ok {
		return modelcatalog.IndexResult{}, false
	}
	result, ok := results[index]
	if !ok || result.Status != "available" || result.Score == nil {
		return modelcatalog.IndexResult{}, false
	}
	return cloneCatalogIndexResult(result), true
}

type LoRAAdapter struct {
	Name        string `yaml:"name"`
	Description string `yaml:"description,omitempty"`
}

type ReasoningFamilyConfig struct {
	Type                string            `yaml:"type"`
	Parameter           string            `yaml:"parameter"`
	ActivationParameter string            `yaml:"activation_parameter,omitempty"`
	EffortFlags         map[string]string `yaml:"effort_flags,omitempty"`
	Levels              []string          `yaml:"levels,omitempty"`
	Default             string            `yaml:"default,omitempty"`
	Modes               []string          `yaml:"modes,omitempty"`
	DefaultMode         string            `yaml:"default_mode,omitempty"`
	Disabled            string            `yaml:"disabled,omitempty"`
}

const (
	PIITypeAge             = "AGE"
	PIITypeCreditCard      = "CREDIT_CARD"
	PIITypeDateTime        = "DATE_TIME"
	PIITypeDomainName      = "DOMAIN_NAME"
	PIITypeEmailAddress    = "EMAIL_ADDRESS"
	PIITypeGPE             = "GPE"
	PIITypeIBANCode        = "IBAN_CODE"
	PIITypeIPAddress       = "IP_ADDRESS"
	PIITypeNoPII           = "NO_PII"
	PIITypeNRP             = "NRP"
	PIITypeOrganization    = "ORGANIZATION"
	PIITypePerson          = "PERSON"
	PIITypePhoneNumber     = "PHONE_NUMBER"
	PIITypeStreetAddress   = "STREET_ADDRESS"
	PIITypeUSDriverLicense = "US_DRIVER_LICENSE"
	PIITypeUSSSN           = "US_SSN"
	PIITypeZipCode         = "ZIP_CODE"
)

// The Messages, the Chat Completions and the Responses API among
// SealedReasoningClients.
const (
	SealedReasoningMessages  = "messages"
	SealedReasoningChat      = "chat"
	SealedReasoningResponses = "responses"
)

// SealedReasoningClients are the client APIs that have a place for sealed
// reasoning (ModelParams.SealedReasoning).
func SealedReasoningClients() []string {
	return []string{SealedReasoningMessages, SealedReasoningChat, SealedReasoningResponses}
}
