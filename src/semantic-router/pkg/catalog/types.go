// Package catalog owns the typed built-in model-support registry and compiles
// operator bindings into one immutable effective view.
package catalog

type CatalogHeader struct {
	CatalogVersion           string   `json:"catalog_version"`
	Channel                  string   `json:"channel"`
	DefaultModel             string   `json:"default_model"`
	EnabledModels            []string `json:"enabled_models"`
	DefaultIntelligenceIndex string   `json:"default_intelligence_index"`
}

type ProtocolOperation struct {
	ID     string `json:"id"`
	Method string `json:"method"`
	Path   string `json:"path"`
}

type ProtocolDefinition struct {
	ID              string              `json:"id"`
	DisplayName     string              `json:"display_name"`
	WireFormat      string              `json:"wire_format"`
	DefaultBasePath string              `json:"default_base_path"`
	Operations      []ProtocolOperation `json:"operations"`
	Capabilities    []string            `json:"capabilities"`
}

type ProviderAuth struct {
	Strategy       string `json:"strategy"`
	Header         string `json:"header"`
	Prefix         string `json:"prefix"`
	InjectedHeader string `json:"injected_header,omitempty"`
}

type ProviderPresentation struct {
	Logo       string `json:"logo" yaml:"logo"`
	Monogram   string `json:"monogram" yaml:"monogram"`
	Monochrome bool   `json:"monochrome" yaml:"monochrome"`
}

// ProviderDefinitionPresentation contains repository-owned Provider picker
// metadata. It is distinct from ProviderPresentation so featured never becomes
// part of the operator-authored Model Card schema.
type ProviderDefinitionPresentation struct {
	Logo       string `json:"logo"`
	Monogram   string `json:"monogram"`
	Monochrome bool   `json:"monochrome"`
	// Featured is repository-owned discovery metadata for concise provider
	// pickers. It does not affect runtime behavior or operator configuration.
	Featured bool `json:"featured,omitempty"`
}

type Conformance struct {
	Status     string `json:"status"`
	VerifiedAt string `json:"verified_at,omitempty"`
	// Checks records each client compatibility check run, or not run,
	// against this provider.
	Checks []ConformanceCheck `json:"checks,omitempty"`
}

// ConformanceCheck records what one client compatibility check exercised and
// how its result was obtained: replayed from a protocol codec fixture,
// observed live, or not run. A check that did not run never counts as passed.
type ConformanceCheck struct {
	// Router is the Router build's 40-hex source commit or a sha256: digest.
	Router    string                 `json:"router"`
	Client    ConformanceCheckClient `json:"client"`
	Backend   string                 `json:"backend"`
	Operation string                 `json:"operation"`
	Stream    bool                   `json:"stream"`
	Obtained  string                 `json:"obtained"`
	// Fixture is the protocol codec testdata path a replayed check used, with
	// #<case> for one named case of a golden file.
	Fixture string `json:"fixture,omitempty"`
}

// ConformanceCheckClient names the client package as npm/<name>,
// npm/@<scope>/<name> or pypi/<name>, and its exact version.
type ConformanceCheckClient struct {
	Package string `json:"package"`
	Version string `json:"version"`
}

// CatalogModelRelationship describes how a creator's model is exposed by one
// serving channel. It is repository-owned catalog metadata, not user config.
type CatalogModelRelationship string

const (
	CatalogModelRelationshipFirstParty   CatalogModelRelationship = "first_party"
	CatalogModelRelationshipManagedCloud CatalogModelRelationship = "managed_cloud"
	CatalogModelRelationshipGateway      CatalogModelRelationship = "gateway"
	CatalogModelRelationshipSelfHosted   CatalogModelRelationship = "self_hosted"
)

// CatalogModelBinding is a provider-owned mapping from one canonical model
// card to the provider-native identifier exposed by that API or runtime.
type CatalogModelBinding struct {
	Catalog            string                   `json:"catalog"`
	Relationship       CatalogModelRelationship `json:"relationship"`
	ID                 string                   `json:"id"`
	Protocols          []string                 `json:"protocols"`
	ReasoningTransport ReasoningTransport       `json:"reasoning_transport,omitempty"`
	// ReasoningModes and ReasoningEfforts narrow the model-level capability to
	// values accepted by this provider's API. A protocol override can narrow the
	// common effort set further; neither form may expand the model family.
	ReasoningModes             []string                   `json:"reasoning_modes,omitempty"`
	ReasoningEfforts           []string                   `json:"reasoning_efforts,omitempty"`
	ReasoningEffortsByProtocol map[string][]string        `json:"reasoning_efforts_by_protocol,omitempty"`
	Pricing                    Pricing                    `json:"pricing,omitempty"`
	Restrictions               map[string]any             `json:"restrictions,omitempty"`
	Lifecycle                  string                     `json:"lifecycle,omitempty"`
	Verification               CatalogBindingVerification `json:"verification"`
}

type ReasoningTransport string

const (
	ReasoningTransportChatTemplate    ReasoningTransport = "chat_template_kwargs"
	ReasoningTransportTopLevelEffort  ReasoningTransport = "top_level_effort"
	ReasoningTransportTopLevelBoolean ReasoningTransport = "top_level_boolean"
	// Qwen-style mixed controls keep effort at the OpenAI-compatible top level
	// while the independent on/off switch is either a local template kwarg or a
	// provider extension. They are distinct transports because the same model
	// family has different request schemas when self-hosted and first-party.
	ReasoningTransportEffortTemplateSwitch ReasoningTransport = "top_level_effort_template_switch"
	ReasoningTransportEffortBooleanSwitch  ReasoningTransport = "top_level_effort_boolean_switch"
	ReasoningTransportReasoningObject      ReasoningTransport = "reasoning_object"
	ReasoningTransportThinkingObject       ReasoningTransport = "thinking_object"
	ReasoningTransportThinkingEffort       ReasoningTransport = "thinking_object_effort"
	ReasoningTransportOutputConfig         ReasoningTransport = "output_config_effort"
	ReasoningTransportDeepSeekThinking     ReasoningTransport = "deepseek_thinking"
)

var reasoningTransportFamilyTypes = map[ReasoningTransport]map[string]struct{}{
	ReasoningTransportChatTemplate: {
		"chat_template_kwargs": {}, "reasoning_effort": {}, "reasoning_mode": {}, "top_level_reasoning_effort": {},
	},
	ReasoningTransportReasoningObject: {
		"chat_template_kwargs": {}, "reasoning_effort": {}, "reasoning_mode": {}, "top_level_reasoning_effort": {},
	},
	ReasoningTransportTopLevelEffort: {
		"reasoning_effort": {}, "top_level_reasoning_effort": {},
	},
	ReasoningTransportEffortTemplateSwitch: {"reasoning_effort": {}},
	ReasoningTransportEffortBooleanSwitch:  {"reasoning_effort": {}},
	ReasoningTransportTopLevelBoolean:      {"chat_template_kwargs": {}},
	ReasoningTransportThinkingObject: {
		"chat_template_kwargs": {}, "reasoning_mode": {},
	},
	ReasoningTransportThinkingEffort: {
		"reasoning_effort": {}, "top_level_reasoning_effort": {},
	},
	ReasoningTransportOutputConfig: {
		"reasoning_effort": {}, "top_level_reasoning_effort": {},
	},
	ReasoningTransportDeepSeekThinking: {
		"chat_template_kwargs": {}, "reasoning_effort": {}, "top_level_reasoning_effort": {},
	},
}

// SupportsFamilyType reports whether this wire projection can represent the
// complete operator-facing reasoning contract. Keep this closed: silently
// dropping an effort or mode at the provider boundary is never valid.
func (transport ReasoningTransport) SupportsFamilyType(familyType string) bool {
	familyTypes, ok := reasoningTransportFamilyTypes[transport]
	if !ok {
		return false
	}
	_, ok = familyTypes[familyType]
	return ok
}

// OperationOverride carries per-operation wire deviations that a provider's
// default path and API-version handling cannot express. Azure OpenAI needs it
// because its v1 Responses route is rooted at the host and takes no
// api-version, while its Chat Completions route stays deployment-scoped.
type OperationOverride struct {
	// Path replaces the protocol's operation path for this operation.
	Path string `json:"path,omitempty"`
	// AbsolutePath resolves Path from the host root, ignoring the path segment
	// of the operator's configured base URL.
	AbsolutePath bool `json:"absolute_path,omitempty"`
	// SuppressAPIVersion drops the api-version query for this operation even
	// when the provider otherwise sends one.
	SuppressAPIVersion bool `json:"suppress_api_version,omitempty"`
}

type ProviderDefinition struct {
	ID                      string                         `json:"id"`
	DisplayName             string                         `json:"display_name"`
	Description             string                         `json:"description"`
	Category                string                         `json:"category"`
	SupportTier             string                         `json:"support_tier"`
	DefaultBaseURL          string                         `json:"default_base_url,omitempty"`
	Protocols               []string                       `json:"protocols"`
	DefaultProtocol         string                         `json:"default_protocol"`
	SupportedOperations     []string                       `json:"supported_operations"`
	PathOverrides           map[string]string              `json:"path_overrides,omitempty"`
	OperationOverrides      map[string]OperationOverride   `json:"operation_overrides,omitempty"`
	DefaultHeaders          map[string]string              `json:"default_headers,omitempty"`
	Capabilities            []string                       `json:"capabilities,omitempty"`
	UnsupportedCapabilities []string                       `json:"unsupported_capabilities,omitempty"`
	ReasoningHistory        string                         `json:"reasoning_history,omitempty"`
	SystemMessages          string                         `json:"system_messages,omitempty"`
	ReasoningTransport      ReasoningTransport             `json:"reasoning_transport,omitempty"`
	APIVersionQuery         bool                           `json:"api_version_query,omitempty"`
	Auth                    ProviderAuth                   `json:"auth"`
	Presentation            ProviderDefinitionPresentation `json:"presentation"`
	Conformance             Conformance                    `json:"conformance"`
	Models                  []CatalogModelBinding          `json:"models,omitempty"`
	PriceList               []PriceListEntry               `json:"price_list,omitempty"`
}

// PriceListEntry is the list price of a provider model ID that has no Model
// Card. It prices the model ID a backend calls and is never a model.
type PriceListEntry struct {
	ID           string                     `json:"id"`
	Pricing      Pricing                    `json:"pricing"`
	Verification CatalogBindingVerification `json:"verification"`
}

// CredentialsRef keeps secrets out of the catalog and lets configuration name
// an environment variable, an owner-only key file, or an already-expanded
// value. APIKey is runtime-only and is omitted from JSON projections.
type CredentialsRef struct {
	APIKey     string `json:"-" yaml:"api_key,omitempty"`
	APIKeyEnv  string `json:"api_key_env,omitempty" yaml:"api_key_env,omitempty"`
	APIKeyFile string `json:"api_key_file,omitempty" yaml:"api_key_file,omitempty"`
}

// Endpoint describes one interchangeable network target in a provider
// instance. URL includes the transport scheme and optional path prefix.
type Endpoint struct {
	Name   string `json:"name,omitempty" yaml:"name,omitempty"`
	URL    string `json:"url" yaml:"url"`
	Weight int    `json:"weight,omitempty" yaml:"weight,omitempty"`
}

// ProviderInstance is an operator-owned connection to a catalog provider.
// Its local Name is intentionally independent from the provider Catalog ID.
type ProviderInstance struct {
	Name        string            `json:"name" yaml:"name"`
	Catalog     string            `json:"catalog" yaml:"catalog"`
	BaseURL     string            `json:"base_url,omitempty" yaml:"base_url,omitempty"`
	Endpoints   []Endpoint        `json:"endpoints,omitempty" yaml:"endpoints,omitempty"`
	Credentials CredentialsRef    `json:"credentials,omitempty" yaml:"credentials,omitempty"`
	Headers     map[string]string `json:"headers,omitempty" yaml:"headers,omitempty"`
	APIVersion  string            `json:"api_version,omitempty" yaml:"api_version,omitempty"`
	AuthHeader  string            `json:"auth_header,omitempty" yaml:"auth_header,omitempty"`
	AuthPrefix  string            `json:"auth_prefix,omitempty" yaml:"auth_prefix,omitempty"`
	// AuthPrefixSet preserves an operator-authored empty prefix while keeping
	// ProviderInstance an internal materialization contract.
	AuthPrefixSet bool   `json:"-" yaml:"-"`
	ChatPath      string `json:"chat_path,omitempty" yaml:"chat_path,omitempty"`
	// ReasoningTransport, when set, replaces the provider's and the model
	// binding's reasoning transport for this instance.
	ReasoningTransport ReasoningTransport `json:"reasoning_transport,omitempty" yaml:"reasoning_transport,omitempty"`
	// AuthCredential is the credential mode: delegated receives the
	// requesting user's delegated credential in place of a configured one.
	AuthCredential string `json:"auth_credential,omitempty" yaml:"auth_credential,omitempty"`
	// TLS is how an https instance is verified; nil keeps the system roots
	// and the endpoint's host.
	TLS *ProviderTLS `json:"tls,omitempty" yaml:"tls,omitempty"`
}

// ProviderTLS verifies an https provider instance against CAFile (else the
// system roots) under ServerName (else the endpoint's host), and presents
// CertFile and KeyFile when set.
type ProviderTLS struct {
	CAFile     string `json:"ca_file,omitempty" yaml:"ca_file,omitempty"`
	ServerName string `json:"server_name,omitempty" yaml:"server_name,omitempty"`
	CertFile   string `json:"cert_file,omitempty" yaml:"cert_file,omitempty"`
	KeyFile    string `json:"key_file,omitempty" yaml:"key_file,omitempty"`
}

func cloneProviderTLS(value *ProviderTLS) *ProviderTLS {
	if value == nil {
		return nil
	}
	clone := *value
	return &clone
}

// ModelProviderBinding binds a request-facing model alias to one provider
// instance. Multiple bindings are explicit fallbacks, not an implicit join.
type ModelProviderBinding struct {
	Name             string            `json:"name" yaml:"name"`
	ModelID          string            `json:"model_id,omitempty" yaml:"model_id,omitempty"`
	Protocol         string            `json:"protocol,omitempty" yaml:"protocol,omitempty"`
	Pricing          Pricing           `json:"pricing,omitempty" yaml:"pricing,omitempty"`
	Reliability      Reliability       `json:"reliability,omitempty" yaml:"reliability,omitempty"`
	ExternalModelIDs map[string]string `json:"external_model_ids,omitempty" yaml:"external_model_ids,omitempty"`
}

// ModelAlias is the small user-facing routing identity. Catalog points to a
// canonical ModelCard; Name is the alias accepted in requests and decisions.
type ModelAlias struct {
	Name      string                 `json:"name" yaml:"name"`
	Catalog   string                 `json:"catalog" yaml:"catalog"`
	Providers []ModelProviderBinding `json:"providers" yaml:"providers"`
	// BindingDefaults preserves provider-model metadata even when an alias has
	// no live backend binding (for example an offline pricing catalog entry).
	// It is an internal materialization input, not a user-facing config block.
	BindingDefaults ModelProviderBinding `json:"-" yaml:"-"`
}

type ReasoningFamilyDefinition struct {
	ID                  string `json:"id" yaml:"name"`
	Type                string `json:"type" yaml:"type"`
	Parameter           string `json:"parameter" yaml:"parameter"`
	ActivationParameter string `json:"activation_parameter,omitempty" yaml:"activation_parameter,omitempty"`
	// EffortFlags maps a logical reasoning effort to the boolean chat-template
	// kwarg that selects it. An effort without a mapping is the model-native
	// default-by-omission. This covers models such as Nemotron, whose local
	// serving contract uses low_effort/medium_effort rather than a string-valued
	// reasoning_effort field.
	EffortFlags map[string]string `json:"effort_flags,omitempty" yaml:"effort_flags,omitempty"`
	Levels      []string          `json:"levels,omitempty" yaml:"levels,omitempty"`
	Default     string            `json:"default,omitempty" yaml:"default,omitempty"`
	// Modes describes whether reasoning can be enabled, disabled, or selected
	// adaptively independently from an effort ladder.
	Modes       []string `json:"modes,omitempty" yaml:"modes,omitempty"`
	DefaultMode string   `json:"default_mode,omitempty" yaml:"default_mode,omitempty"`
	// Disabled is the provider/model-native level that explicitly turns
	// reasoning off. It is empty for always-reasoning families.
	Disabled string `json:"disabled,omitempty" yaml:"disabled,omitempty"`
}

type Modalities struct {
	Input  []string `json:"input" yaml:"input,omitempty"`
	Output []string `json:"output" yaml:"output,omitempty"`
}

type ModelLimits struct {
	ContextWindowSize int `json:"context_window_size,omitempty" yaml:"context_window_size,omitempty"`
	MaxOutputTokens   int `json:"max_output_tokens,omitempty" yaml:"max_output_tokens,omitempty"`
}

type LoRAAdapter struct {
	Name        string `json:"name" yaml:"name"`
	Description string `json:"description,omitempty" yaml:"description,omitempty"`
}

type ModelVerification struct {
	Authority   string `json:"authority" yaml:"authority"`
	Status      string `json:"status" yaml:"status"`
	VerifiedAt  string `json:"verified_at,omitempty" yaml:"verified_at,omitempty"`
	Source      string `json:"source,omitempty" yaml:"source,omitempty"`
	AssetSHA256 string `json:"asset_sha256,omitempty" yaml:"asset_sha256,omitempty"`
}

type ModelDistribution struct {
	Type    string `json:"type" yaml:"type"`
	Source  string `json:"source" yaml:"source"`
	License string `json:"license,omitempty" yaml:"license,omitempty"`
}

type ModelRole struct {
	Name              string   `json:"name"`
	Required          bool     `json:"required"`
	MinimumCandidates int      `json:"minimum_candidates"`
	Traits            []string `json:"traits"`
	RecommendedPool   []string `json:"recommended_pool"`
}

type ModelCard struct {
	ID              string               `json:"id"`
	DisplayName     string               `json:"display_name"`
	Description     string               `json:"description"`
	Kind            string               `json:"kind"`
	Publisher       string               `json:"publisher"`
	Presentation    ProviderPresentation `json:"presentation"`
	Distribution    ModelDistribution    `json:"distribution"`
	Family          string               `json:"family"`
	ParameterSize   string               `json:"parameter_size,omitempty"`
	Revision        string               `json:"revision,omitempty"`
	ReleasedAt      string               `json:"released_at,omitempty"`
	KnowledgeCutoff string               `json:"knowledge_cutoff,omitempty"`
	Lifecycle       string               `json:"lifecycle"`
	Limits          ModelLimits          `json:"limits,omitzero"`
	Capabilities    []string             `json:"capabilities"`
	Modalities      Modalities           `json:"modalities"`
	ReasoningFamily string               `json:"reasoning_family,omitempty"`
	Tags            []string             `json:"tags,omitempty"`
	Generation      int                  `json:"generation,omitempty"`
	PolicyVersion   string               `json:"policy_version,omitempty"`
	Asset           string               `json:"asset,omitempty"`
	Entrypoint      string               `json:"entrypoint,omitempty"`
	Recipe          string               `json:"recipe,omitempty"`
	Traits          []string             `json:"traits,omitempty"`
	Roles           []ModelRole          `json:"roles,omitempty"`
	Verification    ModelVerification    `json:"verification"`
}

// ModelCardOverlay is a presence-aware handwritten card or built-in override.
// Pointer fields distinguish an intentional zero/empty override from omission.
type ModelCardOverlay struct {
	Name string `json:"name" yaml:"name"`
	// BuiltIn is an internal presence-aware binding hint. A nil value keeps the
	// catalog package's direct-call behavior; config adapters set it explicitly
	// so a custom alias that happens to equal a built-in ID stays custom.
	BuiltIn           *bool                      `json:"-" yaml:"-"`
	DisplayName       *string                    `json:"display_name,omitempty" yaml:"display_name,omitempty"`
	Description       *string                    `json:"description,omitempty" yaml:"description,omitempty"`
	Publisher         *string                    `json:"publisher,omitempty" yaml:"publisher,omitempty"`
	Presentation      *ProviderPresentation      `json:"presentation,omitempty" yaml:"presentation,omitempty"`
	Distribution      *ModelDistribution         `json:"distribution,omitempty" yaml:"distribution,omitempty"`
	Family            *string                    `json:"family,omitempty" yaml:"family,omitempty"`
	ParameterSize     *string                    `json:"parameter_size,omitempty" yaml:"parameter_size,omitempty"`
	Revision          *string                    `json:"revision,omitempty" yaml:"revision,omitempty"`
	ReleasedAt        *string                    `json:"released_at,omitempty" yaml:"released_at,omitempty"`
	KnowledgeCutoff   *string                    `json:"knowledge_cutoff,omitempty" yaml:"knowledge_cutoff,omitempty"`
	Lifecycle         *string                    `json:"lifecycle,omitempty" yaml:"lifecycle,omitempty"`
	ContextWindowSize *int                       `json:"context_window_size,omitempty" yaml:"context_window_size,omitempty"`
	MaxOutputTokens   *int                       `json:"max_output_tokens,omitempty" yaml:"max_output_tokens,omitempty"`
	Capabilities      *[]string                  `json:"capabilities,omitempty" yaml:"capabilities,omitempty"`
	Modalities        *Modalities                `json:"modalities,omitempty" yaml:"modalities,omitempty"`
	ReasoningFamily   *string                    `json:"reasoning_family,omitempty" yaml:"reasoning_family,omitempty"`
	Reasoning         *ReasoningFamilyDefinition `json:"reasoning,omitempty" yaml:"reasoning,omitempty"`
	Tags              *[]string                  `json:"tags,omitempty" yaml:"tags,omitempty"`
	LoRAs             *[]LoRAAdapter             `json:"loras,omitempty" yaml:"loras,omitempty"`
	Verification      *ModelVerification         `json:"verification,omitempty" yaml:"verification,omitempty"`
}

// EvaluationConfig is the optional operator extension surface.
type EvaluationConfig struct {
	Benchmarks []BenchmarkDefinition `json:"benchmarks,omitempty" yaml:"benchmarks,omitempty"`
	Records    []EvaluationRecord    `json:"records,omitempty" yaml:"records,omitempty"`
	Indices    []IndexDefinition     `json:"indices,omitempty" yaml:"indices,omitempty"`
}

// Defaults selects model and evidence behavior without exposing catalog build
// version or digest in ordinary configuration.
type Defaults struct {
	Model           string `json:"model,omitempty" yaml:"model,omitempty"`
	ReasoningEffort string `json:"reasoning_effort,omitempty" yaml:"reasoning_effort,omitempty"`
	// QualityIndex is release-owned runtime metadata. It is deliberately not a
	// user-facing YAML setting.
	QualityIndex string `json:"quality_index,omitempty" yaml:"-"`
}

type Pricing struct {
	Currency          string   `json:"currency,omitempty" yaml:"currency,omitempty"`
	PromptPer1M       float64  `json:"prompt_per_1m,omitempty" yaml:"prompt_per_1m,omitempty"`
	CompletionPer1M   float64  `json:"completion_per_1m,omitempty" yaml:"completion_per_1m,omitempty"`
	CachedInputPer1M  *float64 `json:"cached_input_per_1m,omitempty" yaml:"cached_input_per_1m,omitempty"`
	CacheWritePer1M   *float64 `json:"cache_write_per_1m,omitempty" yaml:"cache_write_per_1m,omitempty"`
	CacheWrite1hPer1M *float64 `json:"cache_write_1h_per_1m,omitempty" yaml:"cache_write_1h_per_1m,omitempty"`
}

type Reliability struct {
	LBPolicy            string `json:"lb_policy,omitempty" yaml:"lb_policy,omitempty"`
	RetryCount          *int   `json:"retry_count,omitempty" yaml:"retry_count,omitempty"`
	RetryOn             string `json:"retry_on,omitempty" yaml:"retry_on,omitempty"`
	Consecutive5xx      int    `json:"consecutive_5xx,omitempty" yaml:"consecutive_5xx,omitempty"`
	BaseEjectionTime    string `json:"base_ejection_time,omitempty" yaml:"base_ejection_time,omitempty"`
	MaxEjectionPercent  int    `json:"max_ejection_percent,omitempty" yaml:"max_ejection_percent,omitempty"`
	HealthCheckPath     string `json:"health_check_path,omitempty" yaml:"health_check_path,omitempty"`
	HealthCheckInterval string `json:"health_check_interval,omitempty" yaml:"health_check_interval,omitempty"`
	HealthCheckTimeout  string `json:"health_check_timeout,omitempty" yaml:"health_check_timeout,omitempty"`

	ConnectTimeout            string  `json:"connect_timeout,omitempty" yaml:"connect_timeout,omitempty"`
	TotalTimeout              string  `json:"total_timeout,omitempty" yaml:"total_timeout,omitempty"`
	IdleTimeout               string  `json:"idle_timeout,omitempty" yaml:"idle_timeout,omitempty"`
	PerTryTimeout             string  `json:"per_try_timeout,omitempty" yaml:"per_try_timeout,omitempty"`
	FirstByteTimeout          string  `json:"first_byte_timeout,omitempty" yaml:"first_byte_timeout,omitempty"`
	RetriableStatusCodes      []int   `json:"retriable_status_codes,omitempty" yaml:"retriable_status_codes,omitempty"`
	RetryBackOffBase          string  `json:"retry_back_off_base,omitempty" yaml:"retry_back_off_base,omitempty"`
	RetryBackOffMax           string  `json:"retry_back_off_max,omitempty" yaml:"retry_back_off_max,omitempty"`
	RetryAfterMax             string  `json:"retry_after_max,omitempty" yaml:"retry_after_max,omitempty"`
	RetryBudgetPercent        float64 `json:"retry_budget_percent,omitempty" yaml:"retry_budget_percent,omitempty"`
	RetryBudgetMinConcurrency int     `json:"retry_budget_min_concurrency,omitempty" yaml:"retry_budget_min_concurrency,omitempty"`
}

type CatalogBindingVerification struct {
	Status     string `json:"status" yaml:"status,omitempty"`
	VerifiedAt string `json:"verified_at,omitempty" yaml:"verified_at,omitempty"`
	Source     string `json:"source,omitempty" yaml:"source,omitempty"`
}

type BenchmarkProfile struct {
	ID          string `json:"id" yaml:"id"`
	DisplayName string `json:"display_name" yaml:"display_name"`
	Description string `json:"description" yaml:"description"`
}

type BenchmarkMetric struct {
	ID            string         `json:"id" yaml:"id"`
	Unit          string         `json:"unit" yaml:"unit"`
	Direction     string         `json:"direction" yaml:"direction"`
	Range         [2]float64     `json:"range" yaml:"range"`
	Normalization *Normalization `json:"normalization,omitempty" yaml:"normalization,omitempty"`
}

type BenchmarkDefinition struct {
	ID             string             `json:"id" yaml:"id"`
	DisplayName    string             `json:"display_name" yaml:"display_name"`
	Domain         string             `json:"domain" yaml:"domain"`
	Tags           []string           `json:"tags,omitempty" yaml:"tags,omitempty"`
	Source         string             `json:"source,omitempty" yaml:"source,omitempty"`
	DefaultProfile string             `json:"default_profile" yaml:"default_profile"`
	Profiles       []BenchmarkProfile `json:"profiles" yaml:"profiles"`
	Metrics        []BenchmarkMetric  `json:"metrics" yaml:"metrics"`
}

type EvaluationEvidence struct {
	Provenance      string `json:"provenance" yaml:"provenance"`
	Verification    string `json:"verification" yaml:"verification"`
	Source          string `json:"source,omitempty" yaml:"source,omitempty"`
	Artifact        string `json:"artifact,omitempty" yaml:"artifact,omitempty"`
	Redistributable bool   `json:"redistributable" yaml:"redistributable"`
}

// EvaluationSubject records any material property of the measured subject.
// Keys are intentionally open so benchmark-specific harness, prompt, tool,
// runtime, and model-variant metadata survives every generated projection.
type EvaluationSubject map[string]any

type EvaluationRecord struct {
	ID               string             `json:"id" yaml:"id"`
	Model            string             `json:"model" yaml:"model"`
	Benchmark        string             `json:"benchmark" yaml:"benchmark"`
	BenchmarkProfile string             `json:"benchmark_profile" yaml:"benchmark_profile"`
	ReasoningEffort  string             `json:"reasoning_effort" yaml:"reasoning_effort"`
	Subject          EvaluationSubject  `json:"subject,omitempty" yaml:"subject,omitempty"`
	Metrics          map[string]float64 `json:"metrics" yaml:"metrics"`
	Status           string             `json:"status" yaml:"status"`
	MeasuredAt       string             `json:"measured_at,omitempty" yaml:"measured_at,omitempty"`
	ObservedAt       string             `json:"observed_at,omitempty" yaml:"observed_at,omitempty"`
	Evidence         EvaluationEvidence `json:"evidence" yaml:"evidence"`
}

type NormalizationPoint struct {
	Input  float64 `json:"input" yaml:"input"`
	Output float64 `json:"output" yaml:"output"`
}

type Normalization struct {
	Type   string               `json:"type" yaml:"type"`
	Min    *float64             `json:"min,omitempty" yaml:"min,omitempty"`
	Max    *float64             `json:"max,omitempty" yaml:"max,omitempty"`
	K      *float64             `json:"k,omitempty" yaml:"k,omitempty"`
	X0     *float64             `json:"x0,omitempty" yaml:"x0,omitempty"`
	Points []NormalizationPoint `json:"points,omitempty" yaml:"points,omitempty"`
	Values map[string]float64   `json:"values,omitempty" yaml:"values,omitempty"`
}

type IndexComponent struct {
	Benchmark         string        `json:"benchmark,omitempty" yaml:"benchmark,omitempty"`
	Metric            string        `json:"metric,omitempty" yaml:"metric,omitempty"`
	BenchmarkProfile  string        `json:"benchmark_profile,omitempty" yaml:"benchmark_profile,omitempty"`
	BenchmarkProfiles []string      `json:"benchmark_profiles,omitempty" yaml:"benchmark_profiles,omitempty"`
	Index             string        `json:"index,omitempty" yaml:"index,omitempty"`
	Weight            float64       `json:"weight" yaml:"weight"`
	Normalization     Normalization `json:"normalization,omitempty" yaml:"normalization,omitempty"`
}

type MissingPolicy struct {
	Policy  string  `json:"policy" yaml:"policy"`
	Minimum float64 `json:"minimum,omitempty" yaml:"minimum,omitempty"`
}

type IndexDefinition struct {
	ID          string             `json:"id" yaml:"id"`
	DisplayName string             `json:"display_name" yaml:"display_name"`
	Description string             `json:"description,omitempty" yaml:"description,omitempty"`
	Methodology string             `json:"methodology,omitempty" yaml:"methodology,omitempty"`
	Aggregation string             `json:"aggregation" yaml:"aggregation"`
	Scale       [2]float64         `json:"scale" yaml:"scale"`
	Missing     MissingPolicy      `json:"missing" yaml:"missing"`
	Domains     map[string]float64 `json:"domains,omitempty" yaml:"domains,omitempty"`
	Components  []IndexComponent   `json:"components" yaml:"components"`
}

type IndexComponentResult struct {
	Benchmark         string   `json:"benchmark,omitempty"`
	Metric            string   `json:"metric,omitempty"`
	BenchmarkProfile  string   `json:"benchmark_profile,omitempty"`
	BenchmarkProfiles []string `json:"benchmark_profiles,omitempty"`
	Index             string   `json:"index,omitempty"`
	Evaluation        string   `json:"evaluation,omitempty"`
	Weight            float64  `json:"weight"`
	Status            string   `json:"status"`
	Value             *float64 `json:"value,omitempty"`
	Normalized        *float64 `json:"normalized,omitempty"`
}

type IndexResult struct {
	Model           string                 `json:"model"`
	ReasoningEffort string                 `json:"reasoning_effort"`
	Index           string                 `json:"index"`
	Status          string                 `json:"status"`
	Score           *float64               `json:"score"`
	Coverage        float64                `json:"coverage"`
	Components      []IndexComponentResult `json:"components"`
	Domains         map[string]float64     `json:"domains,omitempty"`
	Provenance      []string               `json:"provenance"`
}

// FieldProvenance records whether an effective field came from the repository
// catalog or an operator override.
type FieldProvenance map[string]string

type EffectiveModelCard struct {
	Card       ModelCard       `json:"card"`
	LoRAs      []LoRAAdapter   `json:"loras,omitempty"`
	Provenance FieldProvenance `json:"provenance"`
}

type EffectiveProvider struct {
	Instance   ProviderInstance   `json:"instance"`
	Definition ProviderDefinition `json:"definition"`
}

type EffectiveModel struct {
	Alias           string                            `json:"alias"`
	Catalog         string                            `json:"catalog"`
	Card            EffectiveModelCard                `json:"card"`
	Providers       []EffectiveModelProvider          `json:"providers"`
	Indices         map[string]IndexResult            `json:"indices,omitempty"`
	IndicesByEffort map[string]map[string]IndexResult `json:"indices_by_effort,omitempty"`
	BindingDefaults ModelProviderBinding              `json:"-"`
}

type EffectiveModelProvider struct {
	Binding        ModelProviderBinding `json:"binding"`
	Provider       EffectiveProvider    `json:"provider"`
	CatalogBinding *CatalogModelBinding `json:"catalog_binding,omitempty"`
}

// CompileInput contains only user-owned extensions and bindings. Repository
// catalog metadata is supplied separately through Registry.
type CompileInput struct {
	Defaults          Defaults                    `json:"defaults,omitempty" yaml:"defaults,omitempty"`
	Providers         []ProviderInstance          `json:"providers,omitempty" yaml:"providers,omitempty"`
	Models            []ModelAlias                `json:"models,omitempty" yaml:"models,omitempty"`
	ModelCards        []ModelCardOverlay          `json:"model_cards,omitempty" yaml:"model_cards,omitempty"`
	ReasoningFamilies []ReasoningFamilyDefinition `json:"reasoning_families,omitempty" yaml:"reasoning_families,omitempty"`
	Evaluations       EvaluationConfig            `json:"evaluations,omitempty" yaml:"evaluations,omitempty"`
}

type snapshot struct {
	SchemaVersion     string                      `json:"schema_version"`
	Catalogs          []CatalogHeader             `json:"catalogs"`
	Protocols         []ProtocolDefinition        `json:"protocols"`
	Providers         []ProviderDefinition        `json:"providers"`
	ReasoningFamilies []ReasoningFamilyDefinition `json:"reasoning_families"`
	Models            []ModelCard                 `json:"models"`
	Benchmarks        []BenchmarkDefinition       `json:"benchmarks"`
	Evaluations       []EvaluationRecord          `json:"evaluations"`
	Indices           []IndexDefinition           `json:"indices"`
	IndexResults      []IndexResult               `json:"index_results"`
}
