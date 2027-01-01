package config

import (
	"reflect"
	"strings"
)

// CanonicalProviders holds deployment bindings and provider defaults.
type CanonicalProviders struct {
	Defaults CanonicalProviderDefaults `yaml:"defaults,omitempty"`
	Models   []CanonicalProviderModel  `yaml:"models,omitempty"`
}

// CanonicalProviderDefaults groups provider-wide defaults separately from
// per-model access bindings.
type CanonicalProviderDefaults struct {
	DefaultModel           string `yaml:"model,omitempty"`
	DefaultReasoningEffort string `yaml:"reasoning_effort,omitempty"`
	// ReasoningMinOutputTokens is the smallest output limit a request keeps its
	// decision's reasoning at. A backend counts reasoning against the limit, so
	// a request that states no reasoning preference and sets a smaller one
	// runs with the model's reasoning off; the client's own preference always
	// wins. Unset or 0 keeps every request's reasoning as its decision chose.
	ReasoningMinOutputTokens int `yaml:"reasoning_min_output_tokens,omitempty" jsonschema:"minimum=0"`
	// ReasoningEffortPolicy is whether a decision's reasoning reaches a request
	// whose client set an effort itself (a reasoning effort, an
	// output_config.effort, a thinking budget or thinking turned off): always,
	// the default, applies the decision's; when_client_unset leaves that
	// request's reasoning as the client sent it, and a request whose client
	// set none gets the decision's; never leaves every request's reasoning as
	// the client sent it, as for a model without a reasoning family. An
	// entrypoint can set its own.
	ReasoningEffortPolicy string `yaml:"reasoning_effort_policy,omitempty" jsonschema:"enum=always,enum=when_client_unset,enum=never"`
	// TLS is the trust of every https backend whose own tls names no CA.
	TLS *ProviderDefaultsTLS `yaml:"tls,omitempty"`
}

// CanonicalProviderModel describes one model alias in one place: how requests
// reach it (backend_refs, api_format, pricing, reliability, ...) and what it
// is (its facts). The facts overlay the built-in catalog card named by
// catalog, or describe a custom model.
type CanonicalProviderModel struct {
	Name            string                `yaml:"name"`
	Catalog         string                `yaml:"catalog,omitempty"`
	Deployment      string                `yaml:"deployment,omitempty"`
	Reasoning       *CanonicalReasoning   `yaml:"reasoning,omitempty"`
	ProviderModelID string                `yaml:"provider_model_id,omitempty"`
	BackendRefs     []CanonicalBackendRef `yaml:"backend_refs,omitempty"`
	Pricing         ModelPricing          `yaml:"pricing,omitempty"`
	Reliability     ProviderReliability   `yaml:"reliability,omitempty"`
	// APIFormat is the API the model's backends serve, by API name:
	// chat_completions (the default), responses, messages, images, speech or
	// systemone. openai and anthropic are accepted as aliases of
	// chat_completions and messages.
	APIFormat string `yaml:"api_format,omitempty"`
	// Schema is the version of that API the backends speak, one of the API's
	// schema IDs; omitted, the API's default (systemone/0.2 for systemone).
	Schema           string            `yaml:"schema,omitempty"`
	ExternalModelIDs map[string]string `yaml:"external_model_ids,omitempty"`
	// UnsupportedCapabilities lists the request capabilities the model's
	// backends lack: optional sampling controls (sampling_seed,
	// sampling_top_k, sampling_penalties, repetition_penalty, sampling_min_p
	// or sampling_logit_bias; a vLLM backend that runs speculative decoding
	// rejects the last two), options no answer depends on (end_user_id,
	// participant_names, request_metadata, request_storage, prompt_cache_key,
	// prompt_cache_retention, cache_isolation, text_verbosity or
	// chat_template_kwargs), and developer_role, which DeepSeek V4 drops
	// without tools when it thinks. The Router sends this model requests
	// without those fields and with developer messages as system messages, and
	// reports each change in x-vsr-warnings; other models still receive them.
	UnsupportedCapabilities []string `yaml:"unsupported_capabilities,omitempty"`
	// ReasoningHistory is what the model's Chat Completions backends do with the
	// reasoning of earlier replies in reasoning_content: accepted takes it where
	// there is any, refused answers it with a 400, as Groq does, and required
	// answers a reply without it with a 400, as DeepSeek does. The Router leaves
	// the reasoning out for refused. For required it sends a space as the
	// reasoning of a reply that has none. Omitted, the provider's catalog entry
	// says it, else accepted.
	ReasoningHistory string `yaml:"reasoning_history,omitempty"`
	// SystemMessages is what the model's Chat Completions and Responses backends
	// do with a system message that is not the first message: anywhere follows it
	// where it stands, as OpenAI does; first reads one system message alone, as
	// Gemini's OpenAI endpoint does, so the Router sends one, first, and the later
	// ones as user text. Omitted, the provider's catalog entry says it. If that
	// doesn't either, messages[].role in allow_lossy_translation decides.
	SystemMessages string `yaml:"system_messages,omitempty"`
	// ReasoningEfforts are the efforts the model's backends take, of none,
	// minimal, low, medium, high, xhigh and max, when they refuse any other. The
	// Router sends the one nearest to what a client or a decision asks for, the
	// higher of two, and the lowest for none. It needs no reasoning family. A
	// family's levels are the efforts that make a difference to the model, which it
	// may take more than.
	ReasoningEfforts []string `yaml:"reasoning_efforts,omitempty"`
	// SealedReasoning are the client APIs whose clients carry the model's reasoning
	// for it, sealed in a field that they send back as they got it: messages, for a
	// GPT, in the signature of a thinking block; chat, for a GPT or a Claude, in
	// reasoning_details; responses, for a Claude or an open model, in the
	// encrypted_content of a reasoning item. The model gets it back in the next step
	// of a tool loop. Omitted, such a client gets none.
	SealedReasoning []string `yaml:"sealed_reasoning,omitempty"`
	// MaxTools is the most tools the model's backends accept in one request,
	// such as 512 for Gemini on Vertex AI. Auto routing leaves the model out
	// for a request that declares more, and a request addressed to it is
	// refused. Unset, the model takes as many as
	// global.router.max_tools_per_request admits.
	MaxTools int `yaml:"max_tools,omitempty" jsonschema:"minimum=0"`
	// Watermarking declares that the model's backends are vLLM servers that
	// accept the request field watermarking (vLLM text watermarking, turned
	// on with --watermark-config). The Router cannot discover that server
	// setting, so only a model that declares it receives the field; another
	// model gets the request without it, reported in x-vsr-warnings. It is
	// separate from capabilities on purpose: any entry there turns on that
	// model's task-capability checks.
	Watermarking bool `yaml:"watermarking,omitempty"`
	// Tokenizer counts the model's prompts for the context window check: a
	// Hugging Face repo id ([org/]name[@revision]), whose tokenizer.json the
	// Router downloads beside its models, a built-in encoding (o200k_base,
	// cl100k_base), or a path to a tokenizer.json. Omitted, it is the repo
	// the model comes from, if any; else
	// global.router.context_window.proxy_tokenizer counts.
	Tokenizer string `yaml:"tokenizer,omitempty"`
	// PromptCache is how the Router marks prompt-cache breakpoints in the
	// requests it sends the model.
	PromptCache ModelPromptCache `yaml:"prompt_cache,omitempty"`
	ModelFacts  `yaml:",inline"`
}

// ModelFactFields are the keys of the facts a providers.models[] entry states.
func ModelFactFields() []string {
	facts := reflect.TypeOf(ModelFacts{})
	fields := make([]string, 0, facts.NumField())
	for i := range facts.NumField() {
		name, _, _ := strings.Cut(facts.Field(i).Tag.Get("yaml"), ",")
		fields = append(fields, name)
	}
	return fields
}

// CanonicalReasoning either references one built-in family or defines the
// request projection for a private/custom model inline. Family is mutually
// exclusive with the inline fields.
type CanonicalReasoning struct {
	Family              string            `yaml:"family,omitempty"`
	Type                string            `yaml:"type,omitempty"`
	Parameter           string            `yaml:"parameter,omitempty"`
	ActivationParameter string            `yaml:"activation_parameter,omitempty"`
	EffortFlags         map[string]string `yaml:"effort_flags,omitempty"`
	Levels              []string          `yaml:"levels,omitempty"`
	Default             string            `yaml:"default,omitempty"`
	Modes               []string          `yaml:"modes,omitempty"`
	DefaultMode         string            `yaml:"default_mode,omitempty"`
	Disabled            string            `yaml:"disabled,omitempty"`
}

// ProviderReliability controls data-plane load balancing, timeouts, retries
// and endpoint health for one provider model. Every data plane honors it the
// same way; an empty field keeps the default.
type ProviderReliability struct {
	LBPolicy string `yaml:"lb_policy,omitempty"`
	// RetryCount is the retries after the first attempt. Unset, it is
	// DefaultProviderRetryCount when RetryOn is unset too, else 0; see
	// Retries.
	RetryCount          *int   `yaml:"retry_count,omitempty"`
	RetryOn             string `yaml:"retry_on,omitempty"`
	Consecutive5xx      int    `yaml:"consecutive_5xx,omitempty"`
	BaseEjectionTime    string `yaml:"base_ejection_time,omitempty"`
	MaxEjectionPercent  int    `yaml:"max_ejection_percent,omitempty"`
	HealthCheckPath     string `yaml:"health_check_path,omitempty"`
	HealthCheckInterval string `yaml:"health_check_interval,omitempty"`
	HealthCheckTimeout  string `yaml:"health_check_timeout,omitempty"`

	// ConnectTimeout bounds opening a connection, TLS included (default 10s).
	ConnectTimeout string `yaml:"connect_timeout,omitempty"`
	// TotalTimeout bounds the whole upstream call, retries and streamed body
	// included; it replaces the listener timeout for this model. 0s disables it.
	TotalTimeout string `yaml:"total_timeout,omitempty"`
	// IdleTimeout bounds each wait for more of the response; it replaces the
	// listener timeout for this model. 0s disables it.
	IdleTimeout string `yaml:"idle_timeout,omitempty"`
	// PerTryTimeout bounds each attempt until its response starts.
	PerTryTimeout string `yaml:"per_try_timeout,omitempty"`
	// FirstByteTimeout bounds the wait for the response to start, so a stalled
	// model can still be retried or fall back: the first body byte, or in a
	// stream the Router reads, the first text, reasoning or tool call. A whole
	// response is asked for as a stream then, since its first byte comes with its
	// last. Only the native gateway honors it.
	FirstByteTimeout string `yaml:"first_byte_timeout,omitempty"`
	// RetriableStatusCodes are retried when retry_on includes
	// retriable-status-codes.
	RetriableStatusCodes []int `yaml:"retriable_status_codes,omitempty"`
	// RetryBackOffBase and RetryBackOffMax shape the exponential back-off with
	// full jitter between retries (defaults 25ms and ten times the base).
	RetryBackOffBase string `yaml:"retry_back_off_base,omitempty"`
	RetryBackOffMax  string `yaml:"retry_back_off_max,omitempty"`
	// RetryAfterMax makes a retry wait the response's Retry-After seconds, up
	// to this bound; without it Retry-After is ignored.
	RetryAfterMax string `yaml:"retry_after_max,omitempty"`
	// RetryBudgetPercent and RetryBudgetMinConcurrency replace the fixed limit
	// of three concurrent retries with a share of the requests in flight
	// (defaults 20% and 3 once either is set).
	RetryBudgetPercent        float64 `yaml:"retry_budget_percent,omitempty"`
	RetryBudgetMinConcurrency int     `yaml:"retry_budget_min_concurrency,omitempty"`
}

// IsZero reports whether no reliability field is set.
func (r ProviderReliability) IsZero() bool {
	return reflect.DeepEqual(r, ProviderReliability{})
}

// CanonicalBackendRef defines one physical backend target for a provider model.
type CanonicalBackendRef struct {
	Name       string `yaml:"name,omitempty"`
	Endpoint   string `yaml:"endpoint,omitempty"`
	Protocol   string `yaml:"protocol,omitempty"`
	Weight     int    `yaml:"weight,omitempty"`
	Provider   string `yaml:"provider,omitempty"`
	APIVersion string `yaml:"api_version,omitempty"`
	ChatPath   string `yaml:"chat_path,omitempty"`
	// ReasoningTransport is how the backend's API takes a reasoning effort
	// when its provider's own way does not fit, such as top_level_effort for
	// an OpenAI-compatible gateway that reads reasoning_effort.
	ReasoningTransport string `yaml:"reasoning_transport,omitempty" jsonschema:"enum=chat_template_kwargs,enum=top_level_effort,enum=top_level_boolean,enum=top_level_effort_template_switch,enum=top_level_effort_boolean_switch,enum=reasoning_object,enum=thinking_object,enum=thinking_object_effort,enum=output_config_effort,enum=deepseek_thinking"`
	APIKey             string `yaml:"api_key,omitempty"`
	// Auth is the backend's credential, as in a deployment's connection
	// block: the credential mode (delegated sends the requesting user's
	// credential instead of a key), the header (the provider's own when
	// unset), the prefix ("" sends the bare key, presence-aware) and the
	// key's environment variable.
	Auth *DeploymentAuth `yaml:"auth,omitempty"`
	// Headers are non-secret headers sent with every request.
	Headers map[string]string `yaml:"headers,omitempty"`
	// TLS verifies an https backend as a deployment's tls block does, for
	// Envoy and for the Router's own calls alike: ca_file replaces the system
	// roots, server_name the endpoint's host, and cert_file with key_file
	// present a client certificate. Verification is never skipped.
	TLS *DeploymentTLS `yaml:"tls,omitempty"`
}

func canonicalProviderDefaults(providers CanonicalProviders) CanonicalProviderDefaults {
	return providers.Defaults
}
