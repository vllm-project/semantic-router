package config

import (
	"cmp"
	"fmt"
	"net/url"
	"os"
	"regexp"
	"slices"
	"strconv"
	"strings"

	modelcatalog "github.com/vllm-project/semantic-router/src/semantic-router/pkg/catalog"
)

func applyEffectiveModelRegistry(
	cfg *RouterConfig,
	registry *modelcatalog.EffectiveRegistry,
	authoredModels []CanonicalProviderModel,
) error {
	if registry == nil {
		return fmt.Errorf("effective model registry is required")
	}
	defaults := registry.Defaults()
	cfg.DefaultModel = defaults.Model
	cfg.DefaultReasoningEffort = defaults.ReasoningEffort
	cfg.DefaultQualityIndex = defaults.QualityIndex
	cfg.ReasoningFamilies = map[string]ReasoningFamilyConfig{}
	for _, family := range registry.ReasoningFamilies() {
		cfg.ReasoningFamilies[family.ID] = ReasoningFamilyConfig{
			Type:                family.Type,
			Parameter:           family.Parameter,
			ActivationParameter: family.ActivationParameter,
			EffortFlags:         copyStringMap(family.EffortFlags),
			Levels:              append([]string(nil), family.Levels...),
			Default:             family.Default,
			Modes:               append([]string(nil), family.Modes...),
			DefaultMode:         family.DefaultMode,
			Disabled:            family.Disabled,
		}
	}
	models := registry.Models()
	if err := validateEffectiveBackendPools(models); err != nil {
		return err
	}
	cfg.ModelConfig = make(map[string]ModelParams)
	cfg.ProviderProfiles = make(map[string]ProviderProfile)
	cfg.VLLMEndpoints = nil
	cfg.ProviderModelOrder = make([]string, 0, len(authoredModels))
	authoredByAlias := make(map[string]*CanonicalProviderModel, len(authoredModels))
	for _, model := range authoredModels {
		authored := cloneCanonicalProviderModel(&model)
		if authored.APIFormat != "" {
			authored.APIFormat = CanonicalAPIFormat(authored.APIFormat)
		}
		authoredByAlias[model.Name] = authored
		cfg.ProviderModelOrder = append(cfg.ProviderModelOrder, model.Name)
	}

	for _, model := range models {
		params := modelParamsFromEffectiveModel(model, defaults.QualityIndex, defaults.ReasoningEffort)
		params.AuthoredModel = authoredByAlias[model.Alias]
		if params.AuthoredModel != nil {
			params.Deployment = params.AuthoredModel.Deployment
			params.Schema = params.AuthoredModel.Schema
			params.UnsupportedCapabilities = append([]string(nil), params.AuthoredModel.UnsupportedCapabilities...)
			params.ReasoningHistory = params.AuthoredModel.ReasoningHistory
			params.SystemMessages = params.AuthoredModel.SystemMessages
			params.ReasoningEfforts = append([]string(nil), params.AuthoredModel.ReasoningEfforts...)
			params.SealedReasoning = append([]string(nil), params.AuthoredModel.SealedReasoning...)
			params.MaxTools = params.AuthoredModel.MaxTools
			params.Tokenizer = params.AuthoredModel.Tokenizer
			params.PromptCache = params.AuthoredModel.PromptCache
		}
		if model.BindingDefaults.Protocol != "" {
			apiFormat, err := apiFormatForProtocol(model.BindingDefaults.Protocol)
			if err != nil {
				return fmt.Errorf("providers.models[%s]: %w", model.Alias, err)
			}
			params.APIFormat = apiFormat
		}
		for bindingIndex, provider := range model.Providers {
			if err := appendEffectiveProviderBinding(cfg, model, bindingIndex, provider, &params); err != nil {
				return err
			}
		}
		if params.AuthoredModel != nil && CanonicalAPIFormat(strings.ToLower(strings.TrimSpace(params.AuthoredModel.APIFormat))) == APIFormatImageEdits {
			params.APIFormat = APIFormatImageEdits
		}
		if params.APIFormat == APIFormatSpeech && !slices.Contains(params.Capabilities, "speech_generation") {
			params.Capabilities = append(params.Capabilities, "speech_generation")
		}
		cfg.ModelConfig[model.Alias] = params
	}
	if len(cfg.ProviderProfiles) == 0 {
		cfg.ProviderProfiles = nil
	}
	return validateEffectiveLoRAReferences(cfg)
}

func modelParamsFromEffectiveModel(model modelcatalog.EffectiveModel, qualityIndex, reasoningEffort string) ModelParams {
	card := model.Card.Card
	indexResults := model.Indices
	if effortResults, ok := model.IndicesByEffort[reasoningEffort]; ok {
		indexResults = effortResults
	}
	params := ModelParams{
		Catalog:              model.Catalog,
		ParamSize:            card.ParameterSize,
		ContextWindowSize:    card.Limits.ContextWindowSize,
		HubRepo:              hubRepoOf(card.Distribution),
		MaxOutputTokens:      card.Limits.MaxOutputTokens,
		Description:          card.Description,
		Capabilities:         declaredCardCapabilities(model.Card),
		LoRAs:                loraAdaptersFromEffectiveCard(model.Card),
		Tags:                 append([]string(nil), card.Tags...),
		ReasoningFamily:      card.ReasoningFamily,
		Publisher:            card.Publisher,
		Modalities:           cloneModalities(card.Modalities),
		IndexResults:         cloneCatalogIndexResults(indexResults),
		IndexResultsByEffort: cloneCatalogIndexResultsByEffort(model.IndicesByEffort),
		QualityIndex:         qualityIndex,
		Pricing:              modelPricingFromCatalog(model.BindingDefaults.Pricing),
		Reliability:          providerReliabilityFromCatalog(model.BindingDefaults.Reliability),
		AccessKeys:           map[string]string{},
		ExternalModelIDs:     copyStringMap(model.BindingDefaults.ExternalModelIDs),
	}
	if params.ExternalModelIDs == nil {
		params.ExternalModelIDs = map[string]string{}
	}
	if model.BindingDefaults.ModelID != "" {
		params.ExternalModelIDs["default"] = model.BindingDefaults.ModelID
	}
	return params
}

func declaredCardCapabilities(card modelcatalog.EffectiveModelCard) []string {
	if _, declared := card.Provenance["capabilities"]; !declared {
		return nil
	}
	return append([]string(nil), card.Card.Capabilities...)
}

func cloneModalities(modalities modelcatalog.Modalities) modelcatalog.Modalities {
	return modelcatalog.Modalities{
		Input:  append([]string(nil), modalities.Input...),
		Output: append([]string(nil), modalities.Output...),
	}
}

func appendEffectiveProviderBinding(
	cfg *RouterConfig,
	model modelcatalog.EffectiveModel,
	bindingIndex int,
	effective modelcatalog.EffectiveModelProvider,
	params *ModelParams,
) error {
	binding := effective.Binding
	provider := effective.Provider
	baseURLs := effectiveProviderURLs(provider)
	if len(baseURLs) == 0 {
		return fmt.Errorf("providers.models[%s].backend_refs[%d] has no endpoint URL", model.Alias, bindingIndex)
	}
	if err := applyBindingAPIFormat(model.Alias, bindingIndex, binding.Protocol, params); err != nil {
		return err
	}
	credential, err := applyBindingMetadata(model.Alias, effective, params, cfg.SkipExternalAssetValidation)
	if err != nil {
		return err
	}
	for endpointIndex, endpointURL := range baseURLs {
		if err := appendMaterializedEndpoint(
			cfg, model.Alias, bindingIndex, endpointIndex, endpointURL, effective, credential, params,
		); err != nil {
			return err
		}
	}
	return nil
}

// declares reports whether a backend is said to take an extension of its API:
// its provider's catalog entry or the model lists the capability.
func declares(capability string, effective modelcatalog.EffectiveModelProvider, params ModelParams) bool {
	return slices.Contains(effective.Provider.Definition.Capabilities, capability) || slices.Contains(params.Capabilities, capability)
}

// modelTakes reports whether a backend takes what only some of a provider's
// models do: the provider declares it, and so does the model's card. Of anything
// else, such as a gateway in front of the model, only the operator can say so.
func modelTakes(capability string, effective modelcatalog.EffectiveModelProvider, params ModelParams) bool {
	if authored := params.AuthoredModel; authored != nil && slices.Contains(authored.Capabilities, capability) {
		return true
	}
	return slices.Contains(effective.Provider.Definition.Capabilities, capability) && slices.Contains(params.Capabilities, capability)
}

// takesExtension reports whether a backend takes an extension that came with a
// family of models: it is declared, or the model is of the family. A gateway in
// front of such a model can name it as it likes, but hardly without the family's
// name.
func takesExtension(capability, family string, effective modelcatalog.EffectiveModelProvider, params ModelParams) bool {
	return declares(capability, effective, params) || strings.Contains(strings.ToLower(effective.Binding.ModelID), family)
}

func applyBindingAPIFormat(modelAlias string, bindingIndex int, protocol string, params *ModelParams) error {
	apiFormat, err := apiFormatForProtocol(protocol)
	if err != nil {
		return fmt.Errorf("providers.models[%s].backend_refs[%d]: %w", modelAlias, bindingIndex, err)
	}
	if params.APIFormat != "" && params.APIFormat != apiFormat {
		return fmt.Errorf(
			"providers.models[%s] backend_refs resolve to mixed API formats %q and %q",
			modelAlias, params.APIFormat, apiFormat,
		)
	}
	params.APIFormat = apiFormat
	return nil
}

func applyBindingMetadata(
	modelAlias string,
	effective modelcatalog.EffectiveModelProvider,
	params *ModelParams,
	skipKeyFile bool,
) (string, error) {
	binding := effective.Binding
	providerID := effective.Provider.Definition.ID
	for _, capability := range effective.Provider.Definition.UnsupportedCapabilities {
		if !slices.Contains(params.UnsupportedCapabilities, capability) {
			params.UnsupportedCapabilities = append(params.UnsupportedCapabilities, capability)
		}
	}
	params.CacheDirectives = takesExtension("cache_directives", "claude", effective, *params) || strings.EqualFold(params.Publisher, "Anthropic")
	params.ThoughtSignatures = takesExtension("thought_signatures", "gemini", effective, *params)
	params.ThinkingBlockBinding = declares("thinking_block_binding", effective, *params)
	params.MidConversationChanges = declares("mid_conversation_changes", effective, *params)
	params.DeferredTools = params.MidConversationChanges || declares("deferred_tools", effective, *params)
	params.AdditionalTools = modelTakes("additional_tools", effective, *params)
	params.MidConversationEffort = modelTakes("mid_conversation_effort", effective, *params)
	params.ReasoningHistory = cmp.Or(params.ReasoningHistory, effective.Provider.Definition.ReasoningHistory)
	params.SystemMessages = cmp.Or(params.SystemMessages, effective.Provider.Definition.SystemMessages)
	params.ExternalModelIDs[providerID] = binding.ModelID
	if params.HubRepo == "" && effective.Provider.Definition.SupportTier == selfHostedSupportTier {
		params.HubRepo = hubRepoID(binding.ModelID)
	}
	for key, value := range binding.ExternalModelIDs {
		params.ExternalModelIDs[key] = value
	}
	credential, err := resolveProviderCredential(effective.Provider.Instance.Credentials, skipKeyFile)
	if err != nil {
		return "", fmt.Errorf("providers.models[%s]: %w", modelAlias, err)
	}
	if existing := params.AccessKeys[providerID]; existing != "" && credential != "" && existing != credential {
		return "", fmt.Errorf(
			"providers.models[%s] uses multiple %q backends with different static credentials",
			modelAlias, providerID,
		)
	}
	applyBindingCredential(providerID, credential, params)
	applyBindingServiceMetadata(effective, params)
	return credential, nil
}

func applyBindingCredential(providerID, credential string, params *ModelParams) {
	if credential == "" {
		return
	}
	params.AccessKeys[providerID] = credential
	if params.AccessKey == "" {
		params.AccessKey = credential
	}
}

func applyBindingServiceMetadata(effective modelcatalog.EffectiveModelProvider, params *ModelParams) {
	pricing := effective.Binding.Pricing
	if pricing == (modelcatalog.Pricing{}) && effective.CatalogBinding != nil {
		pricing = effective.CatalogBinding.Pricing
	}
	if pricing == (modelcatalog.Pricing{}) && params.AuthoredModel != nil && strings.TrimSpace(params.AuthoredModel.Catalog) == "" {
		pricing = providerListPrice(effective.Provider, effective.Binding.ModelID)
	}
	if params.Pricing == (ModelPricing{}) {
		params.Pricing = modelPricingFromCatalog(pricing)
	}
	if params.Reliability.IsZero() {
		params.Reliability = providerReliabilityFromCatalog(effective.Binding.Reliability)
	}
}

// providerListPrice is the list price a provider's catalog gives the model ID
// a backend calls, for a model declared without catalog: a binding's price,
// or a price list entry's for a model ID with no card. Only the backend's own
// provider is read, and only on that provider's own hosts, so a vllm backend
// or an OpenAI-compatible server serving a vendor's model ID is not priced as
// the vendor.
func providerListPrice(provider modelcatalog.EffectiveProvider, modelID string) modelcatalog.Pricing {
	if !servedByProviderHosts(provider) {
		return modelcatalog.Pricing{}
	}
	for _, binding := range provider.Definition.Models {
		if binding.ID == modelID {
			return binding.Pricing
		}
	}
	for _, entry := range provider.Definition.PriceList {
		if entry.ID == modelID {
			return entry.Pricing
		}
	}
	return modelcatalog.Pricing{}
}

// servedByProviderHosts reports whether every endpoint of a backend is on its
// provider's default base URL host or a host that serves its logins.
func servedByProviderHosts(provider modelcatalog.EffectiveProvider) bool {
	hosts := slices.Clone(CallerCredentialHosts[provider.Definition.ID])
	if host, _, _, err := endpointAddress(provider.Definition.DefaultBaseURL); err == nil {
		hosts = append(hosts, host)
	}
	for _, endpoint := range effectiveProviderURLs(provider) {
		host, _, _, err := endpointAddress(endpoint.url)
		if err != nil || !slices.Contains(hosts, strings.ToLower(strings.TrimSuffix(host, "."))) {
			return false
		}
	}
	return true
}

func appendMaterializedEndpoint(
	cfg *RouterConfig,
	modelAlias string,
	bindingIndex int,
	endpointIndex int,
	endpointURL materializedProviderURL,
	effective modelcatalog.EffectiveModelProvider,
	credential string,
	params *ModelParams,
) error {
	provider := effective.Provider
	endpointName := effectiveEndpointName(
		modelAlias, provider.Instance.Name, endpointURL.name, bindingIndex, endpointIndex,
	)
	profile := materializedProviderProfile(effective, endpointURL.url)
	if err := validateDelegatedProfile(&profile); err != nil {
		return fmt.Errorf("providers.models[%s].backend_refs[%d]: %w", modelAlias, bindingIndex, err)
	}
	cfg.ProviderProfiles[endpointName] = profile
	address, port, scheme, err := endpointAddress(endpointURL.url)
	if err != nil {
		return fmt.Errorf("providers.models[%s].backend_refs[%d]: %w", modelAlias, bindingIndex, err)
	}
	cfg.VLLMEndpoints = append(cfg.VLLMEndpoints, VLLMEndpoint{
		Name: endpointName, Address: address, Port: port, Weight: endpointURL.weight,
		Type: provider.Definition.ID, APIKey: credential, ProviderProfileName: endpointName,
		Model: modelAlias, Protocol: scheme,
		Telemetry: endpointTelemetryFromInstance(provider.Instance.Telemetry),
	})
	params.PreferredEndpoints = append(params.PreferredEndpoints, endpointName)
	return nil
}

// validateDelegatedProfile requires a delegated backend to have a wire
// header that can carry the request's credential.
func validateDelegatedProfile(profile *ProviderProfile) error {
	if !profile.Delegated() {
		return nil
	}
	auth, err := profile.ResolveAuth()
	if err != nil {
		return err
	}
	if auth.Strategy == "none" || strings.TrimSpace(auth.Header) == "" {
		return fmt.Errorf(
			"auth.credential: delegated needs a header to carry the credential; provider %q sends none, set auth.header",
			profile.Type,
		)
	}
	return nil
}

func materializedProviderProfile(
	effective modelcatalog.EffectiveModelProvider,
	baseURL string,
) ProviderProfile {
	provider := effective.Provider
	reasoningTransport := provider.Definition.ReasoningTransport
	var reasoningModes, reasoningEfforts []string
	if effective.CatalogBinding != nil && effective.CatalogBinding.ReasoningTransport != "" {
		reasoningTransport = effective.CatalogBinding.ReasoningTransport
	}
	if provider.Instance.ReasoningTransport != "" {
		reasoningTransport = provider.Instance.ReasoningTransport
	}
	if effective.CatalogBinding != nil {
		reasoningModes = append([]string(nil), effective.CatalogBinding.ReasoningModes...)
		reasoningEfforts = append([]string(nil), effective.CatalogBinding.ReasoningEfforts...)
		if protocolEfforts, ok := effective.CatalogBinding.ReasoningEffortsByProtocol[effective.Binding.Protocol]; ok {
			reasoningEfforts = append([]string(nil), protocolEfforts...)
		}
	}
	return ProviderProfile{
		Type: provider.Definition.ID, Protocol: effective.Binding.Protocol, BaseURL: baseURL,
		ReasoningTransport: reasoningTransport,
		ReasoningModes:     reasoningModes,
		ReasoningEfforts:   reasoningEfforts,
		ExtraHeaders:       mergeProviderHeaders(provider.Definition.DefaultHeaders, provider.Instance.Headers),
		APIVersion:         provider.Instance.APIVersion, AuthHeader: provider.Instance.AuthHeader,
		AuthPrefix: provider.Instance.AuthPrefix, AuthPrefixSet: provider.Instance.AuthPrefixSet,
		ChatPath:       provider.Instance.ChatPath,
		AuthCredential: provider.Instance.AuthCredential,
		TLS:            deploymentTLSFromCatalog(provider.Instance.TLS),
	}
}

func mergeProviderHeaders(defaults, overrides map[string]string) map[string]string {
	if len(defaults) == 0 && len(overrides) == 0 {
		return nil
	}
	result := make(map[string]string, len(defaults)+len(overrides))
	for key, value := range defaults {
		result[key] = value
	}
	for key, value := range overrides {
		result[key] = value
	}
	return result
}

type materializedProviderURL struct {
	name   string
	url    string
	weight int
}

func effectiveProviderURLs(provider modelcatalog.EffectiveProvider) []materializedProviderURL {
	if len(provider.Instance.Endpoints) > 0 {
		result := make([]materializedProviderURL, 0, len(provider.Instance.Endpoints))
		for _, endpoint := range provider.Instance.Endpoints {
			result = append(result, materializedProviderURL{name: endpoint.Name, url: endpoint.URL, weight: endpoint.Weight})
		}
		return result
	}
	baseURL := provider.Instance.BaseURL
	if baseURL == "" {
		baseURL = provider.Definition.DefaultBaseURL
	}
	if baseURL == "" {
		return nil
	}
	return []materializedProviderURL{{name: "primary", url: baseURL, weight: 1}}
}

func effectiveEndpointName(modelAlias, providerName, endpointName string, bindingIndex, endpointIndex int) string {
	if providerName != "" && (endpointName == "" || endpointName == "primary") {
		return providerName
	}
	name := strings.Trim(strings.Join([]string{modelAlias, providerName, endpointName}, "_"), "_")
	if name == "" {
		return fmt.Sprintf("model_%d_endpoint_%d", bindingIndex+1, endpointIndex+1)
	}
	return name
}

func endpointAddress(raw string) (string, int, string, error) {
	parsed, err := url.Parse(endpointURLForParsing(raw))
	if err != nil || parsed.Hostname() == "" {
		return "", 0, "", fmt.Errorf("invalid provider endpoint URL %q", raw)
	}
	port := 0
	if parsed.Port() != "" {
		port, err = strconv.Atoi(parsed.Port())
		if err != nil {
			return "", 0, "", fmt.Errorf("invalid provider endpoint port in %q", raw)
		}
	} else if parsed.Scheme == "https" {
		port = 443
	} else {
		port = 80
	}
	hostname := parsed.Hostname()
	if endpointTemplateToken.MatchString(raw) {
		hostname = endpointTemplateHostname(raw)
	}
	return hostname, port, parsed.Scheme, nil
}

var endpointTemplateToken = regexp.MustCompile(`\{\{[A-Za-z_][A-Za-z0-9_.-]*\}\}|\$\{[A-Za-z_][A-Za-z0-9_]*\}`)

func endpointURLForParsing(raw string) string {
	return endpointTemplateToken.ReplaceAllString(strings.TrimSpace(raw), "catalog-placeholder.invalid")
}

func endpointTemplateHostname(raw string) string {
	authority := raw
	if separator := strings.Index(authority, "://"); separator >= 0 {
		authority = authority[separator+3:]
	}
	if end := strings.IndexAny(authority, "/?#"); end >= 0 {
		authority = authority[:end]
	}
	if colon := strings.LastIndex(authority, ":"); colon >= 0 {
		authority = authority[:colon]
	}
	return strings.Trim(authority, "[]")
}

// resolveProviderCredential reads a backend's key at every load, so a hot
// reload picks up a rotated key file. A validation that reads no external
// asset leaves the file unread, as it leaves an unset variable empty: the
// file may be mounted only where the Router serves the config.
func resolveProviderCredential(credentials modelcatalog.CredentialsRef, skipKeyFile bool) (string, error) {
	switch {
	case credentials.APIKey != "":
		return credentials.APIKey, nil
	case credentials.APIKeyFile != "" && skipKeyFile:
		return "", nil
	case credentials.APIKeyFile != "":
		return readKeyFile("auth.api_key_file", credentials.APIKeyFile)
	case credentials.APIKeyEnv != "":
		return os.Getenv(credentials.APIKeyEnv), nil
	}
	return "", nil
}

func apiFormatForProtocol(protocol string) (string, error) {
	switch protocol {
	case "vllm-sr/systemone@1":
		return APIFormatSystemOne, nil
	case "openai/chat-completions@1":
		return APIFormatChatCompletions, nil
	case "openai/responses@1":
		return APIFormatResponses, nil
	case "anthropic/messages@1":
		return APIFormatMessages, nil
	case "openai/images@1":
		return APIFormatImages, nil
	case "openai/image-edits@1":
		return APIFormatImageEdits, nil
	case "openai/audio-speech@1":
		return APIFormatSpeech, nil
	default:
		return "", fmt.Errorf("protocol %q has no runtime codec", protocol)
	}
}

func modelPricingFromCatalog(pricing modelcatalog.Pricing) ModelPricing {
	return ModelPricing{
		Currency: pricing.Currency, PromptPer1M: pricing.PromptPer1M,
		CompletionPer1M: pricing.CompletionPer1M, CachedInputPer1M: pricing.CachedInputPer1M,
		CacheWritePer1M:   pricing.CacheWritePer1M,
		CacheWrite1hPer1M: pricing.CacheWrite1hPer1M,
	}
}

func providerReliabilityFromCatalog(reliability modelcatalog.Reliability) ProviderReliability {
	converted := ProviderReliability(reliability)
	converted.RetriableStatusCodes = slices.Clone(reliability.RetriableStatusCodes)
	return converted
}

func cloneCatalogIndexResults(source map[string]modelcatalog.IndexResult) map[string]modelcatalog.IndexResult {
	if source == nil {
		return nil
	}
	result := make(map[string]modelcatalog.IndexResult, len(source))
	for key, value := range source {
		result[key] = cloneCatalogIndexResult(value)
	}
	return result
}

func cloneCatalogIndexResultsByEffort(source map[string]map[string]modelcatalog.IndexResult) map[string]map[string]modelcatalog.IndexResult {
	if source == nil {
		return nil
	}
	result := make(map[string]map[string]modelcatalog.IndexResult, len(source))
	for effort, values := range source {
		result[effort] = cloneCatalogIndexResults(values)
	}
	return result
}

func cloneCatalogIndexResult(value modelcatalog.IndexResult) modelcatalog.IndexResult {
	result := value
	if value.Score != nil {
		score := *value.Score
		result.Score = &score
	}
	result.Components = append([]modelcatalog.IndexComponentResult(nil), value.Components...)
	for index := range result.Components {
		if value.Components[index].Value != nil {
			componentValue := *value.Components[index].Value
			result.Components[index].Value = &componentValue
		}
		if value.Components[index].Normalized != nil {
			normalized := *value.Components[index].Normalized
			result.Components[index].Normalized = &normalized
		}
	}
	result.Domains = copyStringFloatMap(value.Domains)
	result.Provenance = append([]string(nil), value.Provenance...)
	return result
}

func copyStringFloatMap(source map[string]float64) map[string]float64 {
	if source == nil {
		return nil
	}
	result := make(map[string]float64, len(source))
	for key, value := range source {
		result[key] = value
	}
	return result
}

func validateEffectiveLoRAReferences(cfg *RouterConfig) error {
	for _, decision := range cfg.Decisions {
		for _, ref := range decision.ModelRefs {
			if ref.LoRAName == "" {
				continue
			}
			params, ok := cfg.ModelConfig[ref.Model]
			if !ok {
				continue
			}
			found := false
			for _, lora := range params.LoRAs {
				if lora.Name == ref.LoRAName {
					found = true
					break
				}
			}
			if !found {
				return fmt.Errorf("%s.lora_name %q is not declared by model card %q", cfg.ScopePath(fmt.Sprintf("decisions[%s].modelRefs[%s]", decision.Name, ref.Model)), ref.LoRAName, params.Catalog)
			}
		}
	}
	return nil
}
