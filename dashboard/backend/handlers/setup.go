package handlers

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"strings"

	"gopkg.in/yaml.v3"

	"github.com/vllm-project/semantic-router/dashboard/backend/auth"
	"github.com/vllm-project/semantic-router/dashboard/backend/recipesetup"
	"github.com/vllm-project/semantic-router/dashboard/backend/safefetch"
	"github.com/vllm-project/semantic-router/dashboard/backend/setupmode"
	routerconfig "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

type SetupStateResponse struct {
	SetupMode bool `json:"setupMode"`
	// Reason explains a config that could not be read, or a legacy --setup-mode
	// value that disagrees with the config file. Omitted when the state resolved
	// cleanly, so the happy-path response shape is unchanged.
	Reason       string `json:"reason,omitempty"`
	ListenerPort int    `json:"listenerPort"`
	Models       int    `json:"models"`
	Decisions    int    `json:"decisions"`
	HasModels    bool   `json:"hasModels"`
	HasDecisions bool   `json:"hasDecisions"`
	CanActivate  bool   `json:"canActivate"`
	// PublicBaseURL is the gateway address clients use, as the deployment
	// declares it in VLLM_SR_PUBLIC_BASE_URL; omitted when it declares none.
	PublicBaseURL string `json:"publicBaseUrl,omitempty"`
	// PublicRequiresKey reports VLLM_SR_PUBLIC_REQUIRES_KEY: clients of the
	// public address send an API key.
	PublicRequiresKey bool `json:"publicRequiresKey,omitempty"`
	// Recipe is the recipe `vllm-sr serve --recipe` started, while its models
	// are being set up; the Router already runs it then.
	Recipe *recipesetup.Selection `json:"recipe,omitempty"`
}

// unreadableConfigReason is used when this handler cannot decode the router
// config but the resolver answered cleanly from the setup block alone.
//
// It never embeds the decoder error, which would quote config values into a
// response served from an unauthenticated endpoint.
const unreadableConfigReason = "the router config could not be read as a canonical config; " +
	"setup state was resolved from its setup.mode block alone"

type SetupConfigRequest struct {
	Config json.RawMessage `json:"config"`
}

type SetupValidateResponse struct {
	Valid       bool            `json:"valid"`
	Config      json.RawMessage `json:"config,omitempty"`
	Models      int             `json:"models"`
	Decisions   int             `json:"decisions"`
	Signals     int             `json:"signals"`
	CanActivate bool            `json:"canActivate"`
}

type SetupActivateResponse struct {
	Status    string `json:"status"`
	SetupMode bool   `json:"setupMode"`
	Message   string `json:"message,omitempty"`
	// GeneratedRuntimeHash is the document this activation saved, when a
	// live-reload deployment reports it pending: the client waits for the
	// Router to report that same hash active instead of treating an already
	// healthy Router as serving the saved config.
	GeneratedRuntimeHash string `json:"generated_runtime_hash,omitempty"`
	// Warnings are the keys the save kept as written, or moved into a new key
	// Secret entry the running pods read only when they start.
	Warnings []routerconfig.ConfigWarning `json:"warnings,omitempty"`
}

type SetupImportRemoteRequest struct {
	URL string `json:"url"`
}

type SetupImportRemoteResponse struct {
	Config      json.RawMessage `json:"config"`
	Models      int             `json:"models"`
	Decisions   int             `json:"decisions"`
	Signals     int             `json:"signals"`
	CanActivate bool            `json:"canActivate"`
	SourceURL   string          `json:"sourceUrl"`
}

type setupConfigSummary struct {
	Models    int
	Decisions int
	Signals   int
}

func SetupStateHandler(configPath string, setupResolver *setupmode.Resolver) http.HandlerFunc {
	public := publicEndpointFromEnv()
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}

		resolution := setupResolver.Resolve()

		facts, err := setupConfigFactsOf(configPath)
		if err != nil {
			// The setup state resolved, so answer rather than 500. The frontend
			// already coerces a failed fetch to "not in setup mode" silently;
			// returning the reason makes the same outcome explainable.
			//
			// SetupMode carries the resolved value, not a hardcoded false. The
			// resolver decodes only the setup block, so it can answer for a
			// config this handler cannot. Reporting false while the bootstrap
			// gate reads true is the split this change exists to remove.
			reason := resolution.Reason
			if reason == "" {
				reason = unreadableConfigReason
			}
			writeSetupStateResponse(w, SetupStateResponse{
				SetupMode:         resolution.Active,
				Reason:            reason,
				ListenerPort:      listenerPortFromListenersBlock(configPath),
				PublicBaseURL:     public.baseURL,
				PublicRequiresKey: public.requiresKey,
				Recipe:            resolution.Recipe,
			})
			return
		}

		resp := SetupStateResponse{
			SetupMode:         resolution.Active,
			Reason:            resolution.Reason,
			ListenerPort:      facts.ListenerPort,
			Models:            facts.Models,
			Decisions:         facts.Decisions,
			HasModels:         facts.Models > 0,
			HasDecisions:      facts.Decisions > 0,
			CanActivate:       facts.Models > 0 && facts.Decisions > 0,
			PublicBaseURL:     public.baseURL,
			PublicRequiresKey: public.requiresKey,
			Recipe:            resolution.Recipe,
		}

		writeSetupStateResponse(w, resp)
	}
}

// setupConfigFacts are what the setup state and Status read from the config
// file: its size in models and decisions, and its first listener.
type setupConfigFacts struct {
	ListenerPort    int
	ListenerAddress string
	ListenerTLS     bool
	Models          int
	Decisions       int
}

// setupConfigFactsOf reads those facts from the config file, decoding and
// summarizing a large configuration once per revision: every page load asks
// for them before the first page renders.
func setupConfigFactsOf(configPath string) (setupConfigFacts, error) {
	data, err := os.ReadFile(configPath)
	if err != nil {
		return setupConfigFacts{}, err
	}
	encoded, err := configViews.get(fmt.Sprintf("setup:%x", sha256.Sum256(data)), func() ([]byte, error) {
		configFile, decodeErr := decodeConfigDocument[setupConfigFile](data)
		if decodeErr != nil {
			return nil, decodeErr
		}
		summary := summarizeSetupConfig(&configFile.CanonicalConfig)
		facts := setupConfigFacts{ListenerPort: firstListenerPort(&configFile), Models: summary.Models, Decisions: summary.Decisions}
		if listeners := configFile.Listeners; len(listeners) > 0 {
			facts.ListenerAddress, facts.ListenerTLS = listeners[0].Address, listeners[0].TLS != nil
		}
		return json.Marshal(facts)
	})
	if err != nil {
		return setupConfigFacts{}, err
	}
	var facts setupConfigFacts
	err = json.Unmarshal(encoded, &facts)
	return facts, err
}

func writeSetupStateResponse(w http.ResponseWriter, resp SetupStateResponse) {
	w.Header().Set("Content-Type", "application/json")
	if err := json.NewEncoder(w).Encode(resp); err != nil {
		http.Error(w, "Failed to encode response", http.StatusInternalServerError)
	}
}

func SetupValidateHandler(configPath string, setupResolver *setupmode.Resolver) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}

		candidate, err := buildSetupCandidateConfig(configPath, r.Body, setupResolver)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		candidate, err = realizeSetupCandidateConfig(configPath, candidate)
		if err != nil {
			http.Error(w, fmt.Sprintf("Setup runtime realization failed: %v", err), http.StatusBadRequest)
			return
		}

		if validationErr := validateSetupCandidate(configPath, candidate); validationErr != nil {
			http.Error(w, fmt.Sprintf("Setup validation failed: %v", validationErr), http.StatusBadRequest)
			return
		}

		summary := summarizeSetupConfig(&candidate.CanonicalConfig)
		configJSON, err := rawJSONMessage(candidate.canonicalTransport())
		if err != nil {
			http.Error(w, fmt.Sprintf("Failed to encode validated config: %v", err), http.StatusInternalServerError)
			return
		}
		resp := SetupValidateResponse{
			Valid:       true,
			Config:      configJSON,
			Models:      summary.Models,
			Decisions:   summary.Decisions,
			Signals:     summary.Signals,
			CanActivate: summary.Models > 0 && summary.Decisions > 0,
		}

		w.Header().Set("Content-Type", "application/json")
		if err := json.NewEncoder(w).Encode(resp); err != nil {
			http.Error(w, "Failed to encode response", http.StatusInternalServerError)
		}
	}
}

func SetupActivateHandler(
	configPath string,
	readonlyMode bool,
	configDir string,
	setupResolver *setupmode.Resolver,
) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}

		if readonlyMode {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusForbidden)
			_ = json.NewEncoder(w).Encode(map[string]string{
				"error":   "readonly_mode",
				"message": "Dashboard is in read-only mode. Setup activation is disabled.",
			})
			return
		}

		candidate, err := buildSetupCandidateConfig(configPath, r.Body, setupResolver)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		candidate, err = realizeSetupCandidateConfig(configPath, candidate)
		if err != nil {
			http.Error(w, fmt.Sprintf("Setup runtime realization failed: %v", err), http.StatusBadRequest)
			return
		}

		if validationErr := validateSetupCandidate(configPath, candidate); validationErr != nil {
			http.Error(w, fmt.Sprintf("Setup activation validation failed: %v", validationErr), http.StatusBadRequest)
			return
		}

		ensureSetupGlobalDefaults(candidate)

		release, lockErr := beginOrdinaryRuntimeConfigMutation(configDir)
		if lockErr != nil {
			writeRuntimeConfigMutationError(w, lockErr)
			return
		}
		defer release()

		// The candidate was validated before acquiring the shared config lock.
		// A concurrent activation may have completed while this request waited.
		if _, setupErr := loadBootstrapConfig(configPath, setupResolver); setupErr != nil {
			http.Error(w, "Setup is no longer active; reload the current configuration", http.StatusConflict)
			return
		}
		previousData, err := os.ReadFile(configPath)
		if err != nil {
			http.Error(w, "Failed to read the current setup configuration", http.StatusInternalServerError)
			return
		}

		yamlData, err := marshalYAMLBytes(candidate.canonicalTransport())
		if err != nil {
			http.Error(w, fmt.Sprintf("Failed to convert config to YAML: %v", err), http.StatusInternalServerError)
			return
		}

		if rejectKeyReferenceRedirect(w, r, previousData, yamlData) || auth.RejectRevokedMutation(w, r) {
			return
		}
		if _, freshErr := checkConfigMapMutationFresh(configPath); freshErr != nil {
			writeConfigPersistenceError(w, freshErr)
			return
		}
		if backupErr := backupCurrentConfig(configPath, configDir); backupErr != nil {
			log.Printf("Setup activation aborted, config backup failed: %v", backupErr)
			http.Error(w, "Setup activation aborted: the config backup could not be written with owner-only permissions.", http.StatusInternalServerError)
			return
		}

		yamlData, saveWarnings, err := persistConfig(configPath, yamlData)
		if err != nil {
			writeConfigPersistenceError(w, err)
			return
		}
		if configActivationDeferred() {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusAccepted)
			_ = json.NewEncoder(w).Encode(SetupActivateResponse{
				Status:    "persisted",
				SetupMode: true,
				Message:   "Setup saved to the Kubernetes ConfigMap. " + rolloutInstruction(),
				Warnings:  saveWarnings,
			})
			return
		}
		if configLiveReload() {
			// The running Router reads the saved setup after the kubelet
			// syncs the directory mount; the local mount still holds the
			// previous revision, so do not parse or sync it here. The client
			// waits for this document's hash to become active rather than
			// treating an already-healthy Router as serving it.
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusAccepted)
			_ = json.NewEncoder(w).Encode(SetupActivateResponse{
				Status:               "pending",
				SetupMode:            true,
				Message:              configLiveReloadPendingMessage,
				GeneratedRuntimeHash: fmt.Sprintf("%x", sha256.Sum256(yamlData)),
				Warnings:             saveWarnings,
			})
			return
		}

		// The config no longer declares setup mode. Drop the cached resolution
		// here, right after the write and before any later step can return
		// early, so every setup surface sees the new state at once. Needed
		// because the write can land in the same mtime tick as the last read.
		setupResolver.Invalidate()

		if _, parseErr := routerconfig.Parse(configPath); parseErr != nil {
			failSetupActivation(w, configPath, previousData, setupResolver, "config_validation")
			return
		}

		if _, err := syncRuntimeConfigForCurrentRuntime(configPath); err != nil {
			failSetupActivation(w, configPath, previousData, setupResolver, "runtime_config_sync")
			return
		}

		// Capture the waiting CLI before publishing the activation: it can switch
		// to starting as soon as the record appears.
		activationMessage := setupActivatedMessage(configPath)
		if err := recordPendingActivation(configPath, yamlData, activationReasonSetup, ""); err != nil {
			log.Printf("Setup activation could not be recorded: %v", err)
			failSetupActivation(w, configPath, previousData, setupResolver, "activation_record")
			return
		}

		w.Header().Set("Content-Type", "application/json")
		if err := json.NewEncoder(w).Encode(SetupActivateResponse{
			Status:    "success",
			SetupMode: false,
			Message:   activationMessage,
			Warnings:  saveWarnings,
		}); err != nil {
			http.Error(w, "Failed to encode response", http.StatusInternalServerError)
		}
	}
}

func ensureSetupGlobalDefaults(configFile *setupConfigFile) {
	if configFile == nil || configFile.Global != nil {
		return
	}

	defaults := routerconfig.DefaultCanonicalGlobal()
	configFile.Global = &defaults
}

func SetupImportRemoteHandler(configPath string, setupResolver *setupmode.Resolver) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}

		if _, err := loadBootstrapConfig(configPath, setupResolver); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}

		var req SetupImportRemoteRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, fmt.Sprintf("invalid request body: %v", err), http.StatusBadRequest)
			return
		}

		importURL, err := normalizeRemoteConfigURL(req.URL)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}

		remoteReq, err := http.NewRequestWithContext(r.Context(), http.MethodGet, importURL, nil)
		if err != nil {
			http.Error(w, fmt.Sprintf("failed to create remote import request: %v", err), http.StatusBadRequest)
			return
		}

		if auth.RejectRevokedMutation(w, r) {
			return
		}
		// The destination is revalidated after DNS and on every redirect, so an
		// import URL cannot be used to reach the cluster from the dashboard.
		resp, err := outboundPolicy(setupImportTimeout).NewClient().Do(remoteReq)
		if err != nil {
			if isForbiddenFetchTarget(err) {
				http.Error(w, "destination is not permitted", http.StatusBadRequest)
				return
			}
			http.Error(w, fmt.Sprintf("failed to fetch remote config: %v", err), http.StatusBadGateway)
			return
		}
		defer resp.Body.Close()

		if resp.StatusCode < http.StatusOK || resp.StatusCode >= http.StatusMultipleChoices {
			http.Error(w, fmt.Sprintf("remote config request failed: HTTP %d", resp.StatusCode), http.StatusBadGateway)
			return
		}

		body, err := safefetch.ReadBounded(resp.Body, setupImportMaxResponseBytes)
		if errors.Is(err, safefetch.ErrResponseTooLarge) {
			http.Error(w, "remote config exceeds the size limit", http.StatusRequestEntityTooLarge)
			return
		}
		if err != nil {
			http.Error(w, fmt.Sprintf("failed to read remote config: %v", err), http.StatusBadGateway)
			return
		}

		remoteConfig, err := parseSetupCanonicalConfig(body)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}

		if validationErr := validateSetupCandidate(configPath, remoteConfig); validationErr != nil {
			http.Error(w, fmt.Sprintf("remote config validation failed: %v", validationErr), http.StatusBadRequest)
			return
		}

		summary := summarizeSetupConfig(&remoteConfig.CanonicalConfig)
		configJSON, err := rawJSONMessage(remoteConfig.canonicalTransport())
		if err != nil {
			http.Error(w, fmt.Sprintf("failed to encode remote config: %v", err), http.StatusInternalServerError)
			return
		}
		if auth.RejectRevokedMutation(w, r) {
			return
		}

		w.Header().Set("Content-Type", "application/json")
		if err := json.NewEncoder(w).Encode(SetupImportRemoteResponse{
			Config:      configJSON,
			Models:      summary.Models,
			Decisions:   summary.Decisions,
			Signals:     summary.Signals,
			CanActivate: summary.Models > 0 && summary.Decisions > 0,
			SourceURL:   importURL,
		}); err != nil {
			http.Error(w, "Failed to encode response", http.StatusInternalServerError)
		}
	}
}

func firstListenerPort(configFile *setupConfigFile) int {
	if configFile == nil || len(configFile.Listeners) == 0 {
		return 0
	}
	return configFile.Listeners[0].Port
}

// listenersBlock is the only part of the config listenerPortFromListenersBlock
// decodes, so a config the full schema rejects (for example an older schema
// version) still reports the port its Router will listen on.
type listenersBlock struct {
	Listeners []struct {
		Port int `yaml:"port"`
	} `yaml:"listeners"`
}

// listenerPortFromListenersBlock returns the first listener's port, or 0 when
// the config cannot be read or declares none. Like the setup resolver, it
// decodes one block alone and never surfaces the parser error.
func listenerPortFromListenersBlock(configPath string) int {
	data, err := os.ReadFile(configPath)
	if err != nil {
		return 0
	}
	var block listenersBlock
	if err := yaml.Unmarshal(data, &block); err != nil || len(block.Listeners) == 0 {
		return 0
	}
	return block.Listeners[0].Port
}

func buildSetupCandidateConfig(
	configPath string,
	bodyReader io.Reader,
	setupResolver *setupmode.Resolver,
) (*setupConfigFile, error) {
	configFile, err := loadBootstrapConfig(configPath, setupResolver)
	if err != nil {
		return nil, err
	}

	var req SetupConfigRequest
	if decodeErr := json.NewDecoder(bodyReader).Decode(&req); decodeErr != nil {
		return nil, fmt.Errorf("invalid request body: %w", decodeErr)
	}
	if len(req.Config) == 0 {
		return nil, fmt.Errorf("config is required")
	}

	requestConfig, err := decodeStrictSetupConfig(req.Config)
	if err != nil {
		return nil, fmt.Errorf("invalid config payload: %w", err)
	}

	merged := *configFile
	merged.CanonicalConfig = mergeSetupCanonicalConfig(configFile.CanonicalConfig, requestConfig.CanonicalConfig)
	if requestConfig.Global != nil {
		merged.globalOverrideRaw = requestConfig.globalOverrideRaw
	}
	merged.Setup = nil
	return &merged, nil
}

// loadBootstrapConfig gates the setup write endpoints on the resolver and
// returns the current config for them to build on.
//
// The gate runs before the read, so a request that must not be served costs no
// file read, and all four setup surfaces share one rule.
func loadBootstrapConfig(configPath string, setupResolver *setupmode.Resolver) (*setupConfigFile, error) {
	if !setupResolver.Active() {
		return nil, fmt.Errorf("setup mode is not active for this workspace")
	}
	configFile, err := readSetupConfigFile(configPath)
	if err != nil {
		return nil, fmt.Errorf("failed to read existing config: %w", err)
	}
	return configFile, nil
}

func normalizeRemoteConfigURL(rawValue string) (string, error) {
	trimmed := strings.TrimSpace(rawValue)
	if trimmed == "" {
		return "", fmt.Errorf("remote config URL is required")
	}

	parsed, err := outboundPolicy(setupImportTimeout).ValidateURL(trimmed)
	if err != nil {
		if errors.Is(err, safefetch.ErrSchemeNotAllowed) {
			return "", fmt.Errorf("remote config URL must use http or https")
		}
		return "", fmt.Errorf("invalid remote config URL: %w", err)
	}

	return parsed.String(), nil
}

func parseSetupCanonicalConfig(raw []byte) (*setupConfigFile, error) {
	parsed, err := decodeStrictSetupConfig(raw)
	if err != nil {
		return nil, fmt.Errorf("failed to parse remote config: %w", err)
	}
	if parsed.Version == "" &&
		len(parsed.Listeners) == 0 &&
		len(parsed.Providers.Models) == 0 &&
		parsed.Global == nil &&
		len(parsed.Entrypoints) == 0 &&
		len(parsed.Recipes) == 0 {
		return nil, fmt.Errorf("remote config is empty")
	}
	parsed.Setup = nil
	return &parsed, nil
}

func validateSetupCandidate(configPath string, configData *setupConfigFile) error {
	if configData == nil {
		return fmt.Errorf("config is required")
	}
	if err := validateCanonicalEndpointRefs(configData.CanonicalConfig); err != nil {
		return err
	}

	yamlData, err := marshalYAMLBytes(configData.canonicalTransport())
	if err != nil {
		return err
	}

	tempDir := filepath.Dir(filepath.Clean(configPath))
	if tempDir == "." || tempDir == "" {
		tempDir = ""
	}
	tempConfigFile, err := os.CreateTemp(tempDir, "vllm-sr-setup-*.yaml")
	if err != nil {
		return err
	}
	tempConfigPath := tempConfigFile.Name()
	if closeErr := tempConfigFile.Close(); closeErr != nil {
		return closeErr
	}
	defer func() {
		_ = os.Remove(tempConfigPath)
	}()

	if writeErr := os.WriteFile(tempConfigPath, yamlData, 0o644); writeErr != nil {
		return writeErr
	}

	parsedConfig, err := routerconfig.Parse(tempConfigPath)
	if err != nil {
		return err
	}
	if len(parsedConfig.VLLMEndpoints) > 0 {
		for _, endpoint := range parsedConfig.VLLMEndpoints {
			if endpoint.ProviderProfileName != "" && endpoint.Address == "" {
				continue
			}
			if endpointErr := validateEndpointAddress(endpoint.Address); endpointErr != nil {
				return endpointErr
			}
		}
	}

	return nil
}

func mergeSetupCanonicalConfig(base, patch routerconfig.CanonicalConfig) routerconfig.CanonicalConfig {
	merged := base
	if patch.Version != "" {
		merged.Version = patch.Version
	}
	if len(patch.Listeners) > 0 {
		merged.Listeners = patch.Listeners
	}
	if len(patch.Providers.Models) > 0 ||
		patch.Providers.Defaults.DefaultModel != "" ||
		patch.Providers.Defaults.DefaultReasoningEffort != "" {
		merged.Providers = patch.Providers
	}
	if len(patch.Entrypoints) > 0 {
		merged.Entrypoints = patch.Entrypoints
	}
	if len(patch.Recipes) > 0 {
		merged.Recipes = patch.Recipes
	}
	if patch.Global != nil {
		merged.Global = patch.Global
	}
	if patch.Evaluation != nil {
		merged.Evaluation = patch.Evaluation
	}
	return merged
}

func backupCurrentConfig(configPath string, configDir string) error {
	existingData, err := readLiveConfig(configPath)
	if err != nil {
		return err
	}
	if _, err := createConfigBackup(configDir, existingData); err != nil {
		return err
	}
	cleanupBackups(configBackupDir(configDir))
	return nil
}
