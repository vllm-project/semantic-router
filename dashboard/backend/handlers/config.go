package handlers

import (
	"fmt"
	"io"
	"log"
	"net/http"

	"github.com/vllm-project/semantic-router/dashboard/backend/auth"
	"github.com/vllm-project/semantic-router/dashboard/backend/configprojection"
	routerconfig "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// ConfigHandler reads and serves the config as JSON from the local config file.
func ConfigHandler(configPath string, readonlyMode bool) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}

		w.Header().Set("Cache-Control", "no-cache, no-store, must-revalidate")

		configBytes, err := readPersistedDashboardConfig(configPath)
		if err != nil {
			log.Printf("Failed to read config: %v", err)
			http.Error(w, "Failed to read config", http.StatusInternalServerError)
			return
		}
		configData, err := decodeConfigDocument[canonicalConfigTransport](configBytes)
		if err != nil {
			log.Printf("Failed to read config: %v", err)
			http.Error(w, "Failed to read config", http.StatusInternalServerError)
			return
		}
		w.Header().Set("ETag", configETag(configBytes))
		if err := writeConfigViewJSON(w, r, configData); err != nil {
			log.Printf("Error encoding config to JSON: %v", err)
		}
	}
}

// ConfigYAMLHandler reads and serves the config as raw YAML text.
// This is used by the DSL Builder to load the current router config
// and decompile it into DSL via WASM.
func ConfigYAMLHandler(configPath string, readonlyMode bool) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}

		w.Header().Set("Content-Type", "text/yaml; charset=utf-8")
		w.Header().Set("Cache-Control", "no-cache, no-store, must-revalidate")

		data, err := readPersistedDashboardConfig(configPath)
		if err != nil {
			log.Printf("Failed to read config: %v", err)
			http.Error(w, "Failed to read config", http.StatusInternalServerError)
			return
		}
		if !callerCanViewConfigSecrets(r) {
			data, err = redactConfigYAML(data)
			if err != nil {
				log.Printf("Failed to redact configuration credentials: %v", err)
				http.Error(w, "Failed to read config", http.StatusInternalServerError)
				return
			}
		}

		_, _ = w.Write(data)
	}
}

// CatalogPricesHandler serves the catalog list price of each model that sets
// no pricing of its own. The Router's loader reads the config, so the page
// shows the rates the Router prices requests with.
func CatalogPricesHandler(configPath string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}
		data, err := readPersistedDashboardConfig(configPath)
		if err != nil {
			log.Printf("Failed to read config: %v", err)
			http.Error(w, "Failed to read config", http.StatusInternalServerError)
			return
		}
		parsed, err := routerconfig.ParseYAMLBytes(data)
		if err != nil {
			http.Error(w, fmt.Sprintf("Config validation failed: %v", err), http.StatusUnprocessableEntity)
			return
		}
		prices := map[string]routerconfig.ModelPricing{}
		for name := range parsed.ModelConfig {
			provenance, priced := parsed.ModelPricingProvenance(name)
			if pricing, ok := parsed.GetFullModelPricing(name); ok && priced && provenance.CatalogListPrice {
				prices[name] = pricing
			}
		}
		w.Header().Set("Cache-Control", "no-cache, no-store, must-revalidate")
		if err := writeYAMLTaggedJSON(w, map[string]any{"catalog_list_prices": prices}); err != nil {
			log.Printf("Error encoding catalog prices: %v", err)
		}
	}
}

// UpdateConfigHandler replaces config.yaml with a validated full config payload.
// The dashboard editor always sends the whole canonical document, so this path
// intentionally does not deep-merge into any legacy on-disk layout.
// After writing, it synchronously propagates the change to the managed runtime
// so Router and Envoy pick up the new config before the API returns success.
func UpdateConfigHandler(configPath string, readonlyMode bool, configDir string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost && r.Method != http.MethodPut {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}

		// Check read-only mode
		if readonlyMode {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusForbidden)
			if err := writeYAMLTaggedJSON(w, map[string]string{
				"error":   "readonly_mode",
				"message": "Dashboard is in read-only mode. Configuration editing is disabled.",
			}); err != nil {
				log.Printf("Error encoding readonly response: %v", err)
			}
			return
		}

		configData, err := decodeYAMLTaggedBody[canonicalConfigTransport](r.Body)
		if err != nil {
			http.Error(w, fmt.Sprintf("Invalid request body: %v", err), http.StatusBadRequest)
			return
		}
		if validationErr := validateCanonicalEndpointRefs(configData.CanonicalConfig); validationErr != nil {
			http.Error(w, fmt.Sprintf("Config validation failed: %v", validationErr), http.StatusBadRequest)
			return
		}
		release, lockErr := beginOrdinaryRuntimeConfigMutation(configDir)
		if lockErr != nil {
			writeRuntimeConfigMutationError(w, lockErr)
			return
		}
		defer release()

		// Read existing config so runtime rollback can restore the previous file if needed.
		existingData, err := readPersistedDashboardConfig(configPath)
		if err != nil {
			log.Printf("Failed to read existing config: %v", err)
			http.Error(w, "Failed to read existing config", http.StatusInternalServerError)
			return
		}
		if !configETagMatches(r.Header.Get("If-Match"), existingData) {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusConflict)
			if writeErr := writeYAMLTaggedJSON(w, map[string]string{
				"error":   "config_conflict",
				"message": "The configuration changed since it was loaded. Reload before saving again.",
			}); writeErr != nil {
				log.Printf("Error encoding conflict response: %v", writeErr)
			}
			return
		}

		yamlData, err := marshalYAMLBytes(configData)
		if err != nil {
			http.Error(w, fmt.Sprintf("Failed to convert to YAML: %v", err), http.StatusInternalServerError)
			return
		}

		yamlData, err = restoreConfigSecrets(existingData, yamlData)
		if err != nil {
			http.Error(w, "Invalid redacted configuration credentials", http.StatusBadRequest)
			return
		}
		if rejectKeyReferenceRedirect(w, r, existingData, yamlData) {
			return
		}
		parsedConfig, err := routerconfig.ParseYAMLBytes(yamlData)
		if err != nil {
			http.Error(w, fmt.Sprintf("Config validation failed: %v", err), http.StatusBadRequest)
			return
		}
		warnings := savedConfigWarnings(existingData, parsedConfig)

		// Explicitly validate vLLM endpoints (Parse doesn't validate endpoints by default)
		if len(parsedConfig.VLLMEndpoints) > 0 {
			for _, endpoint := range parsedConfig.VLLMEndpoints {
				if endpoint.ProviderProfileName != "" && endpoint.Address == "" {
					continue
				}
				if addressErr := validateEndpointAddress(endpoint.Address); addressErr != nil {
					http.Error(w, fmt.Sprintf("Config validation failed: vLLM endpoint '%s' address validation failed: %v\n\nSupported formats:\n- IPv4: 192.168.1.1, 127.0.0.1\n- IPv6: ::1, 2001:db8::1\n- DNS names: localhost, example.com, api.example.com\n\nUnsupported formats:\n- Protocol prefixes: http://, https://\n- Paths: /api/v1, /health\n- Ports in address: use 'port' field instead", endpoint.Name, addressErr), http.StatusBadRequest)
					return
				}
			}
		}

		if auth.RejectRevokedMutation(w, r) {
			return
		}
		yamlData, keptKeys, err := persistConfig(configPath, yamlData)
		if err != nil {
			writeConfigPersistenceError(w, err)
			return
		}
		warnings = append(warnings, keptKeys...)
		if rejectRevokedConfigAndRestore(w, r, configPath, configDir, existingData) {
			return
		}

		pending, applyErr := applyWrittenConfig(configPath, configDir, existingData, true)
		if applyErr != nil {
			http.Error(w, formatRuntimeApplyError("Failed to apply config to runtime", applyErr), http.StatusInternalServerError)
			return
		}
		if rejectRevokedConfigAndRestore(w, r, configPath, configDir, existingData) {
			return
		}
		if configActivationDeferred() {
			writeDeferredConfigResponse(w, warnings)
			return
		}

		refreshConfigProjection(configprojection.RefreshInput{
			Version:     newActivationVersion(),
			Source:      configprojection.SourceManual,
			YAMLBytes:   yamlData,
			DSLSnapshot: readArchivedDSL(configDir),
		})

		if pending.status != "" {
			writePendingResponse(w, "", pending, warnings)
			return
		}
		writeConfigSavedResponse(w, warnings)
	}
}

// RouterDefaultsHandler returns effective canonical global config merged from
// router-owned defaults plus any current config.yaml global overrides.
func RouterDefaultsHandler(configPath string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}

		defaults, err := currentGlobalDefaults(configPath)
		if err != nil {
			http.Error(w, fmt.Sprintf("Failed to load defaults: %v", err), http.StatusInternalServerError)
			return
		}

		if err := writeConfigViewJSON(w, r, defaults); err != nil {
			log.Printf("Error encoding global defaults to JSON: %v", err)
		}
	}
}

// UpdateRouterDefaultsHandler updates the canonical global override block in
// config.yaml. The body is a JSON merge patch of that block: a null value
// removes its key.
func UpdateRouterDefaultsHandler(configPath string, readonlyMode bool, configDir string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost && r.Method != http.MethodPut {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}

		// Check read-only mode
		if readonlyMode {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusForbidden)
			if err := writeYAMLTaggedJSON(w, map[string]string{
				"error":   "readonly_mode",
				"message": "Dashboard is in read-only mode. Configuration editing is disabled.",
			}); err != nil {
				log.Printf("Error encoding readonly response: %v", err)
			}
			return
		}

		rawPatch, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, fmt.Sprintf("Invalid request body: %v", err), http.StatusBadRequest)
			return
		}
		release, lockErr := beginOrdinaryRuntimeConfigMutation(configDir)
		if lockErr != nil {
			writeRuntimeConfigMutationError(w, lockErr)
			return
		}
		defer release()

		existingData, err := readPersistedDashboardConfig(configPath)
		if err != nil {
			log.Printf("Failed to read config: %v", err)
			http.Error(w, "Failed to read config", http.StatusInternalServerError)
			return
		}

		yamlData, err := mergeGlobalOverridePatchYAML(existingData, rawPatch)
		if err != nil {
			http.Error(w, fmt.Sprintf("Config validation failed: %v", err), http.StatusBadRequest)
			return
		}

		yamlData, err = restoreConfigSecrets(existingData, yamlData)
		if err != nil {
			http.Error(w, "Invalid redacted configuration credentials", http.StatusBadRequest)
			return
		}
		if rejectKeyReferenceRedirect(w, r, existingData, yamlData) {
			return
		}
		parsedConfig, err := routerconfig.ParseYAMLBytes(yamlData)
		if err != nil {
			http.Error(w, fmt.Sprintf("Config validation failed: %v", err), http.StatusBadRequest)
			return
		}
		warnings := savedConfigWarnings(existingData, parsedConfig)

		if auth.RejectRevokedMutation(w, r) {
			return
		}
		_, keptKeys, err := persistConfig(configPath, yamlData)
		if err != nil {
			writeConfigPersistenceError(w, err)
			return
		}
		warnings = append(warnings, keptKeys...)
		if rejectRevokedConfigAndRestore(w, r, configPath, configDir, existingData) {
			return
		}

		pending, applyErr := applyWrittenConfig(configPath, configDir, existingData, true)
		if applyErr != nil {
			http.Error(w, formatRuntimeApplyError("Failed to apply config to runtime", applyErr), http.StatusInternalServerError)
			return
		}
		if rejectRevokedConfigAndRestore(w, r, configPath, configDir, existingData) {
			return
		}
		if configActivationDeferred() {
			writeDeferredConfigResponse(w, warnings)
			return
		}

		if pending.status != "" {
			writePendingResponse(w, "", pending, warnings)
			return
		}
		writeConfigSavedResponse(w, warnings)
	}
}
