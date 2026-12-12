package handlers

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"

	"github.com/vllm-project/semantic-router/dashboard/backend/auth"
	"github.com/vllm-project/semantic-router/dashboard/backend/configprojection"
	routerconfig "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// ConfigHandler reads and serves the config as JSON from the local config
// file, built once per revision of the file and credential view, and
// revalidated by its entity tag.
func ConfigHandler(configPath string, readonlyMode bool) http.HandlerFunc {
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
		body, err := configAllView(data, callerCanViewConfigSecrets(r))
		if err != nil {
			log.Printf("Failed to read config: %v", err)
			http.Error(w, "Failed to read config", http.StatusInternalServerError)
			return
		}
		// The editor sends this tag back as the If-Match precondition on save,
		// and UpdateConfigHandler compares its document part with the bytes on
		// disk, so the tag must cover the persisted config rather than the
		// projected body. The view suffix keeps the credential and redacted
		// answers from sharing a tag.
		writeConditionalPayloadWithETag(
			w, r, "application/json", body,
			configETagForView(data, callerCanViewConfigSecrets(r)),
		)
	}
}

// configAllView is the config as ConfigHandler serves it, for one credential
// view.
func configAllView(data []byte, withCredentials bool) ([]byte, error) {
	return configViews.get(fmt.Sprintf("all:%x:%t", sha256.Sum256(data), withCredentials), func() ([]byte, error) {
		cfg, err := decodeConfigDocument[canonicalConfigTransport](data)
		if err != nil {
			return nil, err
		}
		view, err := marshalYAMLBytes(&cfg)
		if err != nil {
			return nil, err
		}
		return configViewPayloadJSON(view, !withCredentials)
	})
}

// ConfigYAMLHandler reads and serves the config as raw YAML text, under the
// same credential and revalidation rules as ConfigHandler.
func ConfigYAMLHandler(configPath string, readonlyMode bool) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}

		data, err := activeConfigYAML(r, configPath)
		if err != nil {
			log.Printf("Failed to read config: %v", err)
			http.Error(w, "Failed to read config", http.StatusInternalServerError)
			return
		}
		writeConditionalPayload(w, r, "text/yaml; charset=utf-8", data)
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
		body, err := catalogPricesView(data)
		var invalid *catalogPricesInvalidError
		if errors.As(err, &invalid) {
			http.Error(w, fmt.Sprintf("Config validation failed: %v", invalid.err), http.StatusUnprocessableEntity)
			return
		}
		if err != nil {
			log.Printf("Error encoding catalog prices: %v", err)
			http.Error(w, "Failed to read catalog prices", http.StatusInternalServerError)
			return
		}
		w.Header().Set("Cache-Control", "no-cache, no-store, must-revalidate")
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(body)
	}
}

type catalogPricesInvalidError struct{ err error }

func (e *catalogPricesInvalidError) Error() string { return e.err.Error() }

// catalogPricesView is the catalog list prices of a revision's models, built
// once per revision: it parses the whole configuration.
func catalogPricesView(data []byte) ([]byte, error) {
	return configViews.get(fmt.Sprintf("prices:%x", sha256.Sum256(data)), func() ([]byte, error) {
		readable, _ := readableRouterConfig(data)
		parsed, err := routerconfig.ParseYAMLBytes(readable)
		if err != nil {
			return nil, &catalogPricesInvalidError{err: err}
		}
		prices := map[string]routerconfig.ModelPricing{}
		for name := range parsed.ModelConfig {
			provenance, priced := parsed.ModelPricingProvenance(name)
			if pricing, ok := parsed.GetFullModelPricing(name); ok && priced && provenance.CatalogListPrice {
				prices[name] = pricing
			}
		}
		return marshalYAMLTaggedJSON(map[string]any{"catalog_list_prices": prices})
	})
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
		// A stale tab sends the ETag of the snapshot it loaded. Refuse the save
		// before any write so it cannot overwrite a newer configuration (#7839).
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

		data, err := readPersistedDashboardConfig(configPath)
		if err != nil {
			data = nil
		}
		body, err := globalDefaultsView(data, callerCanViewConfigSecrets(r))
		if err != nil {
			log.Printf("Error encoding global defaults to JSON: %v", err)
			http.Error(w, "Failed to load defaults", http.StatusInternalServerError)
			return
		}
		writeConditionalPayload(w, r, "application/json", body)
	}
}

// globalDefaultsView is the global block as RouterDefaultsHandler serves it,
// for one credential view; nil data is the defaults alone.
func globalDefaultsView(data []byte, withCredentials bool) ([]byte, error) {
	return configViews.get(fmt.Sprintf("global:%x:%t", sha256.Sum256(data), withCredentials), func() ([]byte, error) {
		defaults := globalDefaultsOf(data)
		if data == nil {
			fallback := routerconfig.DefaultCanonicalGlobal()
			defaults = &fallback
		}
		view, err := marshalYAMLBytes(defaults)
		if err != nil {
			return nil, err
		}
		return configViewPayloadJSON(view, !withCredentials)
	})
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
