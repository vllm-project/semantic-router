package handlers

import (
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"regexp"
	"strings"
	"sync"

	"gopkg.in/yaml.v3"
	sigsyaml "sigs.k8s.io/yaml"

	"github.com/vllm-project/semantic-router/dashboard/backend/auth"
	"github.com/vllm-project/semantic-router/dashboard/backend/configprojection"
	routerconfig "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/dsl"
)

// deployMu ensures only one deploy operation at a time
var deployMu sync.Mutex

// maxBackups is the maximum number of config backups to keep
const maxBackups = 10

// DeployRequest is the JSON body for a DSL deploy request
type DeployRequest struct {
	// YAML is the compiled config YAML from the DSL compiler (user-friendly format)
	YAML string `json:"yaml"`
	// DSL is the original DSL source (archived for audit trail)
	DSL string `json:"dsl,omitempty"`
	// BaseYAML is the full canonical config imported into the builder, if any.
	// Routing-only fragments are ignored as merge bases.
	BaseYAML string `json:"baseYaml,omitempty"`
	// Mode controls how the DSL-owned config surface is applied. Merge is the
	// backward-compatible default for partial API fragments. Replace atomically
	// replaces recipes, entrypoints and model facts while preserving the static
	// deployment config outside that surface.
	Mode DeployMode `json:"mode,omitempty"`
}

// DeployMode defines the update semantics for a compiled routing fragment.
type DeployMode string

const (
	DeployModeMerge   DeployMode = "merge"
	DeployModeReplace DeployMode = "replace"
)

// DeployResponse is the JSON response for a deploy operation
type DeployResponse struct {
	Status  string `json:"status"`
	Version string `json:"version"`
	Message string `json:"message,omitempty"`
}

// deployedResponse answers a deploy with the Router's warnings about the
// deployed config.
type deployedResponse struct {
	DeployResponse
	Warnings []routerconfig.ConfigWarning `json:"warnings,omitempty"`
}

// ConfigVersion represents a backup version entry
type ConfigVersion struct {
	Version   string `json:"version"`
	Timestamp string `json:"timestamp"`
	Source    string `json:"source"` // "dsl" or "manual"
	Filename  string `json:"filename"`
}

// DeployPreviewResponse contains the before/after YAML for diff comparison
type DeployPreviewResponse struct {
	Current string `json:"current"` // Current config.yaml content
	Preview string `json:"preview"` // What config.yaml will look like after deploy
}

// DeployPreviewHandler returns the current config and the merged preview
// so the frontend can show a side-by-side diff before confirming deploy.
// POST /api/router/config/deploy/preview
func DeployPreviewHandler(configPath string, readonlyMode bool) http.HandlerFunc {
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
				"message": "Dashboard is in read-only mode. Deploy is disabled.",
			})
			return
		}

		var req DeployRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, fmt.Sprintf("Invalid request body: %v", err), http.StatusBadRequest)
			return
		}

		if strings.TrimSpace(req.YAML) == "" {
			http.Error(w, "YAML content is required", http.StatusBadRequest)
			return
		}

		if _, err := decodeYAMLTaggedBytes[routingFragmentDocument]([]byte(req.YAML)); err != nil {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadRequest)
			_ = json.NewEncoder(w).Encode(map[string]string{
				"error":   "yaml_parse_error",
				"message": fmt.Sprintf("Invalid YAML syntax: %v", err),
			})
			return
		}

		currentData, err := readPersistedDashboardConfig(configPath)
		currentForDiffBytes := currentData
		if err != nil {
			currentForDiffBytes = []byte("# No existing config\n")
		}

		previewBytes, err := mergeDeployPayload(currentData, req)
		if err != nil {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadRequest)
			_ = json.NewEncoder(w).Encode(map[string]string{
				"error":   "deploy_preview_error",
				"message": err.Error(),
			})
			return
		}

		if !callerCanViewConfigSecrets(r) {
			currentForDiffBytes, err = redactConfigYAML(currentForDiffBytes)
			if err == nil {
				previewBytes, err = redactConfigYAML(previewBytes)
			}
			if err != nil {
				http.Error(w, "Failed to prepare configuration preview", http.StatusInternalServerError)
				return
			}
		}
		w.Header().Set("Cache-Control", "private, no-store")
		currentForDiff := canonicalizeYAMLForDiff(currentForDiffBytes)
		previewForDiff := canonicalizeYAMLForDiff(previewBytes)

		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(DeployPreviewResponse{
			Current: currentForDiff,
			Preview: previewForDiff,
		})
	}
}

// DeployHandler handles DSL config deployment.
// It writes the user-facing config.yaml, then synchronously propagates the
// change to Router and Envoy before returning success.
//
// POST /api/router/config/deploy
func DeployHandler(configPath string, readonlyMode bool, configDir string) http.HandlerFunc {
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
				"message": "Dashboard is in read-only mode. Deploy is disabled.",
			})
			return
		}

		var req DeployRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, fmt.Sprintf("Invalid request body: %v", err), http.StatusBadRequest)
			return
		}

		if strings.TrimSpace(req.YAML) == "" {
			http.Error(w, "YAML content is required", http.StatusBadRequest)
			return
		}

		log.Printf("[Deploy] Received: YAML=%d bytes, DSL=%d bytes", len(req.YAML), len(req.DSL))

		deployDirectWrite(w, r, configPath, configDir, req)
	}
}

// RollbackHandler rolls back to a specific backup version and synchronously
// propagates the restored config to Router and Envoy.
// POST /api/router/config/rollback
func RollbackHandler(configPath string, readonlyMode bool, configDir string) http.HandlerFunc {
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
				"message": "Dashboard is in read-only mode. Rollback is disabled.",
			})
			return
		}

		var rollbackReq struct {
			Version string `json:"version"`
		}
		if err := json.NewDecoder(r.Body).Decode(&rollbackReq); err != nil {
			http.Error(w, fmt.Sprintf("Invalid request body: %v", err), http.StatusBadRequest)
			return
		}
		if rollbackReq.Version == "" {
			http.Error(w, "version is required", http.StatusBadRequest)
			return
		}

		rollbackDirectWrite(w, r, configPath, configDir, rollbackReq.Version)
	}
}

// ConfigVersionsHandler lists available backup versions from local backup directory.
// GET /api/router/config/versions
func ConfigVersionsHandler(configPath string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}

		versionsLocalList(w, configPath)
	}
}

// ==================== Deploy: write canonical config.yaml ====================

func deployDirectWrite(w http.ResponseWriter, r *http.Request, configPath string, configDir string, req DeployRequest) {
	release, err := beginOrdinaryRuntimeConfigMutation(configDir)
	if err != nil {
		writeRuntimeConfigMutationError(w, err)
		return
	}
	defer release()

	fragmentBytes := []byte(req.YAML)
	if _, decodeErr := decodeYAMLTaggedBytes[routingFragmentDocument](fragmentBytes); decodeErr != nil {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_ = json.NewEncoder(w).Encode(map[string]string{
			"error":   "yaml_parse_error",
			"message": fmt.Sprintf("Invalid YAML syntax: %v", decodeErr),
		})
		return
	}

	existingData, err := readLiveConfig(configPath)
	if err != nil {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusInternalServerError)
		_ = json.NewEncoder(w).Encode(map[string]string{
			"error":   "config_read_failed",
			"message": "Deploy aborted: the current config could not be read, so it cannot be merged or backed up.",
		})
		log.Printf("[Deploy] aborted, current config unreadable: %v", err)
		return
	}

	// Step 2: Deep merge the routing fragment into the deploy base.
	yamlBytes, err := mergeDeployPayload(existingData, req)
	if err != nil {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_ = json.NewEncoder(w).Encode(map[string]string{
			"error":   "config_merge_error",
			"message": err.Error(),
		})
		return
	}

	if rejectKeyReferenceRedirect(w, r, existingData, yamlBytes) {
		return
	}

	warnings, err := validateMergedDeploy(existingData, yamlBytes)
	if err != nil {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_ = json.NewEncoder(w).Encode(map[string]string{
			"error":   "config_validation_error",
			"message": fmt.Sprintf("Merged config validation failed: %v", err),
		})
		return
	}

	if auth.RejectRevokedMutation(w, r) {
		return
	}
	if _, err = checkConfigMapMutationFresh(configPath); err != nil {
		writeConfigPersistenceError(w, err)
		return
	}

	// Step 3: Create backup of current config
	version, backupErr := createConfigBackup(configDir, existingData)
	if backupErr != nil {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusInternalServerError)
		_ = json.NewEncoder(w).Encode(map[string]string{
			"error":   "config_backup_failed",
			"message": "Deploy aborted: the config backup could not be written with owner-only permissions.",
		})
		log.Printf("[Deploy] aborted, config backup failed: %v", backupErr)
		return
	}

	// Step 4: Archive DSL source (for audit trail)
	archiveDeployDSL(configDir, req.DSL)

	// Step 5: Atomic write to config.yaml
	if auth.RejectRevokedMutation(w, r) {
		return
	}
	yamlBytes, keptKeys, err := persistConfig(configPath, yamlBytes)
	if err != nil {
		writeConfigPersistenceError(w, err)
		return
	}
	warnings = append(warnings, keptKeys...)
	if rejectRevokedConfigAndRestore(w, r, configPath, configDir, existingData) {
		return
	}

	log.Printf("[Deploy] Config written to %s: version=%s, size=%d bytes", configPath, version, len(yamlBytes))

	// Step 6: Propagate the new config to the managed runtime before returning.
	pending, applyErr := applyWrittenConfig(configPath, configDir, existingData, true)
	if applyErr != nil {
		http.Error(w, formatRuntimeApplyError("Failed to apply deployed config to runtime", applyErr), http.StatusInternalServerError)
		return
	}
	if rejectRevokedConfigAndRestore(w, r, configPath, configDir, existingData) {
		return
	}

	// Step 7: Clean up old backups (keep only maxBackups most recent)
	cleanupBackups(configBackupDir(configDir))
	if configActivationDeferred() {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusAccepted)
		_ = json.NewEncoder(w).Encode(deployedResponse{DeployResponse: DeployResponse{
			Status:  "persisted",
			Version: version,
			Message: "Configuration saved to the Kubernetes ConfigMap. " + rolloutInstruction(),
		}, Warnings: warnings})
		return
	}

	refreshConfigProjection(configprojection.RefreshInput{
		Version:     newActivationVersion(),
		Source:      configprojection.SourceDSL,
		YAMLBytes:   yamlBytes,
		DSLSnapshot: req.DSL,
	})

	if pending.status != "" {
		writePendingResponse(w, version, pending, warnings)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(deployedResponse{DeployResponse: DeployResponse{
		Status:  "success",
		Version: version,
		Message: fmt.Sprintf("Config deployed successfully. %s updated.", hasBeenUpdated()),
	}, Warnings: warnings})
}

// validateMergedDeploy checks a merged deploy document as the Router loads
// it with its own environment, which the Dashboard may not share, and returns
// the Router's warnings about it.
func validateMergedDeploy(previous, data []byte) ([]routerconfig.ConfigWarning, error) {
	if err := routerconfig.ValidateYAMLBytesDeferringEnv(data); err != nil {
		return nil, err
	}
	// Warnings are advisory: a typed parse may refuse a ${VAR} reference
	// that the deferred check accepted.
	cfg, err := routerconfig.ParseYAMLBytesDeferringEnv(data)
	if err != nil {
		return []routerconfig.ConfigWarning{}, nil
	}
	return savedConfigWarnings(previous, cfg), nil
}

func mergeDeployPayload(currentData []byte, req DeployRequest) ([]byte, error) {
	fragmentBytes := []byte(req.YAML)
	baseData, err := resolveDeployBaseYAML(currentData, req.BaseYAML)
	if err != nil {
		return nil, err
	}
	if len(baseData) == 0 {
		return fragmentBytes, nil
	}
	if req.Mode != "" && req.Mode != DeployModeMerge && req.Mode != DeployModeReplace {
		return nil, fmt.Errorf("unsupported deploy mode %q", req.Mode)
	}

	baseDoc, err := parseYAMLDocument(baseData)
	if err != nil {
		return nil, fmt.Errorf("failed to parse deploy base config: %w", err)
	}
	baseRoot, err := documentMappingNode(baseDoc)
	if err != nil {
		return nil, fmt.Errorf("failed to parse deploy base config: %w", err)
	}

	fragmentDoc, err := parseYAMLDocument(fragmentBytes)
	if err != nil {
		return nil, fmt.Errorf("failed to parse compiled routing fragment: %w", err)
	}
	fragmentRoot, err := documentMappingNode(fragmentDoc)
	if err != nil {
		return nil, fmt.Errorf("failed to parse compiled routing fragment: %w", err)
	}
	fragmentConfig, err := decodeYAMLTaggedBytes[routingFragmentDocument](fragmentBytes)
	if err != nil {
		return nil, fmt.Errorf("failed to parse compiled routing fragment: %w", err)
	}

	if mergeErr := mergeDSLOwnedNodes(baseRoot, fragmentRoot, req.Mode); mergeErr != nil {
		return nil, mergeErr
	}
	if mergeErr := mergeFragmentGlobalNode(baseRoot, fragmentConfig.Global); mergeErr != nil {
		return nil, mergeErr
	}

	mergedYAML, err := marshalYAMLDocument(baseDoc)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal merged config: %w", err)
	}
	return restoreConfigSecrets(currentData, mergedYAML)
}

// mergeDSLOwnedNodes applies only the configuration surface owned by the DSL:
// recipes, entrypoints and the model facts on providers.models. Recipes and
// entrypoints have identity and ordering semantics, so a supplied list is
// replaced as one unit; in merge mode an omitted list remains untouched and a
// supplied recipe keeps the fields of the base recipe of its name it omits.
func mergeDSLOwnedNodes(baseRoot, fragmentRoot *yaml.Node, mode DeployMode) error {
	preserveBaseRecipeFields(baseRoot, fragmentRoot)
	preserveBaseDecisionFields(baseRoot, fragmentRoot)
	if mode == DeployModeReplace && mappingValueNode(fragmentRoot, "recipes") == nil {
		return fmt.Errorf("compiled routing fragment must contain recipes")
	}
	if mode != DeployModeReplace {
		if err := mergeBaseRecipes(baseRoot, fragmentRoot); err != nil {
			return err
		}
	}
	for _, section := range []string{"recipes", "entrypoints"} {
		if value := mappingValueNode(fragmentRoot, section); value != nil {
			setMappingValueNode(baseRoot, section, value)
		} else if mode == DeployModeReplace {
			deleteMappingValueNode(baseRoot, section)
		}
	}
	return mergeFragmentModelFacts(baseRoot, fragmentRoot)
}

func mergeBaseRecipes(baseRoot, fragmentRoot *yaml.Node) error {
	base := sequenceItemsByName(mappingValueNode(baseRoot, "recipes"))
	for _, recipe := range sequenceItems(mappingValueNode(fragmentRoot, "recipes")) {
		baseRecipe, ok := base[itemName(recipe)]
		if !ok {
			continue
		}
		merged := cloneYAMLNode(baseRecipe)
		if err := mergeMappingNodes(merged, recipe); err != nil {
			return fmt.Errorf("failed to merge recipe %s: %w", itemName(recipe), err)
		}
		*recipe = *merged
	}
	return nil
}

// mergeFragmentModelFacts makes the fragment's providers.models facts the
// facts of the deployed models, as dsl.MergeRoutingIntoBase does: a base model
// keeps its transport, and a model only the fragment names joins as a fact-only
// entry.
func mergeFragmentModelFacts(baseRoot, fragmentRoot *yaml.Node) error {
	declared := sequenceItems(mappingValueNode(mappingValueNode(fragmentRoot, "providers"), "models"))
	if len(declared) == 0 {
		return nil
	}
	providers, err := ensureMappingNode(baseRoot, "providers")
	if err != nil {
		return err
	}
	models := mappingValueNode(providers, "models")
	if models == nil {
		setMappingValueNode(providers, "models", &yaml.Node{Kind: yaml.SequenceNode, Tag: "!!seq"})
		models = mappingValueNode(providers, "models")
	}
	if models.Kind != yaml.SequenceNode {
		return fmt.Errorf("config providers.models must be a YAML sequence")
	}
	base := sequenceItemsByName(models)
	for _, model := range sequenceItems(models) {
		// The DSL owns only the MODEL-block facts; facts the grammar cannot
		// state stay on the base provider model through a replace deploy.
		for _, field := range dsl.ExpressibleModelFactFields() {
			deleteMappingValueNode(model, field)
		}
	}
	for _, model := range declared {
		target, ok := base[itemName(model)]
		if !ok {
			models.Content = append(models.Content, model)
			continue
		}
		for _, field := range routerconfig.ModelFactFields() {
			if value := mappingValueNode(model, field); value != nil {
				setMappingValueNode(target, field, value)
			}
		}
	}
	return nil
}

func mergeFragmentGlobalNode(baseRoot *yaml.Node, fragment *globalFragment) error {
	if fragment == nil || fragment.Services == nil || fragment.Services.RateLimit == nil {
		return nil
	}

	global, err := ensureMappingNode(baseRoot, "global")
	if err != nil {
		return err
	}
	services, err := ensureMappingNode(global, "services")
	if err != nil {
		return err
	}
	rateLimit := &yaml.Node{}
	if err := rateLimit.Encode(fragment.Services.RateLimit); err != nil {
		return fmt.Errorf("failed to encode global.services.ratelimit: %w", err)
	}
	setMappingValueNode(services, "ratelimit", rateLimit)
	return nil
}

func ensureMappingNode(parent *yaml.Node, key string) (*yaml.Node, error) {
	value := mappingValueNode(parent, key)
	if value == nil {
		setMappingValueNode(parent, key, &yaml.Node{Kind: yaml.MappingNode, Tag: "!!map"})
		value = mappingValueNode(parent, key)
	}
	if value.Kind != yaml.MappingNode {
		return nil, fmt.Errorf("config %s block must be a YAML mapping", key)
	}
	return value, nil
}

func resolveDeployBaseYAML(currentData []byte, providedBase string) ([]byte, error) {
	if strings.TrimSpace(providedBase) == "" {
		return currentData, nil
	}

	providedBaseBytes := []byte(providedBase)
	if _, err := parseYAMLDocument(providedBaseBytes); err != nil {
		return nil, fmt.Errorf("invalid imported base config: %w", err)
	}
	looksLikeFullBase, err := looksLikeFullCanonicalDeployBase(providedBaseBytes)
	if err != nil {
		return nil, fmt.Errorf("invalid imported base config: %w", err)
	}
	if !looksLikeFullBase {
		return currentData, nil
	}
	return providedBaseBytes, nil
}

func looksLikeFullCanonicalDeployBase(raw []byte) (bool, error) {
	doc, err := parseYAMLDocument(raw)
	if err != nil {
		return false, err
	}
	root, err := documentMappingNode(doc)
	if err != nil {
		return false, err
	}
	if mappingValueNode(root, "recipes") == nil {
		return false, nil
	}

	for _, key := range []string{"version", "listeners", "providers", "global"} {
		if mappingValueNode(root, key) != nil {
			return true, nil
		}
	}
	return false, nil
}

func rollbackDirectWrite(w http.ResponseWriter, r *http.Request, configPath string, configDir string, version string) {
	release, err := beginOrdinaryRuntimeConfigMutation(configDir)
	if err != nil {
		writeRuntimeConfigMutationError(w, err)
		return
	}
	defer release()

	// Find backup file
	backupData, err := readConfigBackup(configDir, version)
	if err != nil {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusNotFound)
		_ = json.NewEncoder(w).Encode(map[string]string{
			"error":   "version_not_found",
			"message": fmt.Sprintf("Backup version %s not found", version),
		})
		return
	}

	// Validate backup YAML syntax
	if _, unmarshalErr := parseYAMLDocument(backupData); unmarshalErr != nil {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_ = json.NewEncoder(w).Encode(map[string]string{
			"error":   "backup_invalid",
			"message": fmt.Sprintf("Backup config has invalid YAML: %v", unmarshalErr),
		})
		return
	}

	if auth.RejectRevokedMutation(w, r) {
		return
	}
	if _, err = checkConfigMapMutationFresh(configPath); err != nil {
		writeConfigPersistenceError(w, err)
		return
	}

	// Back up current config before rollback
	existingData, snapshotErr := snapshotCurrentConfigBeforeRollback(configPath, configDir)
	if snapshotErr != nil {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusInternalServerError)
		_ = json.NewEncoder(w).Encode(map[string]string{
			"error":   "config_backup_failed",
			"message": "Rollback aborted: the pre-rollback snapshot could not be written with owner-only permissions.",
		})
		log.Printf("[Rollback] aborted, pre-rollback snapshot failed: %v", snapshotErr)
		return
	}

	// Atomic write to config.yaml
	if auth.RejectRevokedMutation(w, r) {
		return
	}
	if backupData, _, err = persistConfig(configPath, backupData); err != nil {
		writeConfigPersistenceError(w, err)
		return
	}
	if rejectRevokedConfigAndRestore(w, r, configPath, configDir, existingData) {
		return
	}

	log.Printf("[Rollback] Config rolled back to version %s, written to %s", version, configPath)

	pending, applyErr := applyWrittenConfig(configPath, configDir, existingData, true)
	if applyErr != nil {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusInternalServerError)
		_ = json.NewEncoder(w).Encode(map[string]string{
			"error":   "config_activation_failed",
			"message": formatRuntimeApplyError("Failed to apply rolled back config to runtime", applyErr),
		})
		return
	}
	if rejectRevokedConfigAndRestore(w, r, configPath, configDir, existingData) {
		return
	}
	if configActivationDeferred() {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusAccepted)
		_ = json.NewEncoder(w).Encode(DeployResponse{
			Status:  "persisted",
			Version: version,
			Message: "Rollback saved to the Kubernetes ConfigMap. " + rolloutInstruction(),
		})
		return
	}

	refreshConfigProjection(configprojection.RefreshInput{
		Version:     version,
		Source:      configprojection.SourceRollback,
		YAMLBytes:   backupData,
		DSLSnapshot: readArchivedDSL(configDir),
	})

	if pending.status != "" {
		writePendingResponse(w, version, pending, nil)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(DeployResponse{
		Status:  "success",
		Version: version,
		Message: fmt.Sprintf("Rolled back to version %s. %s updated.", version, hasBeenUpdated()),
	})
}

// canonicalizeYAMLForDiff converts YAML into a normalized representation so
// order-only key changes do not produce noisy diffs in the preview modal.
func canonicalizeYAMLForDiff(raw []byte) string {
	text := string(raw)
	if strings.TrimSpace(text) == "" {
		return text
	}
	if strings.Contains(text, "# No existing config") {
		return text
	}

	if looksLikeFullBase, err := looksLikeFullCanonicalDeployBase(raw); err == nil && looksLikeFullBase {
		if configData, decodeErr := decodeConfigDocument[routerconfig.CanonicalConfig](raw); decodeErr == nil {
			// The typed global would show an unset value as 0 or false.
			shown := canonicalConfigTransport{CanonicalConfig: configData, globalOverrideRaw: writtenGlobal(raw)}
			if canonical, marshalErr := marshalYAMLBytes(shown); marshalErr == nil {
				return string(canonical)
			}
		}
	}
	if fragment, err := decodeYAMLTaggedBytes[routingFragmentDocument](raw); err == nil {
		if canonical, marshalErr := marshalYAMLBytes(fragment); marshalErr == nil {
			return string(canonical)
		}
	}
	return text
}

var notPlainASCII = regexp.MustCompile(`[^ -~]`)

// writtenGlobal is the global block as the config sets it, with keys sorted and
// aliases resolved. It is not checked, so the preview also shows a value of the
// right type that the Router refuses, and a ${VAR} reference in a string field.
func writtenGlobal(raw []byte) *yaml.Node {
	// This reads plain values as the Router does: no is false, a date is text.
	values, err := sigsyaml.YAMLToJSON(raw)
	if err != nil {
		return nil
	}
	// YAML text cannot hold every character that JSON text can, such as DEL.
	values = notPlainASCII.ReplaceAllFunc(values, func(char []byte) []byte {
		return fmt.Appendf(nil, `\U%08x`, []rune(string(char))[0])
	})
	document, err := decodeConfigDocument[struct {
		Global map[string]any `yaml:"global"`
	}](values)
	if err != nil || document.Global == nil {
		return nil
	}
	var node yaml.Node
	if node.Encode(document.Global) != nil {
		return nil
	}
	return &node
}
