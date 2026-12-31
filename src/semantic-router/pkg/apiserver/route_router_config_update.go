//go:build !windows

package apiserver

import (
	"bytes"
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"time"

	"gopkg.in/yaml.v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/configsnapshot"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/k8s/configwriter"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

type routerConfigMutationMode string

const (
	routerConfigMutationMerge   routerConfigMutationMode = "merge"
	routerConfigMutationReplace routerConfigMutationMode = "replace"
)

// handleConfigPatch handles PATCH /api/v1/config with merge semantics.
func (s *ClassificationAPIServer) handleConfigPatch(w http.ResponseWriter, r *http.Request) {
	s.handleConfigMutation(w, r, routerConfigMutationMerge)
}

// handleConfigPut handles PUT /api/v1/config with replace semantics.
func (s *ClassificationAPIServer) handleConfigPut(w http.ResponseWriter, r *http.Request) {
	s.handleConfigMutation(w, r, routerConfigMutationReplace)
}

func (s *ClassificationAPIServer) handleConfigMutation(
	w http.ResponseWriter,
	r *http.Request,
	mode routerConfigMutationMode,
) {
	if s.configPath == "" {
		s.writeErrorResponse(w, http.StatusInternalServerError, "NO_CONFIG_PATH", "Router configPath not set")
		return
	}
	guard, ok := s.acquireConfigMutationGuard(w)
	if !ok {
		return
	}
	defer guard.Release()

	patchDoc, ok := s.parseRouterConfigUpdateRequest(w, r)
	if !ok {
		return
	}

	paths := resolveConfigPersistencePaths(s.configPath)
	prepared, ok := s.prepareRouterConfigMutationWhileWanted(r, patchDoc, paths.sourcePath, mode)
	if !ok {
		return
	}
	if !prepared.ok {
		prepared.reply.writeTo(w)
		return
	}
	yamlBytes, existingData := prepared.yamlBytes, prepared.existingData
	if !checkConfigPrecondition(w, r, existingData) {
		return
	}

	s.commitRouterConfigDocument(
		w,
		r,
		paths,
		existingData,
		yamlBytes,
		prepared.parsed,
		http.StatusOK,
		fmt.Sprintf("config.%s", mode),
		routerConfigMutationMessage(mode),
	)
}

// routerConfigMutationValidator validates and encodes a mutated config
// document, parsed as the Router's reload of the file at parsePath parses it,
// and returns that parse; tests replace it.
var routerConfigMutationValidator = validateAndParseRouterConfigDocument

// preparedRouterConfigMutation is a validated mutation, or the reply that
// refuses it.
type preparedRouterConfigMutation struct {
	yamlBytes, existingData []byte
	parsed                  parsedRouterConfig
	ok                      bool
	reply                   *bufferedReply
}

// parsedRouterConfig is the configuration a request parsed from the document it
// writes, as config.ParseFileBytes parses the file at path. A zero value holds
// no parse.
type parsedRouterConfig struct {
	path string
	cfg  *config.RouterConfig
}

// prepareRouterConfigMutationWhileWanted validates a mutation, which changes
// nothing, while its client waits for it. A client that leaves before the
// mutation is validated, such as a process restarted mid-request, gets
// nothing applied, and the config lock is released at once instead of after
// a validation nobody waits for; the validation ends in the background and
// is discarded. It reports false when the client left.
func (s *ClassificationAPIServer) prepareRouterConfigMutationWhileWanted(
	r *http.Request,
	patchDoc map[string]any,
	sourceConfigPath string,
	mode routerConfigMutationMode,
) (preparedRouterConfigMutation, bool) {
	done := make(chan preparedRouterConfigMutation, 1)
	go func() {
		reply := newBufferedReply()
		yamlBytes, existingData, parsed, ok := s.prepareRouterConfigMutationPayload(reply, patchDoc, sourceConfigPath, mode)
		done <- preparedRouterConfigMutation{yamlBytes: yamlBytes, existingData: existingData, parsed: parsed, ok: ok, reply: reply}
	}()
	select {
	case prepared := <-done:
		return prepared, true
	case <-r.Context().Done():
		logging.Warnf("config mutation abandoned before it changed anything: the client left (%v)", r.Context().Err())
		return preparedRouterConfigMutation{}, false
	}
}

// bufferedReply holds a reply written away from the request's goroutine until
// the handler sends it.
type bufferedReply struct {
	header http.Header
	status int
	body   bytes.Buffer
}

func newBufferedReply() *bufferedReply {
	return &bufferedReply{header: http.Header{}}
}

func (b *bufferedReply) Header() http.Header { return b.header }

func (b *bufferedReply) Write(data []byte) (int, error) {
	if b.status == 0 {
		b.status = http.StatusOK
	}
	return b.body.Write(data)
}

func (b *bufferedReply) WriteHeader(status int) {
	if b.status == 0 {
		b.status = status
	}
}

func (b *bufferedReply) writeTo(w http.ResponseWriter) {
	for name, values := range b.header {
		w.Header()[name] = values
	}
	w.WriteHeader(cmp.Or(b.status, http.StatusOK))
	_, _ = w.Write(b.body.Bytes())
}

func routerConfigMutationMessage(mode routerConfigMutationMode) string {
	if mode == routerConfigMutationMerge {
		return "Router config merged successfully."
	}
	return "Router config replaced successfully."
}

func (s *ClassificationAPIServer) parseRouterConfigUpdateRequest(
	w http.ResponseWriter,
	r *http.Request,
) (map[string]any, bool) {
	var req RouterConfigUpdateRequest
	if err := s.parseStrictJSONRequest(r, &req); err != nil {
		s.writeJSONRequestError(w, err)
		return nil, false
	}
	if strings.TrimSpace(req.YAML) == "" {
		s.writeErrorResponse(w, http.StatusBadRequest, "INVALID_INPUT", "YAML content is required")
		return nil, false
	}

	doc, err := decodeYAMLDocument([]byte(req.YAML))
	if err != nil {
		s.writeErrorResponse(w, http.StatusBadRequest, "YAML_PARSE_ERROR", fmt.Sprintf("Invalid YAML syntax: %v", err))
		return nil, false
	}

	return doc, true
}

func (s *ClassificationAPIServer) prepareRouterConfigMutationPayload(
	w http.ResponseWriter,
	patchDoc map[string]any,
	sourceConfigPath string,
	mode routerConfigMutationMode,
) ([]byte, []byte, parsedRouterConfig, bool) {
	existingData, err := readPersistedSourceConfig(sourceConfigPath)
	if err != nil && !os.IsNotExist(err) {
		s.writeErrorResponse(w, http.StatusInternalServerError, "READ_ERROR", fmt.Sprintf("Failed to read existing config: %v", err))
		return nil, nil, parsedRouterConfig{}, false
	}

	// Only a merge reads the persisted document; a replacement also corrects
	// one that does not parse.
	nextDoc := patchDoc
	if mode == routerConfigMutationMerge {
		existingDoc, decodeErr := decodeYAMLDocument(existingData)
		if decodeErr != nil {
			s.writeErrorResponse(w, http.StatusInternalServerError, "READ_ERROR", fmt.Sprintf("Failed to read existing config: %v", decodeErr))
			return nil, nil, parsedRouterConfig{}, false
		}
		nextDoc = mergeConfigDocuments(existingDoc, patchDoc)
	}

	parsePath := reloadParsePath(sourceConfigPath)
	yamlBytes, nextCfg, err := routerConfigMutationValidator(nextDoc, parsePath)
	if err != nil {
		s.writeErrorResponse(w, http.StatusBadRequest, "CONFIG_VALIDATION_ERROR", err.Error())
		return nil, nil, parsedRouterConfig{}, false
	}
	if err := s.validateHotReloadFromServing(existingData, yamlBytes, nextCfg); err != nil {
		s.writeErrorResponse(
			w,
			http.StatusConflict,
			"RESTART_REQUIRED",
			scrubSecretsInErrorMessage(err.Error()),
		)
		return nil, nil, parsedRouterConfig{}, false
	}
	parsed := parsedRouterConfig{path: parsePath, cfg: nextCfg}

	if len(existingData) == 0 {
		logging.Infof("[RouterConfig] No existing config at path=%s, writing %s document", sourceConfigPath, mode)
		return yamlBytes, nil, parsed, true
	}

	logging.Infof(
		"[RouterConfig] Existing config found: path=%s, size=%d bytes; applying %s update",
		sourceConfigPath,
		len(existingData),
		mode,
	)
	return yamlBytes, existingData, parsed, true
}

func validateAndEncodeRouterConfigDocument(doc map[string]any) ([]byte, error) {
	return normalizeRouterConfigDocument(doc)
}

// validateAndParseRouterConfigDocument is validateAndEncodeRouterConfigDocument
// that parses the document as the Router's reload of the file at parsePath
// does, or without a file when parsePath is empty, and returns that parse.
func validateAndParseRouterConfigDocument(doc map[string]any, parsePath string) ([]byte, *config.RouterConfig, error) {
	var parsed *config.RouterConfig
	yamlBytes, err := normalizeRouterConfigDocumentWithParser(doc, func(data []byte) (*config.RouterConfig, error) {
		cfg, err := parseRouterConfigAt(data, parsePath)
		parsed = cfg
		return cfg, err
	})
	if err != nil {
		return nil, nil, err
	}
	return yamlBytes, parsed, nil
}

func parseRouterConfigAt(data []byte, parsePath string) (*config.RouterConfig, error) {
	if parsePath == "" {
		return config.ParseYAMLBytes(data)
	}
	return config.ParseFileBytes(data, parsePath)
}

// reloadParsePath is the path the Router's file watcher parses the config file
// at sourcePath under, with symbolic links resolved, or empty when the file
// does not resolve.
func reloadParsePath(sourcePath string) string {
	if sourcePath == "" {
		return ""
	}
	resolved, err := filepath.EvalSymlinks(sourcePath)
	if err != nil {
		return ""
	}
	return resolved
}

// validateHotReloadFromServing checks that next can replace the serving
// configuration without a restart. nextCfg, when not nil, is next already
// parsed. The persisted document may be a rejected change that never served, so
// it stands in for the serving configuration only in an API without the
// Router's runtime.
func (s *ClassificationAPIServer) validateHotReloadFromServing(persisted []byte, next []byte, nextCfg *config.RouterConfig) error {
	serving := s.servingConfig()
	if serving == nil {
		if len(persisted) == 0 {
			return nil
		}
		return validateHotReloadCompatibilityInMode(s.gatewayMode, persisted, next)
	}
	if nextCfg == nil {
		var err error
		if nextCfg, err = config.ParseYAMLBytes(next); err != nil {
			return fmt.Errorf("failed to parse next config for reload validation: %w", err)
		}
	}
	return validateParsedHotReloadCompatibilityInMode(s.gatewayMode, serving, nextCfg)
}

func validateHotReloadCompatibility(currentYAML []byte, nextYAML []byte) error {
	return validateHotReloadCompatibilityInMode(config.GatewayExtProc, currentYAML, nextYAML)
}

func validateHotReloadCompatibilityInMode(mode config.GatewayMode, currentYAML []byte, nextYAML []byte) error {
	currentCfg, err := config.ParseYAMLBytes(currentYAML)
	if err != nil {
		return fmt.Errorf("failed to parse current config for reload validation: %w", err)
	}
	nextCfg, err := config.ParseYAMLBytes(nextYAML)
	if err != nil {
		return fmt.Errorf("failed to parse next config for reload validation: %w", err)
	}
	return validateParsedHotReloadCompatibilityInMode(mode, currentCfg, nextCfg)
}

func validateParsedHotReloadCompatibility(
	currentCfg *config.RouterConfig,
	nextCfg *config.RouterConfig,
) error {
	return validateParsedHotReloadCompatibilityInMode(config.GatewayExtProc, currentCfg, nextCfg)
}

// validateParsedHotReloadCompatibilityInMode checks a reload in the Router's
// gateway mode. In standalone mode the Router binds only its listeners at
// startup; its upstream layer rebuilds provider backends on every reload.
func validateParsedHotReloadCompatibilityInMode(
	mode config.GatewayMode,
	currentCfg *config.RouterConfig,
	nextCfg *config.RouterConfig,
) error {
	if nextCfg.RoutingEnabled() {
		if err := config.ValidateRoutingPreviewReload(currentCfg, nextCfg); err != nil {
			return err
		}
	}
	if currentCfg != nil && nextCfg != nil &&
		currentCfg.Observability.Tracing != nextCfg.Observability.Tracing {
		return fmt.Errorf(
			"tracing configuration changed; the tracer provider is initialized at startup and cannot be activated by the Router hot-reload API; activate the candidate through the deployment workflow",
		)
	}
	if mode == config.GatewayStandalone {
		if currentCfg == nil || nextCfg == nil {
			return nil
		}
		var changes []string
		for _, restart := range config.ListenerRestarts(currentCfg.Listeners, nextCfg.Listeners) {
			changes = append(changes, restart.Path+": "+restart.Message)
		}
		if len(changes) > 0 {
			return fmt.Errorf(
				"%s; standalone mode binds its listeners at startup, so the Router hot-reload API cannot activate this; restart the Router with this configuration",
				strings.Join(changes, ", "),
			)
		}
		return nil
	}
	if !reflect.DeepEqual(
		envoyDeploymentProjectionFromConfig(currentCfg),
		envoyDeploymentProjectionFromConfig(nextCfg),
	) {
		return fmt.Errorf(
			"listener or provider backend topology changed; these fields are rendered into Envoy and cannot be activated by the Router hot-reload API; activate the candidate through the deployment workflow",
		)
	}
	return nil
}

// envoyDeploymentProjection contains only canonical state rendered into the
// Envoy listener, route, cluster, and backend-pool configuration. Router-owned
// model metadata, evaluation evidence, and routing policy remain hot-reloadable.
type envoyDeploymentProjection struct {
	Listeners   []config.Listener
	Endpoints   []envoyEndpointProjection
	Reliability map[string]config.ProviderReliability
}

type envoyEndpointProjection struct {
	Address      string
	Port         int
	Weight       int
	Model        string
	Protocol     string
	BaseURL      string
	ExtraHeaders map[string]string
	TLS          *config.DeploymentTLS
}

func envoyDeploymentProjectionFromConfig(
	cfg *config.RouterConfig,
) envoyDeploymentProjection {
	projection := envoyDeploymentProjection{}
	if cfg == nil {
		return projection
	}
	projection.Listeners = cfg.Listeners
	if len(cfg.VLLMEndpoints) == 0 {
		return projection
	}
	projection.Endpoints = make([]envoyEndpointProjection, 0, len(cfg.VLLMEndpoints))
	projection.Reliability = make(map[string]config.ProviderReliability)
	for _, endpoint := range cfg.VLLMEndpoints {
		profile := cfg.ProviderProfiles[endpoint.ProviderProfileName]
		var extraHeaders map[string]string
		if len(profile.ExtraHeaders) > 0 {
			extraHeaders = profile.ExtraHeaders
		}
		projection.Endpoints = append(projection.Endpoints, envoyEndpointProjection{
			Address:      endpoint.Address,
			Port:         endpoint.Port,
			Weight:       endpoint.Weight,
			Model:        endpoint.Model,
			Protocol:     endpoint.Protocol,
			BaseURL:      profile.BaseURL,
			ExtraHeaders: extraHeaders,
			TLS:          profile.TLS,
		})
		if endpoint.Model == "" {
			continue
		}
		projection.Reliability[endpoint.Model] = cfg.ModelConfig[endpoint.Model].Reliability
	}
	return projection
}

func normalizeRouterConfigDocument(doc map[string]any) ([]byte, error) {
	return normalizeRouterConfigDocumentWithParser(doc, config.ParseYAMLBytes)
}

// normalizeRouterConfigDocumentWithoutEnv validates doc as the Router loads
// it, with environment references unresolved, and returns its warnings.
func normalizeRouterConfigDocumentWithoutEnv(doc map[string]any) ([]byte, []config.ConfigWarning, error) {
	warnings := []config.ConfigWarning{}
	normalized, err := normalizeRouterConfigDocumentWithParser(doc, func(data []byte) (*config.RouterConfig, error) {
		cfg, err := config.ParseYAMLBytesWithoutEnvExpansion(data)
		if err == nil {
			warnings = append(warnings, config.Warnings(cfg)...)
		}
		return cfg, err
	})
	return normalized, warnings, err
}

func normalizeRouterConfigDocumentWithParser(
	doc map[string]any,
	parse func([]byte) (*config.RouterConfig, error),
) ([]byte, error) {
	rawYAML, err := yaml.Marshal(doc)
	if err != nil {
		return nil, fmt.Errorf("failed to encode router config update: %w", err)
	}

	if _, err := parse(rawYAML); err != nil {
		return nil, fmt.Errorf("config validation failed: %w", err)
	}
	// The submitted document is already canonical v0.5 because ParseYAMLBytes
	// rejects legacy layouts. Persist that document rather than exporting the
	// runtime representation back to YAML: runtime endpoint names and explicit
	// zero values are implementation details and must not rewrite user intent.
	return rawYAML, nil
}

func readConfigDocument(path string) (map[string]any, []byte, error) {
	data, err := readPersistedSourceConfig(path)
	if err != nil {
		if os.IsNotExist(err) {
			return map[string]any{}, nil, err
		}
		return nil, nil, err
	}
	doc, err := decodeYAMLDocument(data)
	if err != nil {
		return nil, nil, err
	}
	return doc, data, nil
}

func unmarshalYAMLPreservingDateScalars(data []byte, out any) error {
	var root yaml.Node
	if err := yaml.Unmarshal(data, &root); err != nil {
		return err
	}
	if root.Kind == 0 {
		return nil
	}
	preserveTimestampScalarsAsStrings(&root)
	return root.Decode(out)
}

func preserveTimestampScalarsAsStrings(node *yaml.Node) {
	if node == nil {
		return
	}
	if node.Kind == yaml.ScalarNode && node.Tag == "!!timestamp" {
		node.Tag = "!!str"
	}
	for _, child := range node.Content {
		preserveTimestampScalarsAsStrings(child)
	}
}

func decodeYAMLDocument(data []byte) (map[string]any, error) {
	var doc map[string]any
	if err := unmarshalYAMLPreservingDateScalars(data, &doc); err != nil {
		return nil, fmt.Errorf("failed to decode YAML document: %w", err)
	}
	if doc == nil {
		return map[string]any{}, nil
	}
	return doc, nil
}

func mergeConfigDocuments(base map[string]any, patch map[string]any) map[string]any {
	merged, ok := mergeYAMLValue(base, patch).(map[string]any)
	if !ok {
		return map[string]any{}
	}
	if recipes, ok := patch["recipes"].([]any); ok {
		merged["recipes"] = mergeRecipes(base["recipes"], recipes)
	}
	return merged
}

// mergeRecipes merges a patch's recipes into the base's by name: a recipe of
// the patch merges into the base recipe of its name, and the base recipes the
// patch does not name stay.
func mergeRecipes(base any, patch []any) []any {
	recipes, _ := cloneYAMLValue(base).([]any)
	index := make(map[string]int, len(recipes))
	for at, recipe := range recipes {
		if name := recipeNameOf(recipe); name != "" {
			index[name] = at
		}
	}
	for _, recipe := range patch {
		if at, ok := index[recipeNameOf(recipe)]; ok {
			recipes[at] = mergeYAMLValue(recipes[at], recipe)
			continue
		}
		recipes = append(recipes, cloneYAMLValue(recipe))
	}
	return recipes
}

func recipeNameOf(recipe any) string {
	mapping, _ := recipe.(map[string]any)
	name, _ := mapping["name"].(string)
	return name
}

func mergeYAMLValue(base any, patch any) any {
	if patch == nil {
		return nil
	}

	patchMap, ok := patch.(map[string]any)
	if !ok {
		return cloneYAMLValue(patch)
	}

	merged := map[string]any{}
	if baseMap, ok := base.(map[string]any); ok {
		for key, value := range baseMap {
			merged[key] = cloneYAMLValue(value)
		}
	}

	for key, value := range patchMap {
		if value == nil {
			delete(merged, key)
			continue
		}
		merged[key] = mergeYAMLValue(merged[key], value)
	}
	return merged
}

func cloneYAMLValue(value any) any {
	switch typed := value.(type) {
	case map[string]any:
		cloned := make(map[string]any, len(typed))
		for key, nested := range typed {
			cloned[key] = cloneYAMLValue(nested)
		}
		return cloned
	case []any:
		cloned := make([]any, len(typed))
		for i, nested := range typed {
			cloned[i] = cloneYAMLValue(nested)
		}
		return cloned
	default:
		return typed
	}
}

func (s *ClassificationAPIServer) recordRouterConfigArtifacts(sourceConfigPath string, existingData []byte) (string, string, error) {
	return s.preserveReplacedDocument(sourceConfigPath, existingData, configVersionSourceAPI)
}

// writeRouterConfigFiles persists yamlBytes and attributes the update the
// Router makes from it to origin. parsed, when it holds a parse of yamlBytes,
// is handed to that update so the Router does not parse the document again.
func (s *ClassificationAPIServer) writeRouterConfigFiles(
	w http.ResponseWriter,
	paths configPersistencePaths,
	previousData []byte,
	yamlBytes []byte,
	parsed parsedRouterConfig,
	origin configsnapshot.Origin,
) (config.KeySave, bool) {
	save, err := s.storeConfigKeys(paths.sourcePath, yamlBytes, true)
	if err != nil {
		s.writeErrorResponse(w, http.StatusInternalServerError, "KEY_STORE_ERROR", "Failed to store the configuration's keys: "+err.Error())
		return config.KeySave{}, false
	}
	yamlBytes = save.Data
	release := s.runtimeRegistry.LockConfigPublication()
	defer release()
	withdrawAttribution, withdrawParsed := func() {}, func() {}
	if !paths.usesRuntimeOverride() {
		withdrawAttribution = s.attributeConfigWrite(configDocumentETagHash(yamlBytes), origin)
		withdrawParsed = s.offerParsedConfig(parsed, yamlBytes)
	}
	if err = writeConfigAtomicallyIfUnchanged(paths.sourcePath, previousData, yamlBytes); err != nil {
		withdrawAttribution()
		withdrawParsed()
		save.Discard()
		if errors.Is(err, configwriter.ErrConfigMapChanged) {
			s.writeErrorResponse(w, http.StatusConflict, "CONFIG_CHANGED", "The ConfigMap changed during this request. Reload the configuration and retry.")
			return config.KeySave{}, false
		}
		s.writeErrorResponse(w, http.StatusInternalServerError, "WRITE_ERROR", fmt.Sprintf("Failed to write source config: %v", err))
		return config.KeySave{}, false
	}

	if !paths.usesRuntimeOverride() {
		return save, true
	}

	if err = syncRuntimeConfigOrRestore(paths, previousData); err != nil {
		save.Discard()
		s.writeErrorResponse(w, http.StatusInternalServerError, "RUNTIME_SYNC_ERROR", err.Error())
		return config.KeySave{}, false
	}
	// The generated runtime document is known only now; the Router may
	// already be loading it, so this attribution is best effort.
	if runtimeHash, hashErr := configFileHash(paths.runtimePath); hashErr == nil {
		s.attributeConfigWrite(runtimeHash, origin)
	}
	return save, true
}

// offerParsedConfig hands the Router's reload of the watched file the parse of
// written, the document about to replace it. A parse of other bytes, such as
// a document whose keys moved to the key store, is not offered; neither is one
// for a Kubernetes target, whose write reaches the file only through a sync.
func (s *ClassificationAPIServer) offerParsedConfig(parsed parsedRouterConfig, written []byte) func() {
	if s.runtimeRegistry == nil || parsed.cfg == nil || parsed.path == "" {
		return func() {}
	}
	if _, kubernetesTarget := configwriter.ConfigMapTargetFromEnv(); kubernetesTarget {
		return func() {}
	}
	digest := configDocumentETagHash(written)
	if parsed.cfg.DocumentHash != digest {
		return func() {}
	}
	return s.runtimeRegistry.OfferParsedConfig(parsed.path, digest, parsed.cfg)
}

func (s *ClassificationAPIServer) commitRouterConfigDocument(
	w http.ResponseWriter,
	r *http.Request,
	paths configPersistencePaths,
	previousData []byte,
	yamlBytes []byte,
	parsed parsedRouterConfig,
	statusCode int,
	action string,
	message string,
) bool {
	version, backupDir, err := s.recordRouterConfigArtifacts(paths.sourcePath, previousData)
	if err != nil {
		s.writeErrorResponse(w, http.StatusInternalServerError, "BACKUP_ERROR", fmt.Sprintf("Failed to back up existing config: %v", err))
		return false
	}
	afterAttempt := s.configActivationAttempt()
	save, ok := s.writeRouterConfigFiles(w, paths, previousData, yamlBytes, parsed, managementOrigin(r, configsnapshot.SourceAPI))
	if !ok {
		return false
	}
	yamlBytes = save.Data

	etag := configDocumentETag(yamlBytes)
	runtimeHash, runtimeStatus := s.waitForRuntimeConfigActivation(paths.runtimePath, yamlBytes, afterAttempt)
	responseStatus := "success"
	responseCode := statusCode
	switch runtimeStatus {
	case "failed":
		responseStatus = "activation_failed"
		responseCode = http.StatusServiceUnavailable
		message += " The config is persisted, but runtime activation failed. Inspect activation and correct or roll back the persisted configuration."
	case "pending":
		responseStatus = "accepted"
		responseCode = http.StatusAccepted
		message += " The config is persisted but runtime activation is still pending; poll /api/v1/config/hash until activation_status is active."
	case "persisted":
		responseStatus = "accepted"
		responseCode = http.StatusAccepted
		message += " The config is durably saved to the Kubernetes ConfigMap; it takes effect on the router's next restart. Live activation without a restart is not yet supported for Kubernetes deployments."
	case "active":
		message += " Runtime activation is complete."
	default:
		message += " Router reload will continue asynchronously."
	}
	w.Header().Set("ETag", etag)
	logging.Infof(
		"Router config mutation committed via API: action=%s, version=%s, size=%d bytes, sourceConfigPath=%s, runtimeConfigPath=%s",
		action,
		version,
		len(yamlBytes),
		paths.sourcePath,
		paths.runtimePath,
	)
	cleanupConfigBackups(backupDir)
	s.writeJSONResponse(w, responseCode, RouterConfigUpdateResponse{
		Status:               responseStatus,
		Version:              version,
		ETag:                 etag,
		ActivationStatus:     runtimeStatus,
		GeneratedRuntimeHash: runtimeHash,
		ConfigVersion:        s.activatedConfigVersion(runtimeStatus, runtimeHash),
		Message:              message,
		Activation:           s.configActivationAfter(runtimeHash, afterAttempt),
		Warnings:             save.Warnings(),
	})
	return true
}

func configFileHash(path string) (string, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	digest := sha256.Sum256(data)
	return hex.EncodeToString(digest[:]), nil
}

func (s *ClassificationAPIServer) activeConfigDocumentHash() string {
	if s.runtimeRegistry != nil {
		if cfg := s.runtimeRegistry.CurrentConfig(); cfg != nil {
			return cfg.DocumentHash
		}
		return ""
	}
	if cfg := s.currentConfig(); cfg != nil {
		return cfg.DocumentHash
	}
	return ""
}

// waitForRuntimeConfigActivation closes the read-after-write gap for the
// shared runtime used by the production Router. The file watcher performs all
// expensive preparation off to the side and publishes the matching document
// hash only after the new router and classification service are atomically
// available. Legacy/test servers without a runtime registry keep their
// asynchronous behavior.
//
// generatedDocument is the document this write just persisted. On a
// Kubernetes ConfigMap subPath mount, runtimePath is a read-only mount that
// this write never touches, so hashing it and comparing against the active
// runtime would find the old, unrelated match and falsely report "active"
// (review on #3814). Report the honest "persisted" status instead, hashing
// the document that was actually written rather than the untouched file.
//
// A live-reload deployment mounts the ConfigMap as a directory the kubelet
// refreshes in place, so a write does reach the running Router, after the
// sync. Watch the written document's hash rather than the mounted file, which
// still holds the previous revision until that sync lands.
func (s *ClassificationAPIServer) waitForRuntimeConfigActivation(runtimePath string, generatedDocument []byte, afterAttempt uint64) (string, string) {
	_, kubernetesTarget := configwriter.ConfigMapTargetFromEnv()
	if kubernetesTarget && !configwriter.ConfigLiveReloadEnabled() {
		return configDocumentETagHash(generatedDocument), "persisted"
	}

	runtimeHash := ""
	if kubernetesTarget {
		runtimeHash = configDocumentETagHash(generatedDocument)
	} else {
		hash, err := configFileHash(runtimePath)
		if err != nil {
			return "", "unknown"
		}
		runtimeHash = hash
	}
	if s.runtimeRegistry == nil {
		return runtimeHash, "unknown"
	}

	const activationTimeout = 20 * time.Second
	deadline := time.Now().Add(activationTimeout)
	for {
		if s.activeConfigDocumentHash() == runtimeHash {
			return runtimeHash, "active"
		}
		if activation := s.configActivationAfter(runtimeHash, afterAttempt); activation != nil && activation.Status == "failed" {
			return runtimeHash, "failed"
		}
		if time.Now().After(deadline) {
			return runtimeHash, "pending"
		}
		time.Sleep(50 * time.Millisecond)
	}
}

// configDocumentETagHash is configDocumentETag without the quoting an ETag
// header needs, for reuse anywhere a plain hex digest is expected instead.
func configDocumentETagHash(data []byte) string {
	digest := sha256.Sum256(data)
	return hex.EncodeToString(digest[:])
}

func syncRuntimeConfigOrRestore(paths configPersistencePaths, previousData []byte) error {
	_, syncErr := runtimeConfigSyncRunner(paths.sourcePath)
	if syncErr == nil {
		return nil
	}
	if restoreErr := restoreSourceConfig(paths.sourcePath, previousData); restoreErr != nil {
		return errors.Join(syncErr, fmt.Errorf("failed to restore source config: %w", restoreErr))
	}
	if len(previousData) == 0 {
		return syncErr
	}
	if _, restoreSyncErr := runtimeConfigSyncRunner(paths.sourcePath); restoreSyncErr != nil {
		return errors.Join(syncErr, fmt.Errorf("source config restored but runtime resync failed: %w", restoreSyncErr))
	}
	return syncErr
}

func restoreSourceConfig(sourcePath string, previousData []byte) error {
	if len(previousData) > 0 {
		return writeConfigAtomically(sourcePath, previousData)
	}
	if err := os.Remove(sourcePath); err != nil && !os.IsNotExist(err) {
		return err
	}
	return nil
}

// atomicRename is os.Rename by default; tests override it to simulate a rename failure.
var atomicRename = os.Rename

const configMapWriteTimeout = 10 * time.Second

var (
	configMapWriterMu       sync.Mutex
	configMapWriterResult   *configwriter.ConfigMapWriter
	configMapWriterErr      error
	configMapWriterResolved bool
	// newInClusterConfigMapWriter is a seam for tests; production always uses
	// configwriter.NewInClusterConfigMapWriter.
	newInClusterConfigMapWriter = configwriter.NewInClusterConfigMapWriter
)

// resolvedConfigMapWriter builds the in-cluster ConfigMap client once and
// reuses it. Every shipped Kubernetes deployment mounts the config file
// read-only (issue #3688); this is that mount's write path.
func resolvedConfigMapWriter() (*configwriter.ConfigMapWriter, error) {
	configMapWriterMu.Lock()
	defer configMapWriterMu.Unlock()
	if !configMapWriterResolved {
		configMapWriterResult, configMapWriterErr = newInClusterConfigMapWriter()
		configMapWriterResolved = true
	}
	return configMapWriterResult, configMapWriterErr
}

// writeConfigAtomically persists a canonical config document. On a
// Kubernetes deployment that has declared a ConfigMap write target (see
// configwriter.ConfigMapTargetFromEnv), it writes there via the Kubernetes API instead
// of the local file, since that file is a read-only ConfigMap mount on every
// shipped manifest. Every other deployment (local CLI, VM, plain Docker)
// keeps writing the local file exactly as before: this only branches when the
// deployment has opted in.
func writeConfigAtomically(configPath string, yamlBytes []byte) error {
	if _, ok := configwriter.ConfigMapTargetFromEnv(); ok {
		// A subPath mount does not advance when the ConfigMap changes. Read the
		// persisted document rather than comparing every subsequent write with
		// the stale mounted revision.
		expected, err := readPersistedSourceConfig(configPath)
		if err != nil {
			return fmt.Errorf("read persisted config before ConfigMap update: %w", err)
		}
		return writeConfigAtomicallyIfUnchanged(configPath, expected, yamlBytes)
	}
	return writeConfigFileAtomically(configPath, yamlBytes)
}

// writeConfigAtomicallyIfUnchanged preserves the document observed by the
// request as its compare-and-swap precondition. A concurrent API or external
// ConfigMap update must not be overwritten by a stale request.
func writeConfigAtomicallyIfUnchanged(configPath string, expected, yamlBytes []byte) error {
	if target, ok := configwriter.ConfigMapTargetFromEnv(); ok {
		writer, err := resolvedConfigMapWriter()
		if err != nil {
			return fmt.Errorf("config write target is declared but no Kubernetes client is available: %w", err)
		}
		ctx, cancel := context.WithTimeout(context.Background(), configMapWriteTimeout)
		defer cancel()
		if writeErr := writer.WriteIfUnchanged(ctx, target, expected, yamlBytes); writeErr != nil {
			return writeErr
		}
		return nil
	}
	return writeConfigFileAtomically(configPath, yamlBytes)
}

// writeConfigFileAtomically writes via a temp file and rename, and fails on a rename error instead of falling back to a non-atomic direct write.
func writeConfigFileAtomically(configPath string, yamlBytes []byte) error {
	return config.WriteFileAtomically(configPath, yamlBytes, atomicRename)
}
