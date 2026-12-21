package handlers

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/vllm-project/semantic-router/dashboard/backend/auth"
	routerconfig "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/k8s/configwriter"
)

const (
	defaultEnvoyConfigPath      = "/etc/envoy/envoy.yaml"
	defaultSplitEnvoyConfigPath = "/app/.vllm-sr/envoy.yaml"
)

type runtimeConfigApplyError struct {
	applyErr   error
	restoreErr error
}

func (e *runtimeConfigApplyError) Error() string {
	if e == nil {
		return ""
	}
	if e.restoreErr != nil {
		return fmt.Sprintf("%v (restore failed: %v)", e.applyErr, e.restoreErr)
	}
	return e.applyErr.Error()
}

func (e *runtimeConfigApplyError) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.applyErr
}

// pendingApply is a saved config the runtime has not applied: restart_required
// waits for `vllm-sr serve`, unconfirmed got no verdict from the Router in
// time, and pending waits for the kubelet to sync a live-reload ConfigMap
// mount. The zero value is an applied config.
type pendingApply struct {
	status  string
	message string
}

// applyWrittenConfig propagates a written config to the runtime. When the
// running containers can't take it, the config stays saved as a pending
// activation and the returned message says how it gets applied.
// propagateConfig is propagateConfigToRuntime by default; tests override it to
// simulate what the running containers answer.
var propagateConfig = propagateConfigToRuntime

func applyWrittenConfig(configPath string, configDir string, previousData []byte, restoreOnFailure bool) (pendingApply, error) {
	err := propagateConfig(configPath, configDir)
	if restart, ok := asRestartNeeded(err); ok {
		message, recordErr := recordRestart(configPath, restart.detail)
		if recordErr != nil {
			return pendingApply{}, recordErr
		}
		return pendingApply{status: "restart_required", message: message}, nil
	}
	if errors.Is(err, errConfigLiveReloadSyncPending) {
		return pendingApply{status: "pending", message: configLiveReloadPendingMessage}, nil
	}
	if errors.Is(err, errRouterVerdictUnconfirmed) {
		// The Router may still take or refuse it, and putting the previous
		// config back now could replace a newer save, so the config stays.
		return pendingApply{status: "unconfirmed", message: fmt.Sprintf(
			"Saved, but the Router did not confirm the configuration within %s. It may still apply or refuse it, so check the Router's logs before you route traffic to the change.",
			routerVerdictTimeout)}, nil
	}
	if err != nil {
		if !restoreOnFailure || len(previousData) == 0 {
			return pendingApply{}, err
		}
		if restoreErr := restorePreviousRuntimeConfig(configPath, configDir, previousData); restoreErr != nil {
			return pendingApply{}, &runtimeConfigApplyError{applyErr: err, restoreErr: restoreErr}
		}
		return pendingApply{}, &runtimeConfigApplyError{applyErr: err}
	}

	return pendingApply{}, nil
}

// savedConfigWarnings are the Router's warnings about a configuration its
// validator accepted, and what saving it over previous loses. A save response
// lists them only when there are any, so a clean save answers as it always
// did.
func savedConfigWarnings(previous []byte, cfg *routerconfig.RouterConfig) []routerconfig.ConfigWarning {
	return append(routerconfig.Warnings(cfg), replayStoreResetWarnings(previous, cfg)...)
}

// writeConfigSavedResponse answers a saved change the runtime applied.
func writeConfigSavedResponse(w http.ResponseWriter, warnings []routerconfig.ConfigWarning) {
	response := map[string]any{"status": "success"}
	if len(warnings) > 0 {
		response["warnings"] = warnings
	}
	w.Header().Set("Content-Type", "application/json")
	if err := json.NewEncoder(w).Encode(response); err != nil {
		log.Printf("Error encoding response: %v", err)
	}
}

// writePendingResponse answers a saved change the runtime has not applied,
// with the Router's warnings about it.
func writePendingResponse(w http.ResponseWriter, version string, pending pendingApply, warnings []routerconfig.ConfigWarning) {
	response := map[string]any{"status": pending.status, "message": pending.message}
	if version != "" {
		response["version"] = version
	}
	if len(warnings) > 0 {
		response["warnings"] = warnings
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusAccepted)
	_ = json.NewEncoder(w).Encode(response)
}

// The config write and runtime propagation are separate operations. A session
// may be revoked while the write or apply is in progress, so restore the
// previous config before reporting the denied mutation.
func rejectRevokedConfigAndRestore(w http.ResponseWriter, r *http.Request, configPath, configDir string, previousData []byte) bool {
	if auth.RevalidateContextIfPresent(r.Context()) == nil {
		return false
	}
	if err := restorePreviousRuntimeConfig(configPath, configDir, previousData); err != nil {
		log.Printf("failed to restore runtime config after authorization changed: %v", err)
		http.Error(w, "Failed to restore previous runtime config after authorization changed", http.StatusInternalServerError)
		return true
	}
	http.Error(w, "Forbidden", http.StatusForbidden)
	return true
}

func formatRuntimeApplyError(prefix string, err error) string {
	var applyErr *runtimeConfigApplyError
	if errors.As(err, &applyErr) {
		if applyErr.restoreErr != nil {
			return fmt.Sprintf("%s: %v. Failed to restore previous config: %v", prefix, applyErr.applyErr, applyErr.restoreErr)
		}
		return fmt.Sprintf("%s: %v. Previous config restored.", prefix, applyErr.applyErr)
	}

	return fmt.Sprintf("%s: %v", prefix, err)
}

// atomicRename is os.Rename by default; tests override it to simulate a rename failure.
var atomicRename = os.Rename

const configMapWriteTimeout = 10 * time.Second

var (
	errConfigRolloutRequired       = errors.New("the saved ConfigMap differs from this pod's mounted config; roll out the deployment before another mutation")
	errConfigSyncPending           = errors.New("the saved ConfigMap differs from this pod's mounted config; wait for the kubelet sync to deliver it before another mutation")
	errConfigLiveReloadSyncPending = errors.New("the saved ConfigMap reaches the running Router after the kubelet sync")
)

const configLiveReloadPendingMessage = "Configuration saved to the Kubernetes ConfigMap. The running Router picks it up after the kubelet sync, which usually takes about a minute; poll /api/v1/config/hash until activation_status is active before saving again."

// configLiveReload reports whether the chart mounts the ConfigMap as a
// directory the kubelet refreshes in place, so a save activates without a
// rollout.
func configLiveReload() bool {
	return configwriter.ConfigLiveReloadEnabled()
}

// configActivationDeferred reports a save that only a rollout activates: the
// ConfigMap subPath mount a running pod never refreshes. A live-reload
// directory mount refreshes, so its saves report pending instead.
func configActivationDeferred() bool {
	if _, ok := configwriter.ConfigMapTargetFromEnv(); !ok {
		return false
	}
	return !configLiveReload()
}

func writeDeferredConfigResponse(w http.ResponseWriter, warnings []routerconfig.ConfigWarning) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusAccepted)
	response := map[string]any{
		"status":  "persisted",
		"message": "Configuration saved to the Kubernetes ConfigMap. " + rolloutInstruction(),
	}
	if len(warnings) > 0 {
		response["warnings"] = warnings
	}
	_ = json.NewEncoder(w).Encode(response)
}

func writeConfigPersistenceError(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, errConfigRolloutRequired) || errors.Is(err, errConfigSyncPending):
		http.Error(w, err.Error(), http.StatusConflict)
	case errors.Is(err, configwriter.ErrConfigMapChanged):
		http.Error(w, "the ConfigMap changed during this request; reload the configuration and retry", http.StatusConflict)
	case errors.Is(err, configwriter.ErrConfigMapControllerOwned):
		http.Error(w, "this ConfigMap is controller-owned; edit its owning resource", http.StatusForbidden)
	default:
		http.Error(w, "failed to persist configuration", http.StatusInternalServerError)
		log.Printf("Configuration persistence failed: %v", err)
	}
}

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

// readPersistedDashboardConfig reads the saved document, which may be newer
// than the ConfigMap subPath mount used by the still-running Router.
func readPersistedDashboardConfig(configPath string) ([]byte, error) {
	target, ok := configwriter.ConfigMapTargetFromEnv()
	if !ok {
		return os.ReadFile(configPath)
	}
	writer, err := resolvedConfigMapWriter()
	if err != nil {
		return nil, fmt.Errorf("resolve config ConfigMap client: %w", err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), configMapWriteTimeout)
	defer cancel()
	data, found, err := writer.Read(ctx, target)
	if err != nil {
		return nil, err
	}
	if !found {
		return nil, os.ErrNotExist
	}
	return data, nil
}

// writeConfigAtomically persists a canonical config document. On a
// Kubernetes deployment that has declared a ConfigMap write target (see
// configwriter.ConfigMapTargetFromEnv), it writes there via the Kubernetes API instead
// of the local file, since that file is a read-only ConfigMap mount on every
// shipped manifest (issue #3688). Every other deployment (local CLI, VM,
// plain Docker) keeps writing the local file exactly as before.
func writeConfigAtomically(configPath string, yamlData []byte) error {
	if target, ok := configwriter.ConfigMapTargetFromEnv(); ok {
		mounted, err := checkConfigMapMutationFresh(configPath)
		if err != nil {
			return err
		}
		writer, err := resolvedConfigMapWriter()
		if err != nil {
			return fmt.Errorf("config write target is declared but no Kubernetes client is available: %w", err)
		}
		ctx, cancel := context.WithTimeout(context.Background(), configMapWriteTimeout)
		defer cancel()
		// A write that times out or meets a changed ConfigMap may still have
		// landed: the next read asks again instead of answering from before it.
		defer resetPersistedRouterConfigCache()
		return writer.WriteIfUnchanged(ctx, target, mounted, yamlData)
	}

	return routerconfig.WriteFileAtomically(configPath, yamlData, atomicRename)
}

// checkConfigMapMutationFresh must run before creating a backup or DSL archive
// as well as at the final write. A stale subPath mount otherwise lets a
// rejected second request replace a valid backup with newer ConfigMap bytes.
// The final WriteIfUnchanged still protects the gap after this read.
func checkConfigMapMutationFresh(configPath string) ([]byte, error) {
	target, ok := configwriter.ConfigMapTargetFromEnv()
	if !ok {
		return nil, nil
	}
	writer, err := resolvedConfigMapWriter()
	if err != nil {
		return nil, fmt.Errorf("resolve config ConfigMap client: %w", err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), configMapWriteTimeout)
	defer cancel()
	mounted, err := os.ReadFile(configPath)
	if err != nil {
		return nil, fmt.Errorf("read mounted config before ConfigMap update: %w", err)
	}
	persisted, found, err := writer.Read(ctx, target)
	if err != nil {
		return nil, fmt.Errorf("read config ConfigMap before update: %w", err)
	}
	if !found {
		return nil, os.ErrNotExist
	}
	if !bytes.Equal(mounted, persisted) {
		if configLiveReload() {
			return nil, errConfigSyncPending
		}
		return nil, errConfigRolloutRequired
	}
	return mounted, nil
}

func restorePreviousRuntimeConfig(configPath string, configDir string, previousData []byte) error {
	if len(previousData) == 0 {
		return nil
	}
	if err := writeConfigAtomically(configPath, previousData); err != nil {
		return err
	}
	err := propagateConfig(configPath, configDir)
	if _, restart := asRestartNeeded(err); restart ||
		errors.Is(err, errRouterVerdictUnconfirmed) ||
		errors.Is(err, errConfigLiveReloadSyncPending) {
		// The previous config is back on disk for the running containers.
		return nil
	}
	return err
}

func propagateConfigToRuntime(configPath string, configDir string) error {
	if _, ok := configwriter.ConfigMapTargetFromEnv(); ok {
		if configLiveReload() {
			// The directory mount refreshes in place, but only after the
			// kubelet sync, which is longer than this request. The save
			// reports pending; the client polls the Router's config hash.
			return errConfigLiveReloadSyncPending
		}
		// The ConfigMap subPath mount cannot update this process. The Router and
		// Envoy pick up the saved config only after a deployment rollout.
		return nil
	}
	effectiveConfigPath, err := syncRuntimeConfigForCurrentRuntime(configPath)
	if err != nil {
		return fmt.Errorf("failed to sync runtime config: %w", err)
	}

	if isRunningInContainer() && isManagedContainerConfigPath(configPath) {
		return awaitManagedRuntime(effectiveConfigPath)
	}
	// Elsewhere the Router reads the saved file itself, and its verdict is
	// what the save reports.
	return awaitRouterVerdictOn(effectiveConfigPath)
}

func isManagedContainerConfigPath(configPath string) bool {
	cleaned := filepath.Clean(configPath)
	configured := configuredRuntimeConfigPath(legacyManagedContainerConfigPath)
	return cleaned == configured || cleaned == legacyManagedContainerConfigPath
}

// awaitManagedRuntime checks the running containers' verdict on the synced config.
func awaitManagedRuntime(effectiveConfigPath string) error {
	envoyChanged, err := refreshManagedSplitEnvoyConfig(effectiveConfigPath)
	if err != nil {
		return err
	}
	if envoyChanged {
		return &restartNeededError{detail: envoyRestartDetail}
	}
	return awaitRouterVerdictOn(effectiveConfigPath)
}

// awaitRouterVerdictOn waits for the Router's verdict on the runtime config
// at path, written at its modification time.
func awaitRouterVerdictOn(path string) error {
	file, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("open the synced runtime config: %w", err)
	}
	defer file.Close()
	runtimeConfig, err := io.ReadAll(file)
	if err != nil {
		return fmt.Errorf("read the synced runtime config: %w", err)
	}
	info, err := file.Stat()
	if err != nil {
		return fmt.Errorf("stat the synced runtime config: %w", err)
	}
	return waitForRouterVerdict(context.Background(), activationDigest(runtimeConfig), info.ModTime())
}

// refreshManagedSplitEnvoyConfig regenerates the Envoy config a split stack
// mounts and reports whether it changed. Envoy reads it when it starts, so a
// change waits for `vllm-sr serve` to recreate Envoy.
func refreshManagedSplitEnvoyConfig(configPath string) (bool, error) {
	if !managedRuntimeUsesSplitContainers() || !managedStackRunsEnvoy() {
		return false, nil
	}

	envoyConfigPath := splitEnvoyConfigPathForRuntimeConfig(configPath)
	if envoyConfigPath == "" {
		log.Printf("Config propagation: split Envoy config path not found, skipping the Envoy refresh")
		return false, nil
	}
	previous, previousErr := os.ReadFile(envoyConfigPath)

	output, err := generateEnvoyConfigWithPython(configPath, envoyConfigPath)
	if err != nil {
		return false, fmt.Errorf(
			"failed to regenerate split Envoy config: %w (output: %s)",
			err,
			strings.TrimSpace(output),
		)
	}

	if trimmed := strings.TrimSpace(output); trimmed != "" {
		log.Printf("Config propagation: %s", trimmed)
	}

	current, err := os.ReadFile(envoyConfigPath)
	if err != nil {
		return false, nil
	}
	return previousErr != nil || !bytes.Equal(previous, current), nil
}

func generateEnvoyConfigWithPython(configPath string, outputPath string) (string, error) {
	cliRoot := detectPythonCLIRoot()
	if cliRoot == "" {
		return "SKIP: Python CLI not available, skipping Envoy config regeneration", nil
	}

	pythonBinary, err := runtimeSyncPythonBinary()
	if err != nil {
		return "", fmt.Errorf("python interpreter not found for Envoy config regeneration: %w", err)
	}

	pythonScript := fmt.Sprintf(`
import sys
sys.path.insert(0, %q)

from cli.config_generator import generate_envoy_config_from_user_config
from cli.parser import parse_user_config

user_config = parse_user_config(%q)
generate_envoy_config_from_user_config(user_config, %q)
print("Regenerated Envoy config: %s")
`, cliRoot, configPath, outputPath, outputPath)

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	cmd := exec.CommandContext(ctx, pythonBinary, "-c", pythonScript)
	cmd.Dir = filepath.Dir(configPath)
	output, err := cmd.CombinedOutput()
	return string(output), err
}

func detectEnvoyConfigPath() string {
	candidates := []string{}
	if envPath := strings.TrimSpace(os.Getenv("VLLM_SR_ENVOY_CONFIG_PATH")); envPath != "" {
		candidates = append(candidates, envPath)
	}
	if isRunningInContainer() && managedRuntimeUsesSplitContainers() {
		candidates = append(candidates, defaultSplitEnvoyConfigPath)
	}
	candidates = append(candidates, defaultEnvoyConfigPath)

	for _, candidate := range candidates {
		if candidate == "" {
			continue
		}
		if info, err := os.Stat(filepath.Dir(candidate)); err == nil && info.IsDir() {
			return candidate
		}
	}

	return ""
}

func splitEnvoyConfigPathForRuntimeConfig(configPath string) string {
	configDir := filepath.Dir(filepath.Clean(configPath))
	if filepath.Base(configDir) == ".vllm-sr" {
		return filepath.Join(configDir, "envoy.yaml")
	}
	return detectEnvoyConfigPath()
}

func detectPythonCLIRoot() string {
	candidates := []string{}
	if envPath := strings.TrimSpace(os.Getenv("VLLM_SR_CLI_PATH")); envPath != "" {
		candidates = append(candidates, envPath)
	}
	candidates = append(candidates, "/app")

	if wd, err := os.Getwd(); err == nil {
		candidates = append(
			candidates,
			filepath.Clean(filepath.Join(wd, "..", "..", "..", "src", "vllm-sr")),
			filepath.Clean(filepath.Join(wd, "..", "..", "src", "vllm-sr")),
			filepath.Clean(filepath.Join(wd, "src", "vllm-sr")),
		)
	}
	if _, thisFile, _, ok := runtime.Caller(0); ok {
		candidates = append(
			candidates,
			filepath.Clean(filepath.Join(filepath.Dir(thisFile), "..", "..", "..", "src", "vllm-sr")),
		)
	}

	seen := map[string]bool{}
	for _, candidate := range candidates {
		if candidate == "" || seen[candidate] {
			continue
		}
		seen[candidate] = true
		if info, err := os.Stat(candidate); err == nil && info.IsDir() {
			return candidate
		}
	}

	return ""
}
