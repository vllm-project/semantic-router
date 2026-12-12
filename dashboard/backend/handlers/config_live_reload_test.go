package handlers

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	fakeclientset "k8s.io/client-go/kubernetes/fake"

	"github.com/vllm-project/semantic-router/dashboard/backend/setupmode"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/k8s/configwriter"
)

func installLiveReloadTarget(t *testing.T, configPath string, live bool) *fakeclientset.Clientset {
	t.Helper()
	const namespace, name = "router-test", "router-config"
	data, err := os.ReadFile(configPath)
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv(configwriter.ConfigMapNameEnv, name)
	t.Setenv(configwriter.ConfigMapNamespaceEnv, namespace)
	liveValue := ""
	if live {
		liveValue = "true"
	}
	t.Setenv(configwriter.ConfigLiveReloadEnv, liveValue)
	client := newFakeConfigMapClient(t, name, namespace, string(data))
	t.Cleanup(stubInClusterConfigMapWriter(t, configwriter.NewConfigMapWriter(client)))
	return client
}

func TestConfigActivationIsDeferredOnlyOnASubPathMount(t *testing.T) {
	t.Setenv(configwriter.ConfigMapNameEnv, "router-config")
	t.Setenv(configwriter.ConfigMapNamespaceEnv, "router-test")
	t.Setenv(configwriter.ConfigLiveReloadEnv, "")
	if !configActivationDeferred() {
		t.Fatal("a subPath ConfigMap mount must defer activation to a rollout")
	}
	t.Setenv(configwriter.ConfigLiveReloadEnv, "true")
	if configActivationDeferred() {
		t.Fatal("a live-reload directory mount must not defer activation to a rollout")
	}
	if !configLiveReload() {
		t.Fatal("configLiveReload() = false with the opt-in value set")
	}
}

func TestALiveReloadSaveReportsPendingUntilTheSync(t *testing.T) {
	configPath := createValidTestConfig(t, t.TempDir())
	installLiveReloadTarget(t, configPath, true)
	pending, err := applyWrittenConfig(configPath, filepath.Dir(configPath), nil, false)
	if err != nil {
		t.Fatal(err)
	}
	if pending.status != "pending" || !strings.Contains(pending.message, "kubelet sync") {
		t.Fatalf("live-reload save = %+v, want pending and the sync message", pending)
	}

	response := httptest.NewRecorder()
	writePendingResponse(response, "v1", pending, nil)
	if response.Code != http.StatusAccepted || !strings.Contains(response.Body.String(), `"status":"pending"`) {
		t.Fatalf("pending save = HTTP %d: %s", response.Code, response.Body.String())
	}
}

func TestASaveBeforeTheLiveReloadSyncIsAConflictThatNamesTheSync(t *testing.T) {
	configPath := createValidTestConfig(t, t.TempDir())
	installLiveReloadTarget(t, configPath, true)
	// The ConfigMap holds a newer document than the mounted file.
	if err := os.WriteFile(configPath, []byte("version: v0.5\nlisteners: []\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := checkConfigMapMutationFresh(configPath); err == nil || !strings.Contains(err.Error(), "kubelet sync") {
		t.Fatalf("stale mount error = %v, want the sync message", err)
	}
	response := httptest.NewRecorder()
	writeConfigPersistenceError(response, errConfigSyncPending)
	if response.Code != http.StatusConflict || !strings.Contains(response.Body.String(), "kubelet sync") {
		t.Fatalf("stale mount conflict = HTTP %d: %s", response.Code, response.Body.String())
	}
	if strings.Contains(response.Body.String(), "Roll out") {
		t.Fatalf("live-reload conflict still asks for a rollout: %s", response.Body.String())
	}
}

func TestASubPathSaveBeforeTheRolloutStillAsksForOne(t *testing.T) {
	configPath := createValidTestConfig(t, t.TempDir())
	installLiveReloadTarget(t, configPath, false)
	if err := os.WriteFile(configPath, []byte("version: v0.5\nlisteners: []\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := checkConfigMapMutationFresh(configPath); err == nil || !errors.Is(err, errConfigRolloutRequired) {
		t.Fatalf("subPath stale mount error = %v, want errConfigRolloutRequired", err)
	}
}

// TestSetupActivationReportsTheSavedHashAndKeyWarnings keeps the setup 202
// honest: it carries the document hash the client must see active, and the
// warning for a key it moved into the key Secret.
func TestSetupActivationReportsTheSavedHashAndKeyWarnings(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("setup activation fsyncs its backup directory, which Windows does not support")
	}
	dir := t.TempDir()
	configPath := createBootstrapSetupConfig(t, dir)
	client := installLiveReloadTarget(t, configPath, true)
	const secretName = "router-keys"
	if _, err := client.CoreV1().Secrets("router-test").Create(context.Background(), &corev1.Secret{
		ObjectMeta: metav1.ObjectMeta{Name: secretName, Namespace: "router-test"},
	}, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	t.Setenv(configwriter.KeySecretNameEnv, secretName)

	patch := createValidSetupPatch()
	models := patch["providers"].(map[string]interface{})["models"].([]map[string]interface{})
	backendRefs := models[0]["backend_refs"].([]map[string]interface{})
	backendRefs[0]["api_key"] = "sk-test-secret"
	body, err := json.Marshal(SetupConfigRequest{Config: mustJSONRaw(t, patch)})
	if err != nil {
		t.Fatal(err)
	}

	response := httptest.NewRecorder()
	asSecretReader(SetupActivateHandler(configPath, false, dir, setupmode.New(configPath, false)))(
		response, httptest.NewRequest(http.MethodPost, "/api/setup/activate", bytes.NewReader(body)))
	if response.Code != http.StatusAccepted {
		t.Fatalf("live-reload setup = HTTP %d: %s", response.Code, response.Body.String())
	}
	var activation SetupActivateResponse
	if unmarshalErr := json.Unmarshal(response.Body.Bytes(), &activation); unmarshalErr != nil {
		t.Fatal(unmarshalErr)
	}
	if activation.Status != "pending" || activation.GeneratedRuntimeHash == "" {
		t.Fatalf("setup activation = %+v, want pending with the saved document hash", activation)
	}
	persisted, err := client.CoreV1().ConfigMaps("router-test").Get(context.Background(), "router-config", metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if want := fmt.Sprintf("%x", sha256.Sum256([]byte(persisted.Data["config.yaml"]))); activation.GeneratedRuntimeHash != want {
		t.Fatalf("generated hash = %q, want the ConfigMap document %q", activation.GeneratedRuntimeHash, want)
	}
	warned := false
	for _, warning := range activation.Warnings {
		if warning.Code == "key_environment_restart_required" {
			warned = true
		}
	}
	if !warned {
		t.Fatalf("setup warnings = %+v, want the moved key to warn about its environment entry", activation.Warnings)
	}
}

func newFakeConfigMapClient(t *testing.T, name, namespace, document string) *fakeclientset.Clientset {
	t.Helper()
	return fakeclientset.NewSimpleClientset(&corev1.ConfigMap{
		ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: namespace},
		Data:       map[string]string{"config.yaml": document},
	})
}
