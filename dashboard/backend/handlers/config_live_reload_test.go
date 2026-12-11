package handlers

import (
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	fakeclientset "k8s.io/client-go/kubernetes/fake"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/k8s/configwriter"
)

func installLiveReloadTarget(t *testing.T, configPath string, live bool) {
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

func newFakeConfigMapClient(t *testing.T, name, namespace, document string) *fakeclientset.Clientset {
	t.Helper()
	return fakeclientset.NewSimpleClientset(&corev1.ConfigMap{
		ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: namespace},
		Data:       map[string]string{"config.yaml": document},
	})
}
