//go:build !windows

package apiserver

import (
	"bytes"
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	fakeclientset "k8s.io/client-go/kubernetes/fake"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/configsnapshot"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/k8s/configwriter"
)

// installConfigMapTarget declares a ConfigMap write target, and the live
// reload value when live is set, for a config mounted at configPath.
func installConfigMapTarget(t *testing.T, configPath string, live bool) (*fakeclientset.Clientset, configwriter.ConfigMapTarget) {
	t.Helper()
	const namespace, name = "router-test", "router-config"
	mounted, err := os.ReadFile(configPath)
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
	client := fakeclientset.NewSimpleClientset(&corev1.ConfigMap{
		ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: namespace},
		Data:       map[string]string{"config.yaml": string(mounted)},
	})
	t.Cleanup(stubInClusterConfigMapWriter(t, configwriter.NewConfigMapWriter(client)))
	return client, configwriter.ConfigMapTarget{Namespace: namespace, Name: name, Key: "config.yaml"}
}

// TestLiveReloadConfigMapWriteActivatesAfterTheSync is the completion signal:
// a ConfigMap-only change is loaded by the running Router without a rollout, a
// second save succeeds after the sync, and the hash reports active.
func TestLiveReloadConfigMapWriteActivatesAfterTheSync(t *testing.T) {
	configPath := writeDeployTestBaseConfig(t)
	original, err := os.ReadFile(configPath)
	if err != nil {
		t.Fatal(err)
	}
	server, manager, _ := newSnapshotAPIServerAt(t, configPath, nil)
	client, target := installConfigMapTarget(t, configPath, true)

	// The kubelet sync: once the ConfigMap holds the saved document, the
	// directory mount serves it and the Router's watcher activates it.
	synced := make(chan struct{})
	go func() {
		defer close(synced)
		deadline := time.Now().Add(10 * time.Second)
		for time.Now().Before(deadline) {
			data, found, readErr := configwriter.NewConfigMapWriter(client).Read(context.Background(), target)
			if readErr != nil || !found {
				continue
			}
			if bytes.Equal(data, original) {
				time.Sleep(time.Millisecond)
				continue
			}
			if writeErr := os.WriteFile(configPath, data, 0o600); writeErr != nil {
				t.Errorf("write synced config: %v", writeErr)
				return
			}
			cfg, parseErr := config.Parse(configPath)
			if parseErr != nil {
				t.Errorf("parse synced config: %v", parseErr)
				return
			}
			_, _ = manager.Apply(context.Background(), configsnapshot.Update{
				Origin: configsnapshot.Origin{Source: configsnapshot.SourceFile}, Config: cfg, Document: data,
			})
			return
		}
		t.Error("the kubelet sync never delivered the saved document")
	}()

	response, result := putConfig(t, server, configPath)
	<-synced
	if response.Code != http.StatusOK {
		t.Fatalf("live-reload write = HTTP %d: %s", response.Code, response.Body.String())
	}
	if result.ActivationStatus != "active" {
		t.Fatalf("activation_status = %q, want active: %s", result.ActivationStatus, response.Body.String())
	}
	hash := readConfigHash(t, server)
	if hash.ActivationStatus != "active" || hash.ActiveRuntimeHash != result.GeneratedRuntimeHash {
		t.Fatalf("config hash = %+v, want active %s", hash, result.GeneratedRuntimeHash)
	}

	// A second save after the sync passes the stale-mount guard and writes.
	response, result = putConfig(t, server, configPath)
	if response.Code != http.StatusOK || result.ActivationStatus != "active" {
		t.Fatalf("second save = HTTP %d status %q: %s", response.Code, result.ActivationStatus, response.Body.String())
	}
}

// TestLiveReloadConfigHashReportsPendingUntilTheSync covers the hash endpoint:
// a ConfigMap write the mount has not seen is pending, not persisted.
func TestLiveReloadConfigHashReportsPendingUntilTheSync(t *testing.T) {
	configPath := writeDeployTestBaseConfig(t)
	server, _, _ := newSnapshotAPIServerAt(t, configPath, nil)
	client, target := installConfigMapTarget(t, configPath, true)

	candidate := mustMarshalCanonicalConfigYAML(t, minimalDeployTestConfig("pending_route"))
	if err := configwriter.NewConfigMapWriter(client).Write(context.Background(), target, candidate); err != nil {
		t.Fatal(err)
	}
	hash := readConfigHash(t, server)
	if hash.ActivationStatus != "pending" {
		t.Fatalf("activation_status = %q, want pending", hash.ActivationStatus)
	}
	if hash.SourceConfigHash != configDocumentETagHash(candidate) {
		t.Fatalf("source hash = %q, want the written document", hash.SourceConfigHash)
	}
}

// TestSubPathConfigMapStillReportsPersisted keeps the default contract.
func TestSubPathConfigMapStillReportsPersisted(t *testing.T) {
	configPath := writeDeployTestBaseConfig(t)
	server, _, _ := newSnapshotAPIServerAt(t, configPath, nil)
	client, target := installConfigMapTarget(t, configPath, false)

	candidate := mustMarshalCanonicalConfigYAML(t, minimalDeployTestConfig("subpath_route"))
	if err := configwriter.NewConfigMapWriter(client).Write(context.Background(), target, candidate); err != nil {
		t.Fatal(err)
	}
	hash := readConfigHash(t, server)
	if hash.ActivationStatus != "persisted" {
		t.Fatalf("activation_status = %q, want persisted on a subPath mount", hash.ActivationStatus)
	}
}

// TestLiveReloadStaleMountGuardAsksForTheSync keeps the save guard: a save
// before the mount catches up is a conflict that names the sync.
func TestLiveReloadStaleMountGuardAsksForTheSync(t *testing.T) {
	t.Setenv(recipeStoreDirEnv, t.TempDir())
	configPath := writeDeployTestBaseConfig(t)
	server, _, _ := newSnapshotAPIServerAt(t, configPath, nil)
	client, target := installConfigMapTarget(t, configPath, true)

	candidate := mustMarshalCanonicalConfigYAML(t, minimalDeployTestConfig("stale_route"))
	if err := configwriter.NewConfigMapWriter(client).Write(context.Background(), target, candidate); err != nil {
		t.Fatal(err)
	}
	response := httptest.NewRecorder()
	server.acquireConfigMutationGuard(response)
	if response.Code != http.StatusConflict || !strings.Contains(response.Body.String(), "kubelet sync") {
		t.Fatalf("stale mount guard = HTTP %d: %s", response.Code, response.Body.String())
	}
	if strings.Contains(response.Body.String(), "Roll out") {
		t.Fatalf("live-reload conflict still asks for a rollout: %s", response.Body.String())
	}
}
