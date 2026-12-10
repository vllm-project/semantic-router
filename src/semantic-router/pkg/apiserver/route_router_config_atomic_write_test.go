//go:build !windows

package apiserver

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	fakeclientset "k8s.io/client-go/kubernetes/fake"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/k8s/configwriter"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerruntime"
)

// stubInClusterConfigMapWriter forces resolvedConfigMapWriter's lazy init to
// return writer on its next call and restores the package's real singleton
// state afterward. Needed because that init caches its result process-wide:
// without a reset here, whichever test exercises the Kubernetes path first
// would permanently pin every later test in this package to its writer.
func stubInClusterConfigMapWriter(t *testing.T, writer *configwriter.ConfigMapWriter) func() {
	t.Helper()
	configMapWriterMu.Lock()
	origFactory := newInClusterConfigMapWriter
	origResult := configMapWriterResult
	origErr := configMapWriterErr
	origResolved := configMapWriterResolved

	newInClusterConfigMapWriter = func() (*configwriter.ConfigMapWriter, error) { return writer, nil }
	configMapWriterResult = nil
	configMapWriterErr = nil
	configMapWriterResolved = false
	configMapWriterMu.Unlock()

	return func() {
		configMapWriterMu.Lock()
		newInClusterConfigMapWriter = origFactory
		configMapWriterResult = origResult
		configMapWriterErr = origErr
		configMapWriterResolved = origResolved
		configMapWriterMu.Unlock()
	}
}

func TestWriteConfigAtomicallySucceeds(t *testing.T) {
	dir := t.TempDir()
	configPath := filepath.Join(dir, "config.yaml")

	if err := writeConfigAtomically(configPath, []byte("routing: {}\n")); err != nil {
		t.Fatalf("writeConfigAtomically: %v", err)
	}

	got, err := os.ReadFile(configPath)
	if err != nil {
		t.Fatalf("read configPath: %v", err)
	}
	if string(got) != "routing: {}\n" {
		t.Fatalf("configPath content = %q, want %q", got, "routing: {}\n")
	}
	if _, err := os.Stat(configPath + ".tmp"); !os.IsNotExist(err) {
		t.Fatalf("expected .tmp file to be removed after a successful write, stat err = %v", err)
	}
}

// A save keeps a private config private: the file written in place of the
// config takes the config's mode, where it used to be 644 whatever the
// config's mode was.
func TestWriteConfigAtomicallyKeepsTheConfigMode(t *testing.T) {
	configPath := filepath.Join(t.TempDir(), "config.yaml")
	for _, mode := range []os.FileMode{0o600, 0o640, 0o644} {
		if err := os.WriteFile(configPath, []byte("routing: {}\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.Chmod(configPath, mode); err != nil {
			t.Fatal(err)
		}
		if err := writeConfigAtomically(configPath, []byte("routing: {new: true}\n")); err != nil {
			t.Fatalf("writeConfigAtomically: %v", err)
		}
		info, err := os.Stat(configPath)
		if err != nil {
			t.Fatal(err)
		}
		if info.Mode().Perm() != mode {
			t.Fatalf("config mode = %o after a save, want %o", info.Mode().Perm(), mode)
		}
	}
}

// TestWriteConfigAtomicallyRenameFailureLeavesExistingConfigUntouched pins the
// invariant a failed rename must never fall back to a non-atomic direct
// write: it forces the rename step to fail (standing in for the EBUSY/EROFS
// a K8s ConfigMap subPath mount returns) and asserts configPath keeps its
// original content rather than being overwritten by a partial or full
// direct write.
func TestWriteConfigAtomicallyRenameFailureLeavesExistingConfigUntouched(t *testing.T) {
	dir := t.TempDir()
	configPath := filepath.Join(dir, "config.yaml")
	original := []byte("routing: {original: true}\n")
	if err := os.WriteFile(configPath, original, 0o644); err != nil {
		t.Fatalf("seed configPath: %v", err)
	}

	renameErr := errors.New("simulated rename failure: device or resource busy")
	old := atomicRename
	atomicRename = func(string, string) error { return renameErr }
	t.Cleanup(func() { atomicRename = old })

	err := writeConfigAtomically(configPath, []byte("routing: {new: true}\n"))
	if !errors.Is(err, renameErr) {
		t.Fatalf("writeConfigAtomically error = %v, want %v", err, renameErr)
	}

	got, readErr := os.ReadFile(configPath)
	if readErr != nil {
		t.Fatalf("read configPath after failed write: %v", readErr)
	}
	if string(got) != string(original) {
		t.Fatalf("configPath was modified by a failed atomic write: got %q, want unchanged %q", got, original)
	}
	if _, statErr := os.Stat(configPath + ".tmp"); !os.IsNotExist(statErr) {
		t.Fatalf("expected .tmp file to be cleaned up after a failed rename, stat err = %v", statErr)
	}
}

func TestWriteConfigAtomicallyTempWriteFailureCleansUp(t *testing.T) {
	dir := t.TempDir()
	// A directory in place of configPath's parent forces the initial
	// temp-file open to fail (ENOTDIR/EISDIR on the ".tmp" path).
	badParent := filepath.Join(dir, "not-a-dir")
	if err := os.WriteFile(badParent, []byte("x"), 0o644); err != nil {
		t.Fatalf("seed badParent: %v", err)
	}
	configPath := filepath.Join(badParent, "config.yaml")

	if err := writeConfigAtomically(configPath, []byte("routing: {}\n")); err == nil {
		t.Fatal("expected writeConfigAtomically to fail when the temp file cannot be created")
	}
}

// TestWriteConfigAtomicallyRoutesThroughConfigMapWhenDeclared covers issue
// #3688: on a Kubernetes deployment that has declared a ConfigMap write
// target, writeConfigAtomically must write there via the Kubernetes API
// instead of attempting the local file, which is a read-only ConfigMap mount
// on every shipped manifest.
func TestWriteConfigAtomicallyRoutesThroughConfigMapWhenDeclared(t *testing.T) {
	dir := t.TempDir()
	configPath := filepath.Join(dir, "config.yaml")
	original := []byte("routing: {original: true}\n")
	if err := os.WriteFile(configPath, original, 0o400); err != nil {
		t.Fatalf("seed read-only mounted config: %v", err)
	}

	t.Setenv(configwriter.ConfigMapNameEnv, "semantic-router-config")
	t.Setenv(configwriter.ConfigMapNamespaceEnv, "vllm-semantic-router-system")

	fakeCM := &fakeConfigMap{
		Namespace: "vllm-semantic-router-system",
		Name:      "semantic-router-config",
		Data:      map[string]string{"config.yaml": string(original)},
	}
	clientset := fakeclientset.NewSimpleClientset(fakeCM.toObject())
	restoreWriter := stubInClusterConfigMapWriter(t, configwriter.NewConfigMapWriter(clientset))
	defer restoreWriter()

	if err := writeConfigAtomically(configPath, []byte("routing: {new: true}\n")); err != nil {
		t.Fatalf("writeConfigAtomically: %v", err)
	}

	// The mounted file remains on the old revision until the Pod is restarted.
	if mounted, err := os.ReadFile(configPath); err != nil || string(mounted) != string(original) {
		t.Fatalf("mounted config changed despite a declared ConfigMap target: %q, err=%v", mounted, err)
	}

	updated, err := clientset.CoreV1().ConfigMaps(fakeCM.Namespace).Get(t.Context(), fakeCM.Name, metav1.GetOptions{})
	if err != nil {
		t.Fatalf("get ConfigMap: %v", err)
	}
	if updated.Data["config.yaml"] != "routing: {new: true}\n" {
		t.Fatalf("ConfigMap config.yaml = %q, want the new document", updated.Data["config.yaml"])
	}

	// A subPath mount remains on its original revision after the first write.
	// The low-level writer must compare the live revision, while an API
	// mutation still requires a rollout before accepting another request.
	second := []byte("routing: {second: true}\n")
	if writeErr := writeConfigAtomically(configPath, second); writeErr != nil {
		t.Fatalf("second ConfigMap write with stale mount: %v", writeErr)
	}
	if staleErr := writeConfigAtomicallyIfUnchanged(configPath, original, []byte("routing: {stale: true}\n")); !errors.Is(staleErr, configwriter.ErrConfigMapChanged) {
		t.Fatalf("stale ConfigMap write error = %v, want ErrConfigMapChanged", staleErr)
	}
	updated, err = clientset.CoreV1().ConfigMaps(fakeCM.Namespace).Get(t.Context(), fakeCM.Name, metav1.GetOptions{})
	if err != nil {
		t.Fatalf("get ConfigMap after second write: %v", err)
	}
	if updated.Data["config.yaml"] != string(second) {
		t.Fatalf("ConfigMap changed after rejected stale write: got %q, want %q", updated.Data["config.yaml"], second)
	}
}

// TestWriteConfigAtomicallyKeepsLocalFileWithoutADeclaredTarget pins the
// default: a deployment that has not set the ConfigMap env vars (every local
// CLI, VM, and plain Docker deployment today) keeps writing the local file
// exactly as before, with no Kubernetes client involved at all.
func TestWriteConfigAtomicallyKeepsLocalFileWithoutADeclaredTarget(t *testing.T) {
	dir := t.TempDir()
	configPath := filepath.Join(dir, "config.yaml")

	if err := writeConfigAtomically(configPath, []byte("routing: {}\n")); err != nil {
		t.Fatalf("writeConfigAtomically: %v", err)
	}
	got, err := os.ReadFile(configPath)
	if err != nil {
		t.Fatalf("read configPath: %v", err)
	}
	if string(got) != "routing: {}\n" {
		t.Fatalf("configPath content = %q, want the written document", got)
	}
}

// TestWaitForRuntimeConfigActivationReportsPersistedNotActiveOnKubernetesTarget
// covers the review on #3814: the mounted runtimePath file is a read-only
// ConfigMap mount that a Kubernetes-target write never touches, so its hash
// staying unchanged (and coincidentally matching the currently active
// document) must not be read as proof the new document activated.
func TestWaitForRuntimeConfigActivationReportsPersistedNotActiveOnKubernetesTarget(t *testing.T) {
	dir := t.TempDir()
	runtimePath := filepath.Join(dir, "config.yaml")
	staleContent := []byte("routing: {stale: true}\n")
	if err := os.WriteFile(runtimePath, staleContent, 0o644); err != nil {
		t.Fatalf("seed stale runtime file: %v", err)
	}

	t.Setenv(configwriter.ConfigMapNameEnv, "semantic-router-config")
	t.Setenv(configwriter.ConfigMapNamespaceEnv, "vllm-semantic-router-system")
	restoreWriter := stubInClusterConfigMapWriter(t, configwriter.NewConfigMapWriter(fakeclientset.NewSimpleClientset()))
	defer restoreWriter()

	// The active runtime's document hash coincidentally matches the stale
	// local file's hash: this is exactly the state that produced a false
	// "active" report before this fix, since nothing ever changed on disk.
	old := &config.RouterConfig{DocumentHash: configDocumentETagHash(staleContent)}
	server := &ClassificationAPIServer{runtimeRegistry: routerruntime.NewRegistry(old)}

	newDocument := []byte("routing: {new: true}\n")
	hash, status := server.waitForRuntimeConfigActivation(runtimePath, newDocument, 0)
	if status != "persisted" {
		t.Fatalf("status = %q, want persisted", status)
	}
	if hash != configDocumentETagHash(newDocument) {
		t.Fatalf("hash = %q, want the hash of the document that was actually written, not the stale mounted file", hash)
	}
}

// kubeletConfigMapVolume lays out a ConfigMap volume the way kubelet projects
// it: the file is a symlink into ..data, itself a symlink to a timestamped
// directory, so the config path resolves through symlinks.
func kubeletConfigMapVolume(t *testing.T, content []byte) string {
	t.Helper()
	dir := t.TempDir()
	revision := filepath.Join(dir, "..2026_12_10_00_00_00.000000001")
	if err := os.Mkdir(revision, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(revision, "config.yaml"), content, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Base(revision), filepath.Join(dir, "..data")); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "config.yaml")
	if err := os.Symlink(filepath.Join("..data", "config.yaml"), path); err != nil {
		t.Fatal(err)
	}
	return path
}

// Through a refreshing ConfigMap volume (configMap.liveReload), a Kubernetes-
// target write reaches the config watcher, so the API waits for the written
// document to activate instead of answering that only a restart applies it.
func TestWaitForRuntimeConfigActivationWaitsOnARefreshingConfigMapVolume(t *testing.T) {
	staleContent := []byte("routing: {stale: true}\n")
	runtimePath := kubeletConfigMapVolume(t, staleContent)

	t.Setenv(configwriter.ConfigMapNameEnv, "semantic-router-config")
	t.Setenv(configwriter.ConfigMapNamespaceEnv, "vllm-semantic-router-system")
	restoreWriter := stubInClusterConfigMapWriter(t, configwriter.NewConfigMapWriter(fakeclientset.NewSimpleClientset()))
	defer restoreWriter()

	newDocument := []byte("routing: {new: true}\n")
	registry := routerruntime.NewRegistry(&config.RouterConfig{DocumentHash: configDocumentETagHash(staleContent)})
	server := &ClassificationAPIServer{runtimeRegistry: registry}

	// kubelet swaps the volume and the watcher activates the document a moment later.
	go func() {
		time.Sleep(100 * time.Millisecond)
		registry.PublishRouterRuntimeSnapshot(routerruntime.RouterRuntimeSnapshot{
			Config: &config.RouterConfig{DocumentHash: configDocumentETagHash(newDocument)},
		})
	}()
	hash, status := server.waitForRuntimeConfigActivation(runtimePath, newDocument, 0)
	if status != "active" || hash != configDocumentETagHash(newDocument) {
		t.Fatalf("status = %q, hash = %q; want active with the written document's hash", status, hash)
	}

	// Not activated within the bound: pending (poll /config/hash), never persisted.
	previous := runtimeActivationTimeout
	runtimeActivationTimeout = 200 * time.Millisecond
	defer func() { runtimeActivationTimeout = previous }()
	other := []byte("routing: {other: true}\n")
	if _, status := server.waitForRuntimeConfigActivation(runtimePath, other, 0); status != "pending" {
		t.Fatalf("status = %q, want pending while kubelet has not propagated the ConfigMap", status)
	}
}

type fakeConfigMap struct {
	Namespace string
	Name      string
	Data      map[string]string
}

func (f *fakeConfigMap) toObject() *corev1.ConfigMap {
	return &corev1.ConfigMap{
		ObjectMeta: metav1.ObjectMeta{Namespace: f.Namespace, Name: f.Name},
		Data:       f.Data,
	}
}
