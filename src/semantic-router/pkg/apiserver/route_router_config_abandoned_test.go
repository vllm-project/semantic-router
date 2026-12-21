//go:build !windows

package apiserver

import (
	"bytes"
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// A config replacement whose client leaves while it is validated, as when the
// process that sent it restarts mid-request, changes nothing and gives the
// config lock back at once: the next mutation does not meet
// DEPLOY_IN_PROGRESS for the rest of a validation nobody waits for.
func TestAConfigMutationWhoseClientLeftReleasesTheLock(t *testing.T) {
	t.Setenv(recipeStoreDirEnv, t.TempDir())
	configPath := filepath.Join(t.TempDir(), "config.yaml")
	original := []byte("version: v0.5\n")
	if err := os.WriteFile(configPath, original, 0o600); err != nil {
		t.Fatal(err)
	}
	server := &ClassificationAPIServer{configPath: configPath}

	entered, release := make(chan struct{}), make(chan struct{})
	validator := routerConfigMutationValidator
	routerConfigMutationValidator = func(doc map[string]any, parsePath string) ([]byte, *config.RouterConfig, error) {
		close(entered)
		<-release
		return validator(doc, parsePath)
	}
	t.Cleanup(func() { routerConfigMutationValidator = validator })
	defer close(release)

	ctx, leave := context.WithCancel(context.Background())
	request := httptest.NewRequest(http.MethodPut, "/api/v1/config", bytes.NewBufferString(`{"yaml":"version: v0.5\n"}`)).WithContext(ctx)
	finished := make(chan struct{})
	go func() {
		server.handleConfigPut(httptest.NewRecorder(), request)
		close(finished)
	}()
	<-entered
	leave()
	select {
	case <-finished:
	case <-time.After(5 * time.Second):
		t.Fatal("the mutation kept the config lock after its client left")
	}

	guard, ok := server.acquireConfigMutationGuard(httptest.NewRecorder())
	if !ok {
		t.Fatal("the next mutation met DEPLOY_IN_PROGRESS")
	}
	guard.Release()
	if persisted, err := os.ReadFile(configPath); err != nil || !bytes.Equal(persisted, original) {
		t.Fatalf("an abandoned mutation changed the config: %q (%v)", persisted, err)
	}
}
