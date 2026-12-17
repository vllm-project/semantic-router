//go:build !windows

package apiserver

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/k8s/configwriter"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerruntime"
)

// A config replacement hands the Router's reload of the written file the parse
// it validated, equal to the reload's own parse of that file, so the reload
// does not parse the document again.
func TestConfigPutHandsItsParseToTheReload(t *testing.T) {
	t.Setenv(recipeStoreDirEnv, t.TempDir())
	t.Setenv(config.ConfigBaseDirEnv, "")
	path := writeDeployTestBaseConfig(t)
	base, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	serving, err := config.Parse(path)
	if err != nil {
		t.Fatal(err)
	}
	registry := routerruntime.NewRegistry(serving)
	server := &ClassificationAPIServer{configPath: path, runtimeRegistry: registry}
	body, err := json.Marshal(RouterConfigUpdateRequest{
		YAML: string(mustMarshalCanonicalConfigYAML(t, minimalDeployTestConfig("new_route"))),
	})
	if err != nil {
		t.Fatal(err)
	}
	request := httptest.NewRequest(http.MethodPut, apiConfigPath, bytes.NewReader(body))
	setConfigPrecondition(t, request, path)
	response := httptest.NewRecorder()
	done := make(chan struct{})
	go func() {
		defer close(done)
		server.setupRoutes().ServeHTTP(response, request)
	}()

	// Stand in for the file watcher, which reloads the file once its revision
	// changes.
	var written []byte
	deadline := time.Now().Add(time.Minute)
	for {
		if data, readErr := os.ReadFile(path); readErr == nil && !bytes.Equal(data, base) {
			written = data
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("the replacement did not write the file")
		}
		select {
		case <-done:
			t.Fatalf("the replacement returned without writing: %d %s", response.Code, response.Body.String())
		case <-time.After(time.Millisecond):
		}
	}
	resolved, err := filepath.EvalSymlinks(path)
	if err != nil {
		t.Fatal(err)
	}
	handedOver := registry.TakeParsedConfig(resolved, configDocumentETagHash(written))
	if handedOver == nil {
		t.Fatal("the replacement handed the reload no parse")
	}
	reloaded, err := config.ParseFileBytes(written, resolved)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(handedOver, reloaded) {
		t.Fatal("the handed-over parse differs from the reload's own parse of the written file")
	}
	registry.UpdateConfig(handedOver)
	select {
	case <-done:
	case <-time.After(time.Minute):
		t.Fatal("the replacement did not observe the activation")
	}
	if response.Code != http.StatusOK {
		t.Fatalf("replacement: %d %s", response.Code, response.Body.String())
	}
}

// Only a parse of the exact document a write persists is handed over, and none
// for a Kubernetes target, whose write reaches the file only through a sync.
func TestOnlyAParseOfTheWrittenDocumentIsHandedOver(t *testing.T) {
	written := []byte("version: v0.5\n")
	digest := configDocumentETagHash(written)
	for _, tc := range []struct {
		name       string
		hash       string
		kubernetes bool
		want       bool
	}{
		{name: "the written document", hash: digest, want: true},
		{name: "a document whose keys then moved to the key store", hash: configDocumentETagHash([]byte("version: v0.5\nkeys: moved\n"))},
		{name: "a Kubernetes target", hash: digest, kubernetes: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if tc.kubernetes {
				t.Setenv(configwriter.ConfigMapNameEnv, "semantic-router-config")
				t.Setenv(configwriter.ConfigMapNamespaceEnv, "vllm-semantic-router-system")
			}
			path := filepath.Join(t.TempDir(), "config.yaml")
			registry := routerruntime.NewRegistry(nil)
			server := &ClassificationAPIServer{runtimeRegistry: registry}
			parsed := &config.RouterConfig{DocumentHash: tc.hash}
			server.offerParsedConfig(parsedRouterConfig{path: path, cfg: parsed}, written)
			if got := registry.TakeParsedConfig(path, digest) == parsed; got != tc.want {
				t.Fatalf("handed over = %v, want %v", got, tc.want)
			}
		})
	}

	path := filepath.Join(t.TempDir(), "config.yaml")
	registry := routerruntime.NewRegistry(nil)
	server := &ClassificationAPIServer{runtimeRegistry: registry}
	withdraw := server.offerParsedConfig(parsedRouterConfig{path: path, cfg: &config.RouterConfig{DocumentHash: digest}}, written)
	withdraw()
	if registry.TakeParsedConfig(path, digest) != nil {
		t.Fatal("a failed write's parse was still handed over")
	}
}
