package handlers

import (
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
)

// The decision Playground lists the deployments of a newer Router's config,
// naming the fields it read them without, and its task catalog reads it too.
func TestTheDecisionPlaygroundReadsANewerRoutersConfig(t *testing.T) {
	t.Setenv(instanceSocketEnv, "")
	path := filepath.Join(t.TempDir(), "config.yaml")
	if err := os.WriteFile(path, []byte(newerRouterConfig), 0o600); err != nil {
		t.Fatal(err)
	}

	catalogSystemOnes = &catalogSystemOne{}
	capabilities := httptest.NewRecorder()
	DecisionModelHandlerWithConfig(emptyRuntime(t, nil).URL, path, DecisionForward{})(capabilities, httptest.NewRequest(http.MethodGet, "/api/decision-model/capabilities", nil))
	listed := decodeCapabilities(t, capabilities)
	if len(listed.Deployments) != 1 || listed.Deployments[0].ID != "remote-decider" {
		t.Errorf("decision deployments %+v", listed.Deployments)
	}
	assertNamesTheNewerFields(t, "the decision deployments", listed.UnknownFields)

	upstream := httptest.NewServer(http.NotFoundHandler())
	defer upstream.Close()
	tasks := httptest.NewRecorder()
	DecisionTaskCatalogHandler(path, upstream.URL)(tasks, httptest.NewRequest(http.MethodGet, "/api/decision-model/tasks", nil))
	if tasks.Code != http.StatusOK {
		t.Errorf("task catalog %d: %s", tasks.Code, tasks.Body.String())
	}
}
