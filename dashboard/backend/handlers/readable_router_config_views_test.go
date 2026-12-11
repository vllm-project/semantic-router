package handlers

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// The views of a newer Router's config work: the editor opens it read-only
// and names the fields it leaves out, and the views that read the whole
// config, catalog prices, the global block and the model views, read it
// without those fields instead of failing.
func TestTheViewsReadANewerRoutersConfig(t *testing.T) {
	path := writeConfigFile(t, newerRouterConfig)

	editorView := httptest.NewRecorder()
	ActiveDSLHandler(path, false)(editorView, httptest.NewRequest(http.MethodGet, "/api/dsl/active", nil))
	var view activeDSLView
	if err := json.Unmarshal(editorView.Body.Bytes(), &view); err != nil || editorView.Code != http.StatusOK {
		t.Fatalf("editor view %d: %s", editorView.Code, editorView.Body.String())
	}
	if view.Error != "" || !strings.Contains(view.DSL, "everything") || !view.Readonly {
		t.Errorf("editor view: error %q, read-only %v, DSL %q", view.Error, view.Readonly, view.DSL)
	}
	assertNamesTheNewerFields(t, "the editor view", view.UnknownFields)

	prices := httptest.NewRecorder()
	CatalogPricesHandler(path)(prices, httptest.NewRequest(http.MethodGet, "/api/router/config/catalog-prices", nil))
	if prices.Code != http.StatusOK {
		t.Errorf("catalog prices %d: %s", prices.Code, prices.Body.String())
	}
	global := httptest.NewRecorder()
	GlobalConfigYAMLHandler(path)(global, httptest.NewRequest(http.MethodGet, "/api/router/config/global/raw", nil))
	if global.Code != http.StatusOK {
		t.Errorf("global block %d: %s", global.Code, global.Body.String())
	}
	if cfg, err := ReadPersistedRouterConfig(path); err != nil || len(cfg.Decisions) != 1 {
		t.Errorf("the model views' config: %v", err)
	}
}

// A config this build reads in full keeps the editor writable and names
// nothing.
func TestAKnownConfigNamesNoUnknownFields(t *testing.T) {
	path := writeConfigFile(t, knownRouterConfig())
	editorView := httptest.NewRecorder()
	ActiveDSLHandler(path, false)(editorView, httptest.NewRequest(http.MethodGet, "/api/dsl/active", nil))
	var view activeDSLView
	if err := json.Unmarshal(editorView.Body.Bytes(), &view); err != nil {
		t.Fatal(err)
	}
	if view.Readonly || len(view.UnknownFields) != 0 || view.Error != "" {
		t.Errorf("a known config: read-only %v, unknown %q, error %q", view.Readonly, view.UnknownFields, view.Error)
	}
}
