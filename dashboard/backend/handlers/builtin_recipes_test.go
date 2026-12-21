package handlers

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

const builtinRecipeListing = `{
  "bundles": [{
    "files": ["README.md", "config.yaml", "metadata.yaml", "probes.yaml", "recipe.dsl"],
    "name": "software-engineering",
    "recipes": [{
      "decisions": [
        {"algorithm": null, "description": "Refuse a prompt attack.", "minimum_candidates": 0, "name": "blocked"},
        {"algorithm": "static", "description": "Plan the work before doing it.", "minimum_candidates": 1, "name": "plan"}
      ],
      "description": "Route a coding agent's session by what each instruction asks for.",
      "name": "software-engineering"
    }],
    "sha256": "sha256:aaaa"
  }],
  "catalog_version": "latest"
}`

type fakeBuiltinRecipeRunner struct {
	listing   []byte
	listErr   error
	listCalls int
}

func (runner *fakeBuiltinRecipeRunner) List(context.Context) ([]byte, error) {
	runner.listCalls++
	return runner.listing, runner.listErr
}

func TestBuiltinRecipesHandlerReturnsTheListingAndCachesSuccess(t *testing.T) {
	t.Parallel()

	runner := &fakeBuiltinRecipeRunner{listErr: errors.New("python unavailable")}
	handler := BuiltinRecipesHandler(runner)
	get := func() *httptest.ResponseRecorder {
		response := httptest.NewRecorder()
		handler.ServeHTTP(response, httptest.NewRequest(http.MethodGet, "/api/recipes/builtin", nil))
		return response
	}
	if response := get(); response.Code != http.StatusServiceUnavailable {
		t.Fatalf("failed load status=%d body=%s", response.Code, response.Body.String())
	}

	runner.listing, runner.listErr = []byte(builtinRecipeListing), nil
	for attempt := 0; attempt < 2; attempt++ {
		response := get()
		if response.Code != http.StatusOK || response.Header().Get("Content-Type") != "application/json" {
			t.Fatalf("attempt %d status=%d body=%s", attempt, response.Code, response.Body.String())
		}
		var catalog BuiltinRecipeCatalog
		if err := json.Unmarshal(response.Body.Bytes(), &catalog); err != nil {
			t.Fatal(err)
		}
		blocked := catalog.Bundles[0].Recipes[0].Decisions[0]
		if catalog.CatalogVersion != "latest" || catalog.Bundles[0].Name != "software-engineering" ||
			blocked.Name != "blocked" || blocked.Algorithm != nil || blocked.MinimumCandidates != 0 || blocked.Description != "Refuse a prompt attack." {
			t.Fatalf("listing = %+v", catalog)
		}
		if strings.Contains(response.Body.String(), "files") {
			t.Fatalf("listing exposed bundle files: %s", response.Body.String())
		}
	}
	if runner.listCalls != 2 {
		t.Fatalf("list calls=%d want=2 (one failure, then one cached success)", runner.listCalls)
	}
}

func TestBuiltinRecipesHandlerFailsClosedWithoutLeakingDetails(t *testing.T) {
	t.Parallel()

	for _, test := range []struct {
		name   string
		runner *fakeBuiltinRecipeRunner
		status int
		code   string
	}{
		{"command failure", &fakeBuiltinRecipeRunner{listErr: errors.New("/private/install secret-token")}, http.StatusServiceUnavailable, "builtin_recipes_unavailable"},
		{"invalid json", &fakeBuiltinRecipeRunner{listing: []byte("/private/install")}, http.StatusBadGateway, "builtin_recipes_contract_invalid"},
		{"missing version", &fakeBuiltinRecipeRunner{listing: []byte(`{"bundles":[]}`)}, http.StatusBadGateway, "builtin_recipes_contract_invalid"},
		{"negative minimum", &fakeBuiltinRecipeRunner{listing: []byte(strings.Replace(builtinRecipeListing, `"minimum_candidates": 1`, `"minimum_candidates": -1`, 1))}, http.StatusBadGateway, "builtin_recipes_contract_invalid"},
	} {
		t.Run(test.name, func(t *testing.T) {
			response := httptest.NewRecorder()
			BuiltinRecipesHandler(test.runner).ServeHTTP(response, httptest.NewRequest(http.MethodGet, "/api/recipes/builtin", nil))
			var body BuiltinRecipeErrorResponse
			if err := json.Unmarshal(response.Body.Bytes(), &body); err != nil {
				t.Fatal(err)
			}
			if response.Code != test.status || body.Error != test.code {
				t.Fatalf("status=%d body=%s", response.Code, response.Body.String())
			}
			if strings.Contains(response.Body.String(), "private") || strings.Contains(response.Body.String(), "secret") {
				t.Fatalf("error leaked runner details: %s", response.Body.String())
			}
		})
	}
}

func TestPackagedBuiltinRecipeRunnerUsesIsolatedModule(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("fake executable contract uses a POSIX shell")
	}

	directory := t.TempDir()
	executable := filepath.Join(directory, "python3")
	script := `#!/bin/sh
set -eu
[ "$#" -eq 3 ]
[ "$1" = "-m" ]
[ "$2" = "cli.builtin_recipes_json" ]
[ "$3" = "list" ]
[ ! -e config.yaml ]
printf '{"catalog_version":"latest","bundles":[]}'
`
	if err := os.WriteFile(executable, []byte(script), 0o700); err != nil {
		t.Fatalf("write fake CLI: %v", err)
	}
	runner := NewPackagedBuiltinRecipeRunner(executable)

	listing, err := runner.List(context.Background())
	if err != nil || string(listing) != `{"catalog_version":"latest","bundles":[]}` {
		t.Fatalf("list = %s, %v", listing, err)
	}
}
