package router

import (
	"net/http"
	"net/http/httptest"
	"net/url"
	"path/filepath"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/dashboard/backend/handlers"
	"github.com/vllm-project/semantic-router/dashboard/backend/recipe"
)

// A client that accepts gzip reads a probe's ETag after the compression layer
// has weakened it; sending that tag back as If-Match must still run the probe
// action, as it does for a client that reads the answer uncompressed.
func TestRecipeProbeETagFromGzipAnswerRoundTripsIntoIfMatch(t *testing.T) {
	service := recipe.NewService(recipe.Options{
		Directory: filepath.Join("..", "recipe", "testdata", "recipes", "privacy"),
	})
	probes, err := service.ListProbes(recipe.ListOptions{Page: 1, PageSize: 200})
	if err != nil || len(probes.Items) == 0 {
		t.Fatalf("ListProbes() = %#v, %v", probes, err)
	}
	recipeHandler := handlers.NewRecipeHandler(service)
	handler := compressResponses(http.HandlerFunc(recipeHandler.ProbeAction))
	// The compression layer only gzips answers of 1 KB and more, so take a
	// probe whose detail is that large, as several of the recipe's are.
	basePath := ""
	for _, probe := range probes.Items {
		path := "/api/recipe/probes/" + url.PathEscape(probe.DecisionID) + "/" + url.PathEscape(probe.VariantID)
		detail := httptest.NewRecorder()
		recipeHandler.ProbeAction(detail, httptest.NewRequest(http.MethodGet, path, nil))
		if detail.Code == http.StatusOK && detail.Body.Len() >= 1024 {
			basePath = path
			break
		}
	}
	if basePath == "" {
		t.Fatal("no probe detail of 1 KB or more in the privacy recipe")
	}

	detailRequest := httptest.NewRequest(http.MethodGet, basePath, nil)
	detailRequest.Header.Set("Accept-Encoding", "gzip, deflate")
	detailResponse := httptest.NewRecorder()
	handler.ServeHTTP(detailResponse, detailRequest)
	if detailResponse.Code != http.StatusOK || detailResponse.Header().Get("Content-Encoding") != "gzip" {
		t.Fatalf("detail status = %d, headers = %v", detailResponse.Code, detailResponse.Header())
	}
	etag := detailResponse.Header().Get("ETag")
	if etag != `W/"`+probes.RecipeDigest+`"` {
		t.Fatalf("ETag = %q, recipe digest = %q", etag, probes.RecipeDigest)
	}

	actionRequest := httptest.NewRequest(http.MethodPost, basePath+"/run-plan", nil)
	actionRequest.Header.Set("Accept-Encoding", "gzip, deflate")
	actionRequest.Header.Set("If-Match", etag)
	actionResponse := httptest.NewRecorder()
	handler.ServeHTTP(actionResponse, actionRequest)
	if actionResponse.Code != http.StatusOK {
		t.Fatalf("run-plan with If-Match %q status = %d, body = %s", etag, actionResponse.Code, actionResponse.Body.String())
	}

	staleRequest := httptest.NewRequest(http.MethodPost, basePath+"/run-plan", nil)
	staleRequest.Header.Set("If-Match", `W/"sha256:`+strings.Repeat("0", 64)+`"`)
	staleResponse := httptest.NewRecorder()
	handler.ServeHTTP(staleResponse, staleRequest)
	if staleResponse.Code == http.StatusOK {
		t.Fatalf("run-plan with a stale weak tag status = %d, want a rejection", staleResponse.Code)
	}
}
