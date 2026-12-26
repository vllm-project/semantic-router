package handlers

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"testing"
)

func TestUpdateConfigHandlerRejectsStaleSnapshot(t *testing.T) {
	tempDir := t.TempDir()
	configPath := createValidTestConfig(t, tempDir)

	// Read the ETag the Dashboard would get from GET /api/router/config/all.
	readReq := httptest.NewRequest(http.MethodGet, "/api/router/config/all", nil)
	readW := httptest.NewRecorder()
	ConfigHandler(configPath, false)(readW, readReq)
	if readW.Code != http.StatusOK {
		t.Fatalf("GET config status = %d, want 200", readW.Code)
	}
	etag := readW.Header().Get("ETag")
	if etag == "" {
		t.Fatal("GET config did not set an ETag")
	}

	// First save with the current ETag succeeds and changes the file.
	firstBody, err := json.Marshal(canonicalConfigBody("127.0.0.1:8000"))
	if err != nil {
		t.Fatal(err)
	}
	firstReq := httptest.NewRequest(http.MethodPost, "/api/router/config/update", bytes.NewReader(firstBody))
	firstReq.Header.Set("Content-Type", "application/json")
	firstReq.Header.Set("If-Match", etag)
	firstW := httptest.NewRecorder()
	UpdateConfigHandler(configPath, false, tempDir)(firstW, firstReq)
	if firstW.Code != http.StatusOK {
		t.Fatalf("first save status = %d, want 200: %s", firstW.Code, firstW.Body.String())
	}

	saved, err := os.ReadFile(configPath)
	if err != nil {
		t.Fatal(err)
	}
	wantETag := configETag(saved)

	// A second save carrying the stale ETag must be rejected without changing disk.
	secondReq := httptest.NewRequest(http.MethodPost, "/api/router/config/update", bytes.NewReader(firstBody))
	secondReq.Header.Set("Content-Type", "application/json")
	secondReq.Header.Set("If-Match", etag)
	secondW := httptest.NewRecorder()
	UpdateConfigHandler(configPath, false, tempDir)(secondW, secondReq)
	if secondW.Code != http.StatusConflict {
		t.Fatalf("stale save status = %d, want 409: %s", secondW.Code, secondW.Body.String())
	}

	var result map[string]any
	if decodeErr := json.Unmarshal(secondW.Body.Bytes(), &result); decodeErr != nil {
		t.Fatalf("conflict response is not JSON: %v", decodeErr)
	}
	if result["error"] != "config_conflict" {
		t.Errorf("conflict error = %v, want config_conflict", result["error"])
	}

	after, err := os.ReadFile(configPath)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(after, saved) {
		t.Fatal("stale save changed the persisted config")
	}
	if got := configETag(after); got != wantETag {
		t.Fatalf("persisted config ETag changed from %s to %s", wantETag, got)
	}
}

func TestUpdateConfigHandlerWithoutIfMatchPreservesLegacyBehavior(t *testing.T) {
	tempDir := t.TempDir()
	configPath := createValidTestConfig(t, tempDir)
	body, err := json.Marshal(canonicalConfigBody("127.0.0.1:8000"))
	if err != nil {
		t.Fatal(err)
	}
	req := httptest.NewRequest(http.MethodPost, "/api/router/config/update", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	UpdateConfigHandler(configPath, false, tempDir)(w, req)
	if w.Code != http.StatusOK {
		t.Fatalf("save without If-Match status = %d, want 200: %s", w.Code, w.Body.String())
	}
}

func TestConfigETagMatches(t *testing.T) {
	data := []byte("version: v0.5\n")
	tag := configETag(data)
	cases := []struct {
		name    string
		ifMatch string
		want    bool
	}{
		{"absent", "", true},
		{"exact", tag, true},
		{"weak", "W/" + tag, true},
		{"list", `"other", ` + tag, true},
		{"stale", `"stale"`, false},
		{"credential view", configETagForView(data, true), true},
		{"redacted view", configETagForView(data, false), true},
		{"other document view", configETagForView([]byte("version: v0.4\n"), true), false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := configETagMatches(tc.ifMatch, data); got != tc.want {
				t.Errorf("configETagMatches(%q) = %v, want %v", tc.ifMatch, got, tc.want)
			}
		})
	}
}
