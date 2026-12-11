package handlers

import (
	"net/http"
	"path/filepath"
	"testing"

	"github.com/vllm-project/semantic-router/dashboard/backend/mcp"
	"github.com/vllm-project/semantic-router/dashboard/backend/workflowstore"
)

func TestMCPCreateDuplicatePreservesStoredConfig(t *testing.T) {
	store, err := workflowstore.Open(filepath.Join(t.TempDir(), "workflow.sqlite"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = store.Close() })
	manager, err := mcp.NewManager(store)
	if err != nil {
		t.Fatal(err)
	}
	handler := NewMCPHandler(manager, false)
	original := storedMCPServerConfig("duplicate")
	first := serveMCPRequest(handler.CreateServerHandler(), http.MethodPost, "/api/mcp/servers", original)
	if first.Code != http.StatusCreated {
		t.Fatalf("first POST: status=%d body=%s", first.Code, first.Body.String())
	}
	second := serveMCPRequest(handler.CreateServerHandler(), http.MethodPost, "/api/mcp/servers", original)
	if second.Code != http.StatusConflict {
		t.Fatalf("second POST: status=%d body=%s, want 409", second.Code, second.Body.String())
	}
	duplicate := *original
	duplicate.Name = "Replacement"
	third := serveMCPRequest(handler.CreateServerHandler(), http.MethodPost, "/api/mcp/servers", &duplicate)
	if third.Code != http.StatusConflict {
		t.Fatalf("replacement POST: status=%d body=%s, want 409", third.Code, third.Body.String())
	}
	reloaded, err := mcp.NewManager(store)
	if err != nil {
		t.Fatal(err)
	}
	stored, ok := reloaded.GetServer(original.ID)
	if !ok || stored.Name != original.Name {
		t.Fatalf("stored config=%+v, want original name %q", stored, original.Name)
	}
}

func TestMCPCreateStorageFailureReturnsInternalError(t *testing.T) {
	store, err := workflowstore.Open(filepath.Join(t.TempDir(), "workflow.sqlite"))
	if err != nil {
		t.Fatal(err)
	}
	manager, err := mcp.NewManager(store)
	if err != nil {
		t.Fatal(err)
	}
	if err := store.Close(); err != nil {
		t.Fatal(err)
	}
	handler := NewMCPHandler(manager, false)
	config := storedMCPServerConfig("new-server")
	response := serveMCPRequest(handler.CreateServerHandler(), http.MethodPost, "/api/mcp/servers", config)
	if response.Code != http.StatusInternalServerError {
		t.Fatalf("status=%d body=%s, want 500", response.Code, response.Body.String())
	}
	if _, ok := manager.GetServer(config.ID); ok {
		t.Fatal("failed create stored config in memory")
	}
}
