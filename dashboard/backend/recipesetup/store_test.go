package recipesetup

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func TestTheDraftIsOwnerOnlyAndKeepsKeyReferencesOnly(t *testing.T) {
	dir := t.TempDir()
	store := NewStore(dir)
	draft, err := store.Update(func(d *Draft) error {
		id := d.NewConnectionID("My Gateway")
		d.Connections = append(d.Connections, Connection{
			ID: id, Name: "My Gateway", Provider: "openai-compatible",
			BaseURL: "https://gateway.example.com/v1", KeyFile: "/state/provider-keys/key-1",
		})
		d.Recipe("coding").Bindings["general.0"] = Binding{Connection: id, Model: "m", APIFormat: "chat_completions"}
		return nil
	})
	if err != nil {
		t.Fatalf("update: %v", err)
	}
	if draft.Connections[0].ID != "my-gateway" {
		t.Fatalf("connection id = %q, want my-gateway", draft.Connections[0].ID)
	}
	info, err := os.Stat(filepath.Join(dir, draftFile))
	if err != nil {
		t.Fatalf("stat draft: %v", err)
	}
	if info.Mode().Perm() != 0o600 {
		t.Fatalf("draft mode = %v, want 0600", info.Mode().Perm())
	}
	loaded, err := store.Load()
	if err != nil || loaded.Recipe("coding").Bindings["general.0"].Model != "m" {
		t.Fatalf("reload = %+v, %v", loaded, err)
	}
}

func TestAFailedUpdateWritesNothing(t *testing.T) {
	store := NewStore(t.TempDir())
	if _, err := store.Update(func(d *Draft) error {
		d.Connections = append(d.Connections, Connection{ID: "a"})
		return errors.New("refused")
	}); err == nil {
		t.Fatal("update error was swallowed")
	}
	draft, err := store.Load()
	if err != nil || len(draft.Connections) != 0 {
		t.Fatalf("draft after a refused update = %+v, %v; want empty", draft, err)
	}
}

func TestRemovingAConnectionDropsItsBindingsAndTests(t *testing.T) {
	draft := Draft{Connections: []Connection{{ID: "a"}, {ID: "b"}}}
	draft.Recipe("coding").Bindings["fast.0"] = Binding{Connection: "a", Model: "x"}
	draft.Recipe("coding").Bindings["general.0"] = Binding{Connection: "b", Model: "y"}
	draft.RecordTest(TestResult{Connection: "a", Model: "x"})
	draft.RecordTest(TestResult{Connection: "b", Model: "y"})
	removed, ok := draft.RemoveConnection("a")
	if !ok || removed.ID != "a" {
		t.Fatalf("RemoveConnection = %+v, %v", removed, ok)
	}
	if _, bound := draft.Recipe("coding").Bindings["fast.0"]; bound || len(draft.Tests) != 1 || len(draft.Connections) != 1 {
		t.Fatalf("draft after removal = %+v", draft)
	}
}

func TestConnectionIDsStayUnique(t *testing.T) {
	draft := Draft{Connections: []Connection{{ID: "openrouter"}}}
	if id := draft.NewConnectionID("OpenRouter"); id != "openrouter-2" {
		t.Fatalf("id = %q, want openrouter-2", id)
	}
	if id := draft.NewConnectionID("!!!"); id != "source" {
		t.Fatalf("id = %q, want source", id)
	}
}

func TestTheMarkerSitsBesideTheRuntimeConfig(t *testing.T) {
	dir := t.TempDir()
	runtime := filepath.Join(dir, "runtime-config.yaml")
	if got := MarkerPath(runtime); got != filepath.Join(dir, "runtime-config.recipe-setup.json") {
		t.Fatalf("MarkerPath = %q", got)
	}
	if selection, err := ReadMarker(runtime); selection != nil || err != nil {
		t.Fatalf("ReadMarker without a marker = %+v, %v; want nil, nil", selection, err)
	}
	if err := os.WriteFile(MarkerPath(runtime), []byte(`{"recipe":"coding","version":"1.0.0","style":"frontier-api","decision_model":"vllm-sr/d3-turbo"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	selection, err := ReadMarker(runtime)
	if err != nil || selection.Recipe != "coding" || selection.Style != "frontier-api" {
		t.Fatalf("ReadMarker = %+v, %v", selection, err)
	}
	if err := RemoveMarker(runtime); err != nil {
		t.Fatal(err)
	}
	if err := RemoveMarker(runtime); err != nil {
		t.Fatalf("removing a removed marker = %v, want nil", err)
	}
	if err := os.WriteFile(MarkerPath(runtime), []byte(`{"version":"1"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadMarker(runtime); err == nil {
		t.Fatal("a marker naming no recipe was accepted")
	}
}
