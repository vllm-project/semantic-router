package setupmode

import (
	"os"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/dashboard/backend/recipesetup"
)

// configRecipeRuntime is what the Router runs during a recipe's setup: a
// canonical config with no setup block, which the Router would refuse.
const configRecipeRuntime = `version: v0.5
listeners:
  - name: http-8899
    address: 0.0.0.0
    port: 8899
`

const recipeMarker = `{"recipe":"software-engineering","version":"1.0.0","style":"frontier-api","decision_model":"vllm-sr/d3-turbo"}`

func TestResolve_RecipeMarkerTurnsSetupModeOn(t *testing.T) {
	path := newConfigFile(t, configRecipeRuntime)
	resolver := New(path, false)
	if resolver.Active() {
		t.Fatal("Active() = true before any marker")
	}

	writeConfig(t, recipesetup.MarkerPath(path), recipeMarker)
	got := resolver.Resolve()
	if !got.Active || got.Source != SourceRecipe || got.Conflict || got.Reason != "" {
		t.Fatalf("Resolve() = %+v, want active from the recipe marker with no conflict", got)
	}
	if got.Recipe == nil || got.Recipe.Recipe != "software-engineering" || got.Recipe.Style != "frontier-api" {
		t.Fatalf("Recipe = %+v, want the marker's selection", got.Recipe)
	}

	if err := os.Remove(recipesetup.MarkerPath(path)); err != nil {
		t.Fatal(err)
	}
	if resolver.Active() {
		t.Fatal("Active() = true after the marker was removed; activation must close setup")
	}
}

func TestResolve_InvalidRecipeMarkerFailsClosed(t *testing.T) {
	path := newConfigFile(t, configRecipeRuntime)
	writeConfig(t, recipesetup.MarkerPath(path), `{"recipe": }`)
	got := New(path, true).Resolve()
	if got.Active {
		t.Fatalf("Active = true for an invalid marker; the bootstrap gate must stay closed")
	}
	if got.Reason == "" || strings.Contains(got.Reason, path) {
		t.Fatalf("Reason = %q, want an explanation without the absolute path", got.Reason)
	}
}

func TestResolve_ConfigSetupBlockStillWinsOverAMarker(t *testing.T) {
	path := newConfigFile(t, configSetupModeOn)
	writeConfig(t, recipesetup.MarkerPath(path), recipeMarker)
	got := New(path, true).Resolve()
	if !got.Active || got.Source != SourceConfig || got.Recipe != nil {
		t.Fatalf("Resolve() = %+v, want the config's own setup mode", got)
	}
}
