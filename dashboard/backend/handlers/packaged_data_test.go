package handlers

import (
	"context"
	"os"
	"path/filepath"
	"testing"
)

// An install without the vllm-sr package beside the Dashboard reads the
// catalog and the built-in recipes its build packaged; with neither, the
// package's error stands.
func TestPackagedDataStandsInForAMissingPackage(t *testing.T) {
	missingPython := filepath.Join(t.TempDir(), "no-python")
	dir := t.TempDir()
	t.Setenv(packagedDataDirEnv, dir)

	if _, err := NewPackagedModelCatalogSource(missingPython).Load(context.Background()); err == nil {
		t.Fatal("a catalog loaded with neither the package nor packaged data")
	}
	for name, content := range map[string]string{packagedModelCatalogFile: `{"models":[]}`, packagedBuiltinRecipesFile: `{"bundles":[]}`} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if catalog, err := NewPackagedModelCatalogSource(missingPython).Load(context.Background()); err != nil || string(catalog) != `{"models":[]}` {
		t.Fatalf("catalog = %q, %v", catalog, err)
	}
	if recipes, err := NewPackagedBuiltinRecipeRunner(missingPython).List(context.Background()); err != nil || string(recipes) != `{"bundles":[]}` {
		t.Fatalf("built-in recipes = %q, %v", recipes, err)
	}
}
