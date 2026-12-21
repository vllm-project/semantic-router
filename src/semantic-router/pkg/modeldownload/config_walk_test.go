package modeldownload

import (
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// legacyExtractModelPaths and legacyRequiredFilesByModel are the walkers as
// they were before they skipped subtrees by type: every exported field of
// every value, recursively. The pruned walkers must return exactly what they
// return.
func legacyExtractModelPaths(cfg any) []string {
	var paths []string
	seen := map[string]bool{}
	var walk func(v reflect.Value)
	walk = func(v reflect.Value) {
		if !v.IsValid() {
			return
		}
		if v.Kind() == reflect.Pointer {
			if v.IsNil() {
				return
			}
			v = v.Elem()
		}
		switch v.Kind() {
		case reflect.Struct:
			t := v.Type()
			for i := 0; i < v.NumField(); i++ {
				if !t.Field(i).IsExported() {
					continue
				}
				field := v.Field(i)
				if isModelPathField(t.Field(i).Name) && field.Kind() == reflect.String {
					recordModelPath(field.String(), &paths, seen)
				}
				walk(field)
			}
		case reflect.Slice, reflect.Array:
			for i := 0; i < v.Len(); i++ {
				walk(v.Index(i))
			}
		case reflect.Map:
			for _, key := range v.MapKeys() {
				walk(v.MapIndex(key))
			}
		}
	}
	walk(reflect.ValueOf(cfg))
	return paths
}

func legacyRequiredFilesByModel(cfg any) map[string][]string {
	required := map[string][]string{}
	var walk func(v reflect.Value)
	walk = func(v reflect.Value) {
		if !v.IsValid() {
			return
		}
		if v.Kind() == reflect.Pointer {
			if v.IsNil() {
				return
			}
			v = v.Elem()
		}
		switch v.Kind() {
		case reflect.Struct:
			t := v.Type()
			for i := 0; i < v.NumField(); i++ {
				fieldType := t.Field(i)
				if !fieldType.IsExported() {
					continue
				}
				field := v.Field(i)
				if strings.HasSuffix(fieldType.Name, "MappingPath") && field.Kind() == reflect.String {
					recordRequiredMappingFile(required, field.String())
				}
				walk(field)
			}
		case reflect.Slice, reflect.Array:
			for i := 0; i < v.Len(); i++ {
				walk(v.Index(i))
			}
		case reflect.Map:
			for _, key := range v.MapKeys() {
				walk(v.MapIndex(key))
			}
		}
	}
	walk(reflect.ValueOf(cfg))
	return required
}

func prunedExtractModelPaths(v any) []string {
	var paths []string
	extractFromValue(reflect.ValueOf(v), &paths, map[string]bool{})
	return paths
}

func prunedRequiredFilesByModel(v any) map[string][]string {
	required := map[string][]string{}
	collectRequiredFilesByModel(reflect.ValueOf(v), required)
	return required
}

func sortedPaths(paths []string) []string {
	return slices.Sorted(slices.Values(paths))
}

// TestPrunedArtifactWalksMatchFullWalksOnRepositoryConfigs walks every
// configuration in the repository that parses, as written and scoped to each
// recipe as BuildModelSpecs scopes it.
func TestPrunedArtifactWalksMatchFullWalksOnRepositoryConfigs(t *testing.T) {
	_, file, _, _ := runtime.Caller(0)
	root := filepath.Join(filepath.Dir(file), "..", "..", "..", "..", "config")
	var files []string
	if err := filepath.WalkDir(root, func(path string, d os.DirEntry, err error) error {
		if err == nil && !d.IsDir() && (strings.HasSuffix(path, ".yaml") || strings.HasSuffix(path, ".yml")) {
			files = append(files, path)
		}
		return err
	}); err != nil {
		t.Fatal(err)
	}
	parsed, withPaths := 0, 0
	for _, path := range files {
		cfg, err := config.Parse(path)
		if err != nil || cfg == nil {
			data, readErr := os.ReadFile(path)
			if readErr != nil {
				continue
			}
			if cfg, err = config.ParseYAMLBytes(data); err != nil || cfg == nil {
				continue
			}
		}
		parsed++
		scopes := []*config.RouterConfig{cfg, cfg.ModelConsumerScope(), cfg.ConfigForGlobalModelServices()}
		for _, recipe := range cfg.ReachableRoutingRecipes() {
			scopes = append(scopes, cfg.ConfigForRecipe(recipe))
		}
		for _, scope := range scopes {
			want, got := legacyExtractModelPaths(scope), prunedExtractModelPaths(scope)
			if !slices.Equal(sortedPaths(want), sortedPaths(got)) {
				t.Errorf("%s: model paths differ: full walk %v, pruned walk %v", path, want, got)
			}
			if len(want) > 0 {
				withPaths++
			}
			if wantFiles, gotFiles := legacyRequiredFilesByModel(scope), prunedRequiredFilesByModel(scope); !reflect.DeepEqual(wantFiles, gotFiles) {
				t.Errorf("%s: required files differ: full walk %v, pruned walk %v", path, wantFiles, gotFiles)
			}
		}
	}
	if parsed == 0 {
		t.Fatal("no repository configuration parsed")
	}
	t.Logf("%d of %d configurations parsed; %d scopes name model paths", parsed, len(files), withPaths)
}

type walkLeaf struct {
	ModelPath        string
	ModelID          string
	LabelMappingPath string
	Name             string
	hiddenModelPath  string
}

type walkHolder struct {
	Leaf       walkLeaf
	LeafPtr    *walkLeaf
	Leaves     []walkLeaf
	LeafArray  [2]walkLeaf
	LeafByName map[string]*walkLeaf
	Opaque     any
	Count      int
	Next       *walkHolder
	internal   walkLeaf
}

type walkNothing struct {
	Name   string
	Labels map[string]string
	Rules  []struct{ Keyword string }
}

// TestPrunedArtifactWalksMatchFullWalksOnEveryShape covers every edge the
// walkers follow, a recursive type, and the values they never read: unexported
// fields and interfaces.
func TestPrunedArtifactWalksMatchFullWalksOnEveryShape(t *testing.T) {
	leaf := func(name string) walkLeaf {
		return walkLeaf{
			ModelPath: "models/" + name, ModelID: "models/" + name + "-id",
			LabelMappingPath: "models/" + name + "/label_mapping.json", Name: name,
			hiddenModelPath: "models/hidden-" + name,
		}
	}
	value := &walkHolder{
		Leaf: leaf("direct"), LeafPtr: &walkLeaf{ModelPath: "models/pointer"},
		Leaves: []walkLeaf{leaf("slice-a"), leaf("slice-b")}, LeafArray: [2]walkLeaf{leaf("array")},
		LeafByName: map[string]*walkLeaf{"m": {ModelID: "models/map", LabelMappingPath: "models/map/pii_mapping.json"}},
		Opaque:     walkLeaf{ModelPath: "models/behind-interface"},
		Next:       &walkHolder{Leaf: leaf("recursive")},
		internal:   leaf("unexported"),
	}
	for _, v := range []any{value, *value, walkNothing{Name: "x", Labels: map[string]string{"ModelPath": "models/no"}}} {
		want, got := legacyExtractModelPaths(v), prunedExtractModelPaths(v)
		if !slices.Equal(sortedPaths(want), sortedPaths(got)) {
			t.Errorf("%T: model paths differ: full walk %v, pruned walk %v", v, want, got)
		}
		if wantFiles, gotFiles := legacyRequiredFilesByModel(v), prunedRequiredFilesByModel(v); !reflect.DeepEqual(wantFiles, gotFiles) {
			t.Errorf("%T: required files differ: full walk %v, pruned walk %v", v, wantFiles, gotFiles)
		}
	}
	if got := prunedExtractModelPaths(value); !slices.Contains(got, "models/recursive") || slices.Contains(got, "models/behind-interface") || slices.Contains(got, "models/hidden-direct") {
		t.Errorf("pruned walk read the wrong fields: %v", got)
	}
	if holdsArtifactField(reflect.TypeOf(walkNothing{})) {
		t.Error("a type without a model or mapping path field is walked")
	}
}
