package configschema

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	routerconfig "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func repositoryRoot(t *testing.T) string {
	t.Helper()
	_, filename, _, ok := runtime.Caller(0)
	if !ok {
		t.Fatal("resolve schema test path")
	}
	return filepath.Clean(filepath.Join(filepath.Dir(filename), "../../../.."))
}

func TestGeneratedArtifactsMatchGoSource(t *testing.T) {
	root := repositoryRoot(t)
	want, err := GenerateFromSource(root)
	if err != nil {
		t.Fatal(err)
	}
	artifacts := []string{
		filepath.Join(root, "src", "semantic-router", "pkg", "configschema", "router-config-v0.5.schema.json"),
	}
	for _, artifact := range artifacts {
		got, readErr := os.ReadFile(artifact)
		if readErr != nil {
			t.Fatalf("read %s: %v", artifact, readErr)
		}
		if !bytes.Equal(got, want) {
			t.Fatalf("generated config schema is stale: %s; run go generate ./pkg/configschema", artifact)
		}
	}
	if !bytes.Equal(Document(), want) {
		t.Fatal("embedded schema does not match generated Go source")
	}
	wantTypeScript, err := GenerateTypeScriptContract(want)
	if err != nil {
		t.Fatal(err)
	}
	typeScriptPath := filepath.Join(root, "dashboard", "frontend", "src", "generated", "routerConfigContract.ts")
	gotTypeScript, err := os.ReadFile(typeScriptPath)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(gotTypeScript, wantTypeScript) {
		t.Fatalf("generated config contract is stale: %s; run go generate ./pkg/configschema", typeScriptPath)
	}
}

func TestCanonicalSchemaIsTheOnlyTrackedSchemaArtifact(t *testing.T) {
	root := repositoryRoot(t)
	for _, obsolete := range []string{
		filepath.Join(root, "config", "schemas", "router-config-v0.5.schema.json"),
		filepath.Join(root, "src", "vllm-sr", "cli", "config_schema", "router-config-v0.5.schema.json"),
		filepath.Join(root, "dashboard", "frontend", "src", "generated", "router-config-v0.5.schema.json"),
	} {
		if _, err := os.Stat(obsolete); err == nil {
			t.Errorf("obsolete schema mirror still exists: %s", obsolete)
		} else if !os.IsNotExist(err) {
			t.Errorf("inspect obsolete schema mirror %s: %v", obsolete, err)
		}
	}
}

func TestSchemaPublishesEveryRoutingSurface(t *testing.T) {
	var document struct {
		Properties map[string]json.RawMessage `json:"properties"`
		Extension  schemaExtension            `json:"x-vllm-sr"`
	}
	if err := json.Unmarshal(Document(), &document); err != nil {
		t.Fatal(err)
	}
	for _, field := range []string{"version", "listeners", "providers", "evaluation", "entrypoints", "recipes", "global"} {
		if _, ok := document.Properties[field]; !ok {
			t.Errorf("root schema is missing %q", field)
		}
	}
	if _, ok := document.Properties["routing"]; ok {
		t.Error("root schema still publishes the removed routing block")
	}
	if _, ok := document.Properties["setup"]; ok {
		t.Error("steady-state Router schema must not publish transient Dashboard setup state")
	}
	if document.Extension.ContractVersion != ContractVersion {
		t.Fatalf("contract version = %q", document.Extension.ContractVersion)
	}
	if got, want := len(document.Extension.Signals), len(routerconfig.SignalCatalog()); got != want {
		t.Errorf("signal surfaces = %d, want %d", got, want)
	}
	if got, want := len(document.Extension.Algorithms), len(routerconfig.DecisionAlgorithmCatalog()); got != want {
		t.Errorf("algorithm surfaces = %d, want %d", got, want)
	}
	if got, want := len(document.Extension.Plugins), len(routerconfig.DecisionPluginCatalog()); got != want {
		t.Errorf("plugin surfaces = %d, want %d", got, want)
	}
	if got, want := len(document.Extension.ProjectionInputTypes), len(routerconfig.SupportedProjectionInputTypes()); got != want {
		t.Errorf("projection input types = %d, want %d", got, want)
	}
	if got, want := len(document.Extension.Projections), len(routerconfig.ProjectionCatalog()); got != want {
		t.Errorf("projection surfaces = %d, want %d", got, want)
	}
	if len(document.Extension.GlobalSections) == 0 {
		t.Fatal("global section catalog is empty")
	}
	globalPaths := map[string]bool{}
	for _, surface := range document.Extension.GlobalSections {
		if surface.Key == "" || surface.Layer == "" || surface.DisplayName == "" || len(surface.Path) == 0 {
			t.Errorf("incomplete global section surface: %#v", surface)
		}
		path := strings.Join(surface.Path, ".")
		if globalPaths[path] {
			t.Errorf("duplicate global section path: %s", path)
		}
		globalPaths[path] = true
	}
	for _, path := range []string{
		"router",
		"services.management_api",
		"services.startup_status",
		"model_catalog.admission",
		"plugins",
	} {
		if !globalPaths[path] {
			t.Errorf("global section catalog is missing %q", path)
		}
	}
	if globalPaths["model_catalog.modules"] {
		t.Error("global section catalog still has model_catalog.modules")
	}
	for _, surface := range document.Extension.Signals {
		if surface.Type == "" || surface.Collection == "" || surface.SchemaRef == "" {
			t.Errorf("incomplete signal surface: %#v", surface)
		}
	}
	for _, surface := range document.Extension.Plugins {
		if surface.Type == "" || surface.SchemaRef == "" {
			t.Errorf("incomplete plugin surface: %#v", surface)
		}
	}
}

func TestSchemaMapsCustomScalarTypesToTheirPublicYAMLShape(t *testing.T) {
	type scalarBranch struct {
		Type    string      `json:"type"`
		Const   interface{} `json:"const"`
		Minimum json.Number `json:"minimum"`
	}
	var document struct {
		Definitions map[string]struct {
			Properties map[string]struct {
				OneOf []scalarBranch `json:"oneOf"`
			} `json:"properties"`
		} `json:"$defs"`
	}
	if err := json.Unmarshal(Document(), &document); err != nil {
		t.Fatal(err)
	}
	budget, ok := document.Definitions["ContextBudgetConfig"]
	if !ok {
		t.Fatal("ContextBudgetConfig schema is missing")
	}
	limit, ok := budget.Properties["max_tokens"]
	if !ok || len(limit.OneOf) != 2 {
		t.Fatalf("CompressionTokenLimit schema = %#v, want integer-or-auto scalar", limit)
	}
	if limit.OneOf[0].Type != "integer" || limit.OneOf[0].Minimum.String() != "0" {
		t.Fatalf("numeric CompressionTokenLimit branch = %#v", limit.OneOf[0])
	}
	if limit.OneOf[1].Type != "string" || limit.OneOf[1].Const != "auto" {
		t.Fatalf("auto CompressionTokenLimit branch = %#v", limit.OneOf[1])
	}
}

func TestSchemaPublishesMemoryPersistenceBounds(t *testing.T) {
	type bound struct {
		Minimum json.Number `json:"minimum"`
		Maximum json.Number `json:"maximum"`
	}
	var document struct {
		Definitions map[string]struct {
			Properties map[string]bound `json:"properties"`
		} `json:"$defs"`
	}
	if err := json.Unmarshal(Document(), &document); err != nil {
		t.Fatal(err)
	}
	persistence, ok := document.Definitions["MemoryPersistenceConfig"]
	if !ok {
		t.Fatal("MemoryPersistenceConfig schema is missing")
	}
	wantMaximum := map[string]string{
		"timeout_seconds":        fmt.Sprint(routerconfig.MaxMemoryPersistenceDurationSeconds),
		"concurrency":            fmt.Sprint(routerconfig.MaxMemoryPersistenceConcurrency),
		"queue":                  fmt.Sprint(routerconfig.MaxMemoryPersistenceQueue),
		"shutdown_grace_seconds": fmt.Sprint(routerconfig.MaxMemoryPersistenceDurationSeconds),
	}
	for field, maximum := range wantMaximum {
		got, ok := persistence.Properties[field]
		if !ok {
			t.Errorf("MemoryPersistenceConfig schema is missing %q", field)
			continue
		}
		if got.Minimum.String() != "0" || got.Maximum.String() != maximum {
			t.Errorf("MemoryPersistenceConfig.%s bounds = [%s, %s], want [0, %s]", field, got.Minimum, got.Maximum, maximum)
		}
	}
}

// The last_tool_call source fields are published, so editors and validators that
// read the schema accept a conversation source that uses them.
func TestSchemaPublishesLastToolCallSourceFields(t *testing.T) {
	var document struct {
		Defs map[string]struct {
			Properties map[string]json.RawMessage `json:"properties"`
		} `json:"$defs"`
	}
	if err := json.Unmarshal(Document(), &document); err != nil {
		t.Fatal(err)
	}
	for def, fields := range map[string][]string{
		"ConversationSource": {"type", "role", "tools", "calls", "match"},
		"ToolCallMatch":      {"tools", "argument", "pattern"},
	} {
		for _, field := range fields {
			if _, ok := document.Defs[def].Properties[field]; !ok {
				t.Errorf("schema %s is missing %q", def, field)
			}
		}
	}
}

func TestModelBindingSchemaPublishesOnlyTheDeploymentField(t *testing.T) {
	// The runtime binding has one field (config.ModelBinding.Deployment), and
	// its UnmarshalYAML refuses any other. The schema must publish the same
	// surface: a deployment name, or an object naming it.
	var document any
	if err := json.Unmarshal(Document(), &document); err != nil {
		t.Fatal(err)
	}
	removed := []string{"head", "operating_point", "contract", "adapter", "mapping_path", "pair_scorer"}
	var bindings []map[string]any
	collectBindingObjects(document, &bindings)
	if len(bindings) == 0 {
		t.Fatal("generated schema publishes no binding object")
	}
	for _, object := range bindings {
		properties, _ := object["properties"].(map[string]any)
		if len(properties) != 1 {
			t.Errorf("binding schema publishes %d properties, want only deployment: %v", len(properties), properties)
		}
		if _, ok := properties["deployment"]; !ok {
			t.Error("binding schema does not publish deployment")
		}
		for _, field := range removed {
			if _, ok := properties[field]; ok {
				t.Errorf("binding schema still publishes removed field %q", field)
			}
		}
	}
}

func collectBindingObjects(node any, found *[]map[string]any) {
	switch value := node.(type) {
	case map[string]any:
		if branches, ok := value["oneOf"].([]any); ok && len(branches) == 2 {
			if object, ok := branches[1].(map[string]any); ok {
				if required, ok := object["required"].([]any); ok && len(required) == 1 && required[0] == "deployment" {
					*found = append(*found, object)
				}
			}
		}
		for _, child := range value {
			collectBindingObjects(child, found)
		}
	case []any:
		for _, child := range value {
			collectBindingObjects(child, found)
		}
	}
}

func TestSchemaPublishesShadowCacheConfigFields(t *testing.T) {
	var document struct {
		Defs map[string]struct {
			Properties map[string]struct {
				Type string `json:"type"`
				Ref  string `json:"$ref"`
			} `json:"properties"`
		} `json:"$defs"`
	}
	if err := json.Unmarshal(Document(), &document); err != nil {
		t.Fatal(err)
	}
	store, ok := document.Defs["ResponseCacheStoreConfig"]
	if !ok {
		t.Fatal("ResponseCacheStoreConfig schema is missing")
	}
	shadowRef, ok := store.Properties["shadow_cache"]
	if !ok || shadowRef.Ref != "#/$defs/ShadowCacheConfig" {
		t.Fatalf("ResponseCacheStoreConfig.shadow_cache = %#v, want $ref #/$defs/ShadowCacheConfig", shadowRef)
	}
	shadowDef, ok := document.Defs["ShadowCacheConfig"]
	if !ok {
		t.Fatal("ShadowCacheConfig schema is missing")
	}
	wantFields := map[string]string{
		"prefix_cap":              "integer",
		"window_size":             "integer",
		"sample_k":                "integer",
		"eval_interval":           "integer",
		"margin_p_mult":           "number",
		"default_p_per_1k":        "number",
		"default_r":               "number",
		"auto_calibrate_pr":       "boolean",
		"require_recent_non_harm": "boolean",
	}
	for field, wantType := range wantFields {
		got, ok := shadowDef.Properties[field]
		if !ok {
			t.Errorf("ShadowCacheConfig schema is missing %q", field)
			continue
		}
		if got.Type != wantType {
			t.Errorf("ShadowCacheConfig.%s type = %q, want %q", field, got.Type, wantType)
		}
	}
}
