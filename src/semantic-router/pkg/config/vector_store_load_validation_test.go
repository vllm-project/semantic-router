package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// Find: global.stores.vector_store selects a backend, its connection settings
// and the file formats ingestion reads. VectorStoreConfig.Validate spells out
// those checks, and the Router refuses the configuration at startup with them
// (cmd/runtime_bootstrap.go, pkg/routerruntime). A configuration the Router
// will not start with must not load, and `vllm-sr config validate` and the
// Dashboard's validate endpoint must not report it as valid.

const findVectorStoreBaseConfig = `
version: v0.5
listeners:
  - name: public
    address: 0.0.0.0
    port: 8801
providers:
  defaults:
    model: test-model
  models:
    - name: test-model
      reasoning:
        family: qwen3
      provider_model_id: test-model
      backend_refs:
        - name: endpoint1
          provider: vllm
          endpoint: 127.0.0.1:8000
          protocol: http
          weight: 1
global:
  stores:
    vector_store:
      enabled: true
      %s
recipes:
  - name: default
    signals:
      domains:
        - name: business
          description: Business and management related queries
    decisions:
      - name: default-business
        description: Route business requests to the default model
        priority: 1
        rules:
          operator: OR
          conditions:
            - type: domain
              name: business
        modelRefs:
          - model: test-model
            use_reasoning: false
`

func TestFindVectorStoreConfigIsCheckedWhenTheConfigLoads(t *testing.T) {
	for _, test := range []struct {
		name   string
		fields string
		want   string
	}{
		{name: "qdrant without its connection settings", fields: "backend_type: qdrant", want: "vector_store.qdrant configuration is required"},
		{name: "valkey without its connection settings", fields: "backend_type: valkey", want: "vector_store.valkey configuration is required"},
		{name: "llama_stack without its endpoint", fields: "backend_type: llama_stack", want: "vector_store.llama_stack configuration is required"},
		{name: "milvus without its connection settings", fields: "backend_type: milvus", want: "vector_store.milvus configuration is required"},
		{name: "no backend", fields: "file_storage_dir: /tmp/vsr", want: "vector_store.backend_type is required"},
		{name: "an unknown backend", fields: "backend_type: chroma", want: "vector_store.backend_type must be"},
		{
			name:   "a file format ingestion cannot read",
			fields: "backend_type: memory\n      supported_formats: [.pdf]",
			want:   "vector_store.supported_formats must contain only",
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			data := []byte(strings.Replace(findVectorStoreBaseConfig, "%s", test.fields, 1))
			_, err := ParseYAMLBytesWithoutEnvExpansion(data)
			if err == nil || !strings.Contains(err.Error(), test.want) {
				t.Fatalf("load error = %v, want error containing %q", err, test.want)
			}
		})
	}
}

func TestFindValidVectorStoreConfigLoads(t *testing.T) {
	data := []byte(strings.Replace(findVectorStoreBaseConfig, "%s", "backend_type: memory", 1))
	cfg, err := ParseYAMLBytesWithoutEnvExpansion(data)
	if err != nil {
		t.Fatalf("valid vector store failed to load: %v", err)
	}
	if cfg.VectorStore == nil || !cfg.VectorStore.Enabled || cfg.VectorStore.BackendType != "memory" {
		t.Fatalf("vector store was not loaded: %+v", cfg.VectorStore)
	}
}

func TestVectorStoreBackendEnvironmentPreflight(t *testing.T) {
	t.Setenv("VSR_VECTOR_BACKEND_TEST", "chroma")
	for _, test := range []struct{ name, fields, want string }{
		{"default", "backend_type: ${VSR_VECTOR_BACKEND_TEST:-memory}", ""},
		{"unresolved", "backend_type: ${VSR_VECTOR_BACKEND_TEST}", ""},
		{"metadata", "backend_type: ${VSR_VECTOR_BACKEND_TEST}\n      metadata_store: typo", "vector_store.metadata_store must be"},
		{"formats", "backend_type: ${VSR_VECTOR_BACKEND_TEST}\n      supported_formats: [.pdf]", "vector_store.supported_formats must contain only"},
		{"concrete typo", "backend_type: chroma", "vector_store.backend_type must be"},
		{"concrete missing config", "backend_type: qdrant", "vector_store.qdrant configuration is required"},
	} {
		t.Run(test.name, func(t *testing.T) {
			data := []byte(strings.Replace(findVectorStoreBaseConfig, "%s", test.fields, 1))
			cfg, err := ParseYAMLBytesWithoutEnvExpansion(data)
			if test.want != "" {
				if err == nil || !strings.Contains(err.Error(), test.want) {
					t.Fatalf("load error = %v, want %q", err, test.want)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if cfg.VectorStore.BackendType != strings.TrimPrefix(test.fields, "backend_type: ") {
				t.Fatalf("preflight expanded backend: %q", cfg.VectorStore.BackendType)
			}
		})
	}
}

func TestVectorStoreBackendEnvironmentStartup(t *testing.T) {
	const variable = "VSR_VECTOR_BACKEND_TEST"
	t.Setenv(variable, "")
	for _, test := range []struct{ name, env, want string }{
		{"valid default", "", ""},
		{"invalid expanded", "chroma", "vector_store.backend_type must be"},
		{"reference-shaped expanded value", "${OTHER_BACKEND}", "vector_store.backend_type must be"},
		{"concrete backend requires settings", "qdrant", "vector_store.qdrant configuration is required"},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Setenv(variable, test.env)
			if test.env == "" {
				if err := os.Unsetenv(variable); err != nil {
					t.Fatal(err)
				}
			}
			data := []byte(strings.Replace(findVectorStoreBaseConfig, "%s", "backend_type: ${VSR_VECTOR_BACKEND_TEST:-memory}", 1))
			path := filepath.Join(t.TempDir(), "config.yaml")
			if err := os.WriteFile(path, data, 0o600); err != nil {
				t.Fatal(err)
			}
			cfg, err := Parse(path)
			if test.want != "" {
				if err == nil || !strings.Contains(err.Error(), test.want) {
					t.Fatalf("load error = %v, want %q", err, test.want)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if cfg.VectorStore.BackendType != "memory" {
				t.Fatalf("backend = %q, want memory", cfg.VectorStore.BackendType)
			}
		})
	}
}

func TestVectorStoreMetadataEnvironmentPreflight(t *testing.T) {
	t.Setenv("VSR_VECTOR_METADATA_TEST", "invalid")
	const ref = "metadata_store: ${VSR_VECTOR_METADATA_TEST:-memory}"
	for _, test := range []struct{ name, fields, want string }{
		{"default", "backend_type: memory\n      " + ref, ""},
		{"unresolved", "backend_type: memory\n      metadata_store: ${VSR_VECTOR_METADATA_TEST}", ""},
		{"both deferred", "backend_type: ${VSR_VECTOR_BACKEND_TEST:-memory}\n      " + ref, ""},
		{"concrete backend typo", "backend_type: typo\n      " + ref, "vector_store.backend_type must be"},
		{"concrete backend config", "backend_type: qdrant\n      " + ref, "vector_store.qdrant configuration is required"},
		{"concrete format", "backend_type: memory\n      " + ref + "\n      supported_formats: [.pdf]", "vector_store.supported_formats must contain only"},
		{"concrete metadata typo", "backend_type: memory\n      metadata_store: typo", "vector_store.metadata_store must be"},
		{"concrete metadata config", "backend_type: ${VSR_VECTOR_BACKEND_TEST:-memory}\n      metadata_store: postgres", "vector_store.metadata_postgres is required"},
	} {
		t.Run(test.name, func(t *testing.T) {
			data := []byte(strings.Replace(findVectorStoreBaseConfig, "%s", test.fields, 1))
			cfg, err := ParseYAMLBytesWithoutEnvExpansion(data)
			if test.want != "" {
				if err == nil || !strings.Contains(err.Error(), test.want) {
					t.Fatalf("load error = %v, want %q", err, test.want)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			want := "${VSR_VECTOR_METADATA_TEST:-memory}"
			if test.name == "unresolved" {
				want = "${VSR_VECTOR_METADATA_TEST}"
			}
			if cfg.VectorStore.MetadataStore != want {
				t.Fatalf("preflight expanded metadata store: %q, want %q", cfg.VectorStore.MetadataStore, want)
			}
		})
	}
}

func TestVectorStoreMetadataEnvironmentStartup(t *testing.T) {
	const variable = "VSR_VECTOR_METADATA_TEST"
	t.Setenv(variable, "")
	for _, test := range []struct{ name, env, fields, want string }{
		{"valid default", "", "", ""},
		{"invalid expanded", "invalid", "", "vector_store.metadata_store must be"},
		{"reference-shaped expanded value", "${OTHER_METADATA}", "", "vector_store.metadata_store must be"},
		{"postgres requires settings", "postgres", "", "vector_store.metadata_postgres is required"},
		{"postgres with settings", "postgres", "\n      metadata_postgres: {}", ""},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Setenv(variable, test.env)
			if test.env == "" {
				if err := os.Unsetenv(variable); err != nil {
					t.Fatal(err)
				}
			}
			data := []byte(strings.Replace(findVectorStoreBaseConfig, "%s", "backend_type: memory\n      metadata_store: ${VSR_VECTOR_METADATA_TEST:-memory}"+test.fields, 1))
			path := filepath.Join(t.TempDir(), "config.yaml")
			if err := os.WriteFile(path, data, 0o600); err != nil {
				t.Fatal(err)
			}
			cfg, err := Parse(path)
			if test.want != "" {
				if err == nil || !strings.Contains(err.Error(), test.want) {
					t.Fatalf("load error = %v, want %q", err, test.want)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			want := test.env
			if want == "" {
				want = "memory"
			}
			if cfg.VectorStore.MetadataStore != want {
				t.Fatalf("metadata store = %q, want %q", cfg.VectorStore.MetadataStore, want)
			}
		})
	}
}

func TestVectorStoreFieldEnvironmentPreflight(t *testing.T) {
	t.Setenv("VSR_FMT_TEST", ".pdf")
	t.Setenv("VSR_SEARCH_TEST", "invalid")
	const formats = "backend_type: memory\n      supported_formats: ['${VSR_FMT_TEST:-.md}', '.txt']"
	const search = "backend_type: llama_stack\n      llama_stack:\n        endpoint: http://127.0.0.1:8321\n        search_type: '${VSR_SEARCH_TEST:-vector}'"
	for _, tt := range []struct{ name, fields, wantError, wantRef string }{
		{"formats", formats, "", "${VSR_FMT_TEST:-.md}"},
		{"format sibling", strings.Replace(formats, ".txt", ".pdf", 1), "got '.pdf'", ""},
		{"search", search, "", "${VSR_SEARCH_TEST:-vector}"},
		{"missing endpoint", strings.Replace(search, "        endpoint: http://127.0.0.1:8321\n", "", 1), "vector_store.llama_stack.endpoint is required", ""},
		{"invalid concrete search", strings.Replace(search, "${VSR_SEARCH_TEST:-vector}", "invalid", 1), "vector_store.llama_stack.search_type must be", ""},
	} {
		t.Run(tt.name, func(t *testing.T) {
			cfg, err := ParseYAMLBytesWithoutEnvExpansion([]byte(strings.Replace(findVectorStoreBaseConfig, "%s", tt.fields, 1)))
			if tt.wantError != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantError) {
					t.Fatalf("load error = %v, want %q", err, tt.wantError)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			got := ""
			if tt.name == "formats" {
				got = cfg.VectorStore.SupportedFormats[0]
			} else {
				got = cfg.VectorStore.LlamaStack.SearchType
			}
			if got != tt.wantRef {
				t.Fatalf("preflight value = %q, want %q", got, tt.wantRef)
			}
		})
	}
}

func TestVectorStoreFieldEnvironmentStartup(t *testing.T) {
	for _, tt := range []struct{ name, variable, fields, wantDefault, wantError string }{
		{"formats", "VSR_FMT_TEST", "backend_type: memory\n      supported_formats: ['${VSR_FMT_TEST:-.md}', '.txt']", ".md", "vector_store.supported_formats must contain only"},
		{"search", "VSR_SEARCH_TEST", "backend_type: llama_stack\n      llama_stack:\n        endpoint: http://127.0.0.1:8321\n        search_type: '${VSR_SEARCH_TEST:-vector}'", "vector", "vector_store.llama_stack.search_type must be"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv(tt.variable, "")
			if err := os.Unsetenv(tt.variable); err != nil {
				t.Fatal(err)
			}
			path := filepath.Join(t.TempDir(), "config.yaml")
			if err := os.WriteFile(path, []byte(strings.Replace(findVectorStoreBaseConfig, "%s", tt.fields, 1)), 0o600); err != nil {
				t.Fatal(err)
			}
			cfg, err := Parse(path)
			if err != nil {
				t.Fatal(err)
			}
			got := ""
			if tt.name == "formats" {
				got = cfg.VectorStore.SupportedFormats[0]
			} else {
				got = cfg.VectorStore.LlamaStack.SearchType
			}
			if got != tt.wantDefault {
				t.Fatalf("startup value = %q, want %q", got, tt.wantDefault)
			}
			for _, v := range []string{"invalid", "${OTHER_REFERENCE}"} {
				t.Setenv(tt.variable, v)
				_, err = Parse(path)
				if err == nil || !strings.Contains(err.Error(), tt.wantError) {
					t.Fatalf("startup value %q: error = %v, want %q", v, err, tt.wantError)
				}
			}
		})
	}
}
