package config

import (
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
