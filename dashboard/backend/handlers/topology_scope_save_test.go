package handlers

import (
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func persistedEntrypointDocument(models string) string {
	return `version: v0.5
providers:
  models:
    - name: model-a
      backend_refs:
        - name: local
          provider: vllm
          endpoint: 127.0.0.1:8000
          protocol: http
entrypoints:
  - model_names: [` + models + `]
    recipe: balanced
    default: true
recipes:
  - name: balanced
    decisions: []
`
}

// A save and the preview that follows it read the same document: the preview
// must not answer from the read a page took before the save.
func TestATopologyPreviewSeesTheEntrypointItsSavePublished(t *testing.T) {
	clock := usePersistedConfigClock(t)
	configPath, _ := usePersistedConfigMap(t, persistedEntrypointDocument("public/balanced"), true)

	before := TestQueryRequest{Mode: TestQueryModeDryRun, Model: "public/balanced", Recipe: "balanced"}
	require.Nil(t, validateTopologyScope(before, configPath), "the seeded entrypoint previews")

	after := persistedEntrypointDocument("public/support, public/balanced")
	require.NoError(t, writeConfigAtomically(configPath, []byte(after)))
	clock.Advance(time.Second)

	preview := TestQueryRequest{Mode: TestQueryModeDryRun, Model: "public/support", Recipe: "balanced"}
	require.Nil(t, validateTopologyScope(preview, configPath), "the saved entrypoint previews without waiting out the cache")
}
