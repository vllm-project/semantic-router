package extproc

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

// Cache markers belong to Anthropic's API. A Chat backend gets those of the
// client, whichever API it speaks, only when it is known to read them, and the
// prompt and the tools either way.
func TestCacheMarkersReachOnlyChatBackendsThatReadThem(t *testing.T) {
	h := newServedModelHarness(t, func(document string) string {
		_, port, _ := strings.Cut(document, "127.0.0.1:")
		port, _, _ = strings.Cut(port, ",")
		return strings.ReplaceAll(`
version: v0.5
listeners:
  - {name: http-8899, address: 0.0.0.0, port: 8899, timeout: 30s}
providers:
  models:
    - {name: openai, backend_refs: [{provider: openai, endpoint: "BACKEND", protocol: http}]}
    - {name: openrouter, backend_refs: [{provider: openrouter, endpoint: "BACKEND", protocol: http}]}
    - {name: claude-on-a-gateway, backend_refs: [{provider: openai-compatible, endpoint: "BACKEND", protocol: http}]}
entrypoints:
  - {model_names: [vllm-sr/auto], recipe: default, default: true}
recipes:
  - name: default
global:
  services:
    router_replay: {store_backend: memory}
  plugins:
    - type: router_replay
      configuration: {enabled: true}
`, "BACKEND", "127.0.0.1:"+strings.Trim(port, `"' `))
	})
	const mark = `"cache_control":{"type":"ephemeral"}`
	messages := `{"model":"MODEL","max_tokens":50,"system":[{"type":"text","text":"Be brief.",` + mark + `}],
		"tools":[{"name":"run","input_schema":{"type":"object"},` + mark + `}],
		"messages":[{"role":"user","content":[{"type":"text","text":"Hello.",` + mark + `}]}]}`
	chat := `{"model":"MODEL","messages":[{"role":"system","content":[{"type":"text","text":"Be brief.",` + mark + `}]},
		{"role":"user","content":[{"type":"text","text":"Hello.",` + mark + `}]}],
		"tools":[{"type":"function","function":{"name":"run","parameters":{"type":"object"}},` + mark + `}]}`
	for path, body := range map[string]string{"/v1/messages": messages, "/v1/chat/completions": chat} {
		for model, reads := range map[string]bool{"openai": false, "openrouter": true, "claude-on-a-gateway": true} {
			t.Run(model+path, func(t *testing.T) {
				call := h.exchange(t, path, strings.Replace(body, "MODEL", model, 1))
				require.Equal(t, 200, call.status, string(call.body))
				require.Len(t, call.bodies, 1)
				sent, err := json.Marshal(call.bodies[0])
				require.NoError(t, err)
				for _, kept := range []string{"Be brief.", "Hello.", `"name":"run"`} {
					require.Contains(t, string(sent), kept)
				}
				warned := strings.Contains(call.header.Get("x-vsr-warnings"), `field="cache_control"`)
				if reads {
					require.Equal(t, 3, strings.Count(string(sent), mark))
					require.False(t, warned)
				} else {
					require.NotContains(t, string(sent), "cache_control")
					require.True(t, warned, "the loss is reported")
				}
			})
		}
	}
}
