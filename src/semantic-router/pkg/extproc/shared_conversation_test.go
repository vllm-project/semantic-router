//go:build !windows

package extproc

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"testing"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/sjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/contextcompression"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// Every projection has tests that make it act, and all of them come through here:
// so each is held to leave the request that it was given alone.
func init() {
	projectionGuard = func(given llmprotocol.Request) func() {
		before := given.Clone()
		return func() {
			if !reflect.DeepEqual(*before, given) {
				panic("a projection wrote into the request that it was given")
			}
		}
	}
}

// sharedConversationConfig sends every request to one model, with another to
// fall back to, through the plugins of its decision.
const sharedConversationConfig = `
version: v0.5
listeners: [{name: public, address: 127.0.0.1, port: 8899}]
providers:
  defaults: {model: claude}
  models:
MODELS
entrypoints: [{model_names: [vllm-sr/auto], recipe: default, default: true}]
recipes:
  - name: default
    fallback: {enabled: true, max_attempts: 2}
    signals:
      keywords:
        - {name: words, operator: OR, method: regex, keywords: ["the"]}
    decisions:
      - name: all
        priority: 1
        rules: {operator: AND, conditions: []}
        modelRefs: [FIRST, SECOND]
        plugins:
PLUGINS
global:
  router:
    allow_lossy_translation: [tools.defer_loading, tools.custom.format, tool_result.is_error, "messages[].role", content.file, reasoning.signature, tools.web_search]
  services:
    router_replay: {store_backend: memory}
`

// Two sets, since what a tools policy strips leaves the others nothing to do.
var sharedConversationPlugins = map[string]string{
	"edits": `
          - {type: router_replay, configuration: {enabled: true}}
          - {type: request_params, configuration: {max_tokens_limit: 4096}}
          - {type: header_mutation, configuration: {add: [{name: x-seen, value: "yes"}]}}
          - {type: prompt_cache, configuration: {enabled: true, targets: [instructions]}}
          - {type: response_cache, configuration: {enabled: true, mode: exact, scope: global}}
          - {type: system_prompt, configuration: {enabled: true, mode: insert, system_prompt: "ANSWER IN ONE LINE"}}
          - {type: tools, configuration: {enabled: true, policy: {mode: filtered, block_tools: [Edit, edit, view, write_stdin, read_file]}}}
          - type: masking
            configuration:
              enabled: true
              rules: [{type: keyword, name: words}]
              placeholders: {words: "[MASKED_{index}]"}
          - type: context
            configuration:
              enabled: true
              sources:
                - type: rag
                  backend: external_api
                  on_failure: block
                  match: {recall: {method: embedding, top_k: 3}}
                  backend_config: {endpoint: "RETRIEVAL", request_format: custom, request_template: '{"query":"{{.Query}}"}'}
              compress:
                mode: always
                match: {recall: {method: bm25, top_k: 3}}
                targets:
                  tool_outputs: {mode: extractive, min_tokens: 16, target_tokens: 8}
              injection: {mode: system_prompt}
`,
	"strips": `
          - {type: router_replay, configuration: {enabled: true}}
          - {type: system_prompt, configuration: {enabled: true, mode: replace, system_prompt: "ANSWER IN ONE LINE"}}
          - {type: tools, configuration: {enabled: true, policy: {mode: none, strip_tool_history: true}}}
`,
}

// A Messages client may set a cache boundary on a tool call. A Chat backend that reads
// such boundaries has no place for this one. No recording has it.
const cachedToolCall = `{"max_tokens":1000,"tools":[{"name":"list","input_schema":{"type":"object"}}],"messages":[
{"role":"user","content":"List the files."},
{"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"list","input":{},"cache_control":{"type":"ephemeral"}}]},
{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"a.txt"}]}]}`

// The conversation that a client sent is shared: the kept history gives every
// reader the same values, a fallback goes out from what the first model got, and
// what is kept as raw JSON is a part of the client's body. So nobody may write
// into what it was given. Every recorded request goes to a backend of each kind
// here, through every plugin, and to another backend after a failure. What was
// shared has to be as it was, to the byte. A new plugin belongs in here.
func TestNobodyWritesIntoTheClientsConversation(t *testing.T) {
	retrieval := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]string{"content": "RETRIEVED: the office opens on Monday."})
	}))
	t.Cleanup(retrieval.Close)
	recordings := loadHarnessRecordings(t)
	for name, plugins := range sharedConversationPlugins {
		for index, backend := range matrixBackends {
			t.Run(name+"/"+backend.model, func(t *testing.T) {
				document := strings.NewReplacer(
					"MODELS\n", sharedConversationModels(), "PLUGINS\n", strings.Replace(strings.TrimPrefix(plugins, "\n"), "RETRIEVAL", retrieval.URL, 1),
					"FIRST", modelReference(backend), "SECOND", modelReference(matrixBackends[(index+1)%len(matrixBackends)]),
				).Replace(sharedConversationConfig)
				cfg, err := config.ParseYAMLBytes([]byte(document))
				require.NoError(t, err)
				router := newParityRouter(t, cfg)
				router.Embeddings = ragBlockEmbeddings()
				useMaskingDetector(t, &stubPIIDetector{found: map[string][]string{"words": {"the"}}})
				fallbacks := 0
				router.fallbackCaller = func(context.Context, string, []byte, map[string]string) ([]byte, int, error) {
					fallbacks++
					return nil, http.StatusServiceUnavailable, errors.New("away as well")
				}
				var sent bytes.Buffer
				compressed := 0
				for _, recording := range recordings {
					for _, call := range recording.Requests {
						body, ctx := requireNothingWritten(t, router, recording.endpoint(), call.Body)
						sent.Write(body)
						if ctx.ContextCompressionApplied {
							compressed++
						}
					}
				}
				for model, params := range router.Config.ModelConfig {
					params.CacheDirectives = true
					router.Config.ModelConfig[model] = params
				}
				requireNothingWritten(t, router, "/v1/messages", []byte(cachedToolCall))
				require.NotZero(t, fallbacks)
				// What the plugins do has to be in what was sent, or they never ran.
				does := []string{"ANSWER IN ONE LINE", "RETRIEVED: ", "[MASKED_0]"}
				if name == "strips" {
					does = does[:1]
					require.False(t, bytes.Contains(sent.Bytes(), []byte(`"tools":`)), "tools were sent")
				} else {
					require.NotZero(t, compressed)
				}
				for _, text := range does {
					require.True(t, bytes.Contains(sent.Bytes(), []byte(text)), "nothing was sent with %q", text)
				}
			})
		}
	}
}

func sharedConversationModels() string {
	var models strings.Builder
	for _, backend := range matrixBackends {
		fmt.Fprintf(&models, "    - {name: %s, %s, context_window_size: 200000, backend_refs: [{name: %s, endpoint: \"127.0.0.1:1\", protocol: http, provider: %s}]}\n",
			backend.model, backend.settings, backend.model, backend.provider)
	}
	return models.String()
}

func modelReference(backend matrixBackend) string {
	if backend.paced {
		return "{model: " + backend.model + ", use_reasoning: true, reasoning_effort: low}"
	}
	return "{model: " + backend.model + "}"
}

// requireNothingWritten routes a request, lets its backend fail, and compares
// all that it shares. It returns the body for the backend and the request's
// context.
func requireNothingWritten(t *testing.T, router *OpenAIRouter, path string, recorded []byte) ([]byte, *RequestContext) {
	t.Helper()
	body, err := sjson.SetBytes(slices.Clone(recorded), "model", "vllm-sr/auto")
	require.NoError(t, err)
	asSent := bytes.Clone(body)

	// The same request once more, as far as its conversation is kept.
	other := &RequestContext{Headers: map[string]string{}, TraceContext: t.Context()}
	_, err = router.handleRequestHeaders(newRequestHeaders("POST", path), other)
	require.NoError(t, err)
	decoded, refused := router.prepareProtocolRequest(bytes.Clone(body), other)
	require.Nil(t, refused)
	asKept := contextcompression.CaptureHistory(decoded).Conversation()

	ctx := &RequestContext{Headers: map[string]string{}, TraceContext: t.Context()}
	_, err = router.handleRequestHeaders(newRequestHeaders("POST", path), ctx)
	require.NoError(t, err)
	response, err := router.handleRequestBody(&ext_proc.ProcessingRequest_RequestBody{
		RequestBody: &ext_proc.HttpBody{Body: body, EndOfStream: true},
	}, ctx)
	require.NoError(t, err)
	require.Nil(t, response.GetImmediateResponse(), "%s", response.GetImmediateResponse().GetBody())
	dispatched := response.GetRequestBody().GetResponse().GetBodyMutation().GetBody()
	require.Equal(t, asKept, ctx.OriginalContextHistory.Conversation(), "the kept conversation after the dispatch")

	forFallback := ctx.FallbackRequest.Clone()
	_, err = router.handleResponseHeaders(&ext_proc.ProcessingRequest_ResponseHeaders{
		ResponseHeaders: &ext_proc.HttpHeaders{Headers: &core.HeaderMap{Headers: []*core.HeaderValue{{Key: ":status", Value: "503"}}}},
	}, ctx)
	require.NoError(t, err)
	require.Equal(t, forFallback, ctx.FallbackRequest, "the request of a fallback after it")
	require.Equal(t, asKept, ctx.OriginalContextHistory.Conversation(), "the kept conversation after the fallback")
	require.Equal(t, string(asSent), string(body), "the body that the client sent")
	return dispatched, ctx
}
