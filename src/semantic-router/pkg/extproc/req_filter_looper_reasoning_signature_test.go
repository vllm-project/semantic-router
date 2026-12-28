package extproc

import (
	"encoding/json"
	"fmt"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
)

var signedThinkingLooperDecisions = []struct{ name, decision string }{
	{"fusion", `
      modelRefs: [{model: model-a}, {model: model-b}]
      algorithm:
        type: fusion
        fusion: {model: model-a, analysis_models: [model-a, model-b]}`},
	{"remom", `
      modelRefs: [{model: model-a}, {model: model-b}]
      algorithm:
        type: remom
        remom:
          breadth_schedule: [2]
          synthesis_model: model-b`},
}

const looperSignatureDropped = `protocol;action=dropped;reason="Looper calls cannot carry reasoning; the thinking text and its signature are left out";field="reasoning.signature"`

// signedThinkingLooperRequests are Messages histories holding thinking an
// Anthropic backend signed, each with text its last turn sends.
var signedThinkingLooperRequests = []struct{ name, body, last string }{
	{"text", fmt.Sprintf(thinkingHistory, strconv.Quote("EqQBCkYIBxgCKkBexample")), "And 3+3?"},
	{"streamed", strings.Replace(fmt.Sprintf(thinkingHistory, strconv.Quote("EqQBCkYIBxgCKkBexample")),
		`"max_tokens":64,`, `"max_tokens":64,"stream":true,`, 1), "And 3+3?"},
	{"tool_result", `{"model":"vllm-sr/auto","max_tokens":256,"messages":[
		{"role":"user","content":"What is the weather in Paris?"},
		{"role":"assistant","content":[
			{"type":"thinking","thinking":"Look it up.","signature":"EqQBCkYIBxgCKkBexample"},
			{"type":"tool_use","id":"toolu_1","name":"lookup","input":{"city":"Paris"}}]},
		{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"18C and sunny"}]}],
		"tools":[{"name":"lookup","input_schema":{"type":"object","properties":{"city":{"type":"string"}}}}]}`, "18C and sunny"},
}

// newSignedThinkingLooperHarness serves Messages clients a Looper decision
// with the given allow_lossy_translation list.
func newSignedThinkingLooperHarness(t *testing.T, decision, lossy string) *looperHarness {
	t.Helper()
	backend := &looperBackend{}
	server := httptest.NewServer(backend)
	t.Cleanup(server.Close)
	configYAML := strings.NewReplacer(
		"BACKEND", strings.TrimPrefix(server.URL, "http://"),
		"DECISION", "  "+strings.ReplaceAll(strings.TrimPrefix(decision, "\n"), "\n", "\n  ")+"\n",
		"global:\n", "global:\n  router:\n    allow_lossy_translation: "+lossy+"\n",
	).Replace(looperEquivalenceConfig)
	cfg, err := config.ParseYAMLBytes([]byte(configYAML))
	require.NoError(t, err)
	router := newLooperRouter(t, cfg)
	return &looperHarness{router: router, backend: backend, set: router.upstreamSet(), path: "/v1/messages"}
}

// A Messages client sends back the thinking an Anthropic backend signed.
// Once the operator accepts the loss, a Looper decision answers it. No model
// receives the signature or the thinking text, and x-vsr-warnings reports
// both as dropped.
func TestLooperAnswersSignedThinkingHistoryWhenTheLossIsAccepted(t *testing.T) {
	for _, request := range signedThinkingLooperRequests {
		for _, d := range signedThinkingLooperDecisions {
			for adapter, engine := range looperAdapters {
				t.Run(request.name+"/"+d.name+"/"+adapter, func(t *testing.T) {
					harness := newSignedThinkingLooperHarness(t, d.decision, "[reasoning.signature]")
					record := harness.serve(t, engine(harness.router), request.body)

					require.Equal(t, 200, record.Response.Status, "body: %s", record.Response.Body)
					require.NotEmpty(t, record.Calls, "no model was called")
					for _, call := range record.Calls {
						require.NotContains(t, string(call.Body), "simple arithmetic")
						require.NotContains(t, string(call.Body), "Look it up.")
						require.NotContains(t, string(call.Body), "EqQBCkYIBxgCKkBexample")
						require.NotContains(t, string(call.Body), "signature")
						require.Contains(t, string(call.Body), request.last)
					}
					warnings := strings.Split(record.Response.Header[headers.VSRWarnings], ", ")
					require.Contains(t, warnings, looperSignatureDropped)
					require.NotContains(t, warnings, signatureApproximated)
				})
			}
		}
	}
}

// Without the opt-in the conversation is refused before any model is called,
// with the client's own field and the setting that accepts the loss.
func TestLooperRefusalOfSignedThinkingNamesTheClientField(t *testing.T) {
	for _, request := range signedThinkingLooperRequests {
		for _, d := range signedThinkingLooperDecisions {
			for adapter, engine := range looperAdapters {
				t.Run(request.name+"/"+d.name+"/"+adapter, func(t *testing.T) {
					harness := newSignedThinkingLooperHarness(t, d.decision, "[]")
					record := harness.serve(t, engine(harness.router), request.body)

					require.Equal(t, 400, record.Response.Status, "body: %s", record.Response.Body)
					require.Empty(t, record.Calls, "a refused conversation must not reach a model")
					var refusal struct {
						Type  string `json:"type"`
						Error struct {
							Type    string `json:"type"`
							Message string `json:"message"`
						} `json:"error"`
					}
					require.NoError(t, json.Unmarshal(record.Response.Body, &refusal), "body: %s", record.Response.Body)
					require.Equal(t, "error", refusal.Type)
					require.Equal(t, "invalid_request_error", refusal.Error.Type)
					require.True(t, strings.HasPrefix(refusal.Error.Message,
						"messages[1].content[0].signature: the selected model cannot accept signed thinking"), refusal.Error.Message)
					require.Contains(t, refusal.Error.Message, "reasoning.signature in global.router.allow_lossy_translation")
				})
			}
		}
	}
}
