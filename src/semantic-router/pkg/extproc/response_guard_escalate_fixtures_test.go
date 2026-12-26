package extproc

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// Fixtures for the escalate rules of a response_guard: a decision whose first
// model is small and whose guard has strong, at ten times the price, go on
// from an answer the decision model finds left open.

const escalateConfig = `
version: v0.5
listeners:
  - {name: http-8899, address: 0.0.0.0, port: 8899, timeout: 30s}
providers:
  defaults: {model: small}
  models:
    - name: small
      provider_model_id: small-1
      api_format: SMALLAPI
      pricing: {currency: USD, prompt_per_1m: 1, completion_per_1m: 5}
      backend_refs: [{name: small, endpoint: BACKEND, protocol: http, provider: SMALLPROVIDER}]
    - name: strong
      provider_model_id: strong-1
      api_format: STRONGAPI
      pricing: {currency: USD, prompt_per_1m: 10, completion_per_1m: 50}
      backend_refs: [{name: strong, endpoint: BACKEND, protocol: http, provider: STRONGPROVIDER}]
    - name: down
      provider_model_id: down-1
      api_format: SMALLAPI
      backend_refs: [{name: down, endpoint: BACKEND, protocol: http, provider: SMALLPROVIDER}]
recipes:
  - name: default
    signals:
      systemone:
        - &reading
          name: left_open
          stage: response
          input: {answer: true}
          question: {type: noul, instructions: "Does the answer leave part of the request undone?"}
        - <<: *reading
          name: finished
          question: {type: noul, instructions: "Does the answer say that all of the work is done?"}
        - <<: *reading
          name: rude
          question: {type: noul, instructions: "Is the answer rude?"}
    decisions:
      - name: build
        modelRefs: [{model: small}, {model: strong}]
        plugins:
          - type: response_guard
            configuration:
              rules:
                - when:
                    operator: AND
                    conditions:
                      - {type: systemone, name: left_open}
                      - operator: NOT
                        conditions: [{type: systemone, name: finished}]
                  action: escalate
                  to: strong
              on_unknown: none
global:
  router:
    learning:
      enabled: true
      adaptation: {enabled: false}
      protection: {enabled: true, scope: conversation, hold_decision_on_tool_turns: true}
  services:
    router_replay: {store_backend: memory}
  plugins:
    - {type: router_replay, configuration: {enabled: true}}
`

const (
	leftOpen = "Half of the migration is in place, the rest is still to do."
	allDone  = "The whole migration is in place and its tests pass."
	// strongThought is reasoning strong signs.
	strongThought = "The first answer skipped the rollback."
	// bothCost is what a call to each model costs: 100 and 10 tokens at
	// small's rates, 200 and 20 at strong's.
	smallCost, strongCost = 0.00015, 0.003
	bothCost              = smallCost + strongCost
)

// modelTurn is one scripted answer of a model: what it says, the command it
// runs, and what it thought before.
type modelTurn struct {
	text, command, thought, refusal string
	stop                            llmprotocol.StopReason
	// status answers with an error, body with these bytes, and after waits
	// first.
	status int
	body   string
	after  time.Duration
	// call numbers the backend's calls, for the ids of the answer.
	call int
}

func signatureOf(thought string) string { return base64.StdEncoding.EncodeToString([]byte(thought)) }

// turnsBackend serves every model in the API it is asked in, each with its
// scripted turns in order; the last one repeats.
type turnsBackend struct {
	servedModelBackend
	t      *testing.T
	turns  map[string][]modelTurn
	asked  []llmprotocol.Request
	served int
}

var turnsBackendFormats = map[string]llmprotocol.WireFormat{
	"/v1/chat/completions": llmprotocol.OpenAIChatV1, "/v1/messages": llmprotocol.AnthropicMessagesV1, "/v1/responses": llmprotocol.OpenAIResponsesV1,
}

func (b *turnsBackend) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	raw, _ := io.ReadAll(r.Body)
	var body map[string]any
	_ = json.Unmarshal(raw, &body)
	format := turnsBackendFormats[r.URL.Path]
	request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(format, raw)
	if err != nil {
		b.t.Errorf("%s cannot read %s: %v", r.URL.Path, raw, err)
	}
	b.mu.Lock()
	b.calls, b.asked = append(b.calls, body), append(b.asked, request)
	turn := modelTurn{text: allDone}
	if script := b.turns[request.Model]; len(script) > 0 {
		if turn = script[0]; len(script) > 1 {
			b.turns[request.Model] = script[1:]
		}
	}
	b.served++
	turn.call = b.served
	b.mu.Unlock()
	select {
	case <-time.After(turn.after):
	case <-r.Context().Done():
		return
	}
	reply, contentType := turn.reply(b.t, format, request.Model, request.Stream, request.StreamOptions)
	w.Header().Set("Content-Type", contentType)
	if turn.status != 0 {
		w.WriteHeader(turn.status)
	}
	_, _ = w.Write(reply)
}

// reply is the turn as model's API gives it, streamed when the call asks for a
// stream.
func (turn modelTurn) reply(t *testing.T, format llmprotocol.WireFormat, model string, stream bool, options llmprotocol.StreamOptions) ([]byte, string) {
	switch {
	case turn.status != 0:
		return extProcTransportErrorFixture(format), "application/json"
	case turn.body != "":
		return []byte(turn.body), "application/json"
	}
	answer := turn.answer(format, model)
	engine := protocolcodec.NewBuiltinEngine()
	if !stream {
		encoded, err := engine.EncodeResponse(format, answer, llmprotocol.Envelope{})
		if err != nil {
			t.Errorf("encode %s's answer: %v", model, err)
		}
		return encoded.Body, "application/json"
	}
	frames, _, err := engine.EncodeResponseStream(format, answer, llmprotocol.StreamContext{
		Context: context.Background(), Source: format, Target: format, Options: options, PublicModel: model, ResponseID: answer.ID,
	})
	if err != nil {
		t.Errorf("encode %s's stream: %v", model, err)
	}
	return frames, "text/event-stream"
}

func (turn modelTurn) answer(format llmprotocol.WireFormat, model string) llmprotocol.Response {
	var contents []llmprotocol.Content
	add := func(content llmprotocol.Content) { contents = append(contents, content) }
	stop := llmprotocol.StopEndTurn
	if turn.thought != "" {
		thought := llmprotocol.Content{Kind: llmprotocol.ContentReasoning, Text: turn.thought, Reasoning: llmprotocol.ReasoningScopeText}
		switch format {
		case llmprotocol.AnthropicMessagesV1:
			thought.Signature = signatureOf(turn.thought)
		case llmprotocol.OpenAIResponsesV1:
			thought.Reasoning = llmprotocol.ReasoningScopeSummary
		}
		add(thought)
	}
	if turn.text != "" {
		add(llmprotocol.Content{Kind: llmprotocol.ContentText, Text: turn.text})
	}
	if turn.refusal != "" {
		add(llmprotocol.Content{Kind: llmprotocol.ContentRefusal, Text: turn.refusal})
	}
	if turn.command != "" {
		stop = llmprotocol.StopToolCall
		arguments, _ := json.Marshal(map[string]string{"command": turn.command})
		add(llmprotocol.Content{Kind: llmprotocol.ContentToolCall, ToolCall: &llmprotocol.ToolCall{
			ID: fmt.Sprintf("call_%s_%d", model, turn.call), Name: "Bash", Arguments: string(arguments),
		}})
	}
	if turn.stop != "" {
		stop = turn.stop
	}
	matched := ""
	if stop == llmprotocol.StopSequence {
		matched = "END"
	}
	response := llmprotocol.Response{
		Generation: 1, ID: fmt.Sprintf("resp_%s_%d", model, turn.call), CreatedAt: time.Unix(1700000000, 0).UTC(), Model: model, StopReason: stop, MatchedStopSequence: matched,
		Usage: umbrellaUsage(100, 10),
	}
	if strings.HasPrefix(model, "strong") {
		response.Usage = umbrellaUsage(200, 20)
	}
	for index, content := range contents {
		response.Output = append(response.Output, llmprotocol.OutputItem{
			ID: fmt.Sprintf("msg_%s_%d_%d", model, turn.call, index), Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{content},
		})
	}
	return response
}

// takeAsked returns the requests the backend got since the last call.
func (b *turnsBackend) takeAsked() []llmprotocol.Request {
	b.mu.Lock()
	defer b.mu.Unlock()
	asked := b.asked
	b.asked = nil
	return asked
}

// answerReader is a decision model that finds an answer left open when it says
// so and rude when it swears, or fails, and keeps the answers it read.
type answerReader struct {
	mu   sync.Mutex
	read []string
	fail bool
}

func (d *answerReader) Decide(_ context.Context, _ string, request modelservice.Request) (modelservice.Response, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	text := request.State + request.Parts["answer"]
	d.read = append(d.read, text)
	if d.fail {
		return modelservice.Response{}, modelservice.ErrUnavailable
	}
	open := strings.Contains(text, "still to do")
	yes := map[string]bool{"left_open": open, "finished": !open, "rude": strings.Contains(text, "damn")}
	answers := map[string]modelservice.Answer{}
	for _, question := range request.Questions {
		answer := modelservice.Answer{Type: "noul", Noul: 0.1, InputCoverage: "complete"}
		for rule, met := range yes {
			if met && question.ID == classification.SystemOneQuestionID(rule) {
				answer.Noul = 0.9
			}
		}
		answers[question.ID] = answer
	}
	return modelservice.Response{Answers: answers}, nil
}

func (d *answerReader) takeRead() []string {
	d.mu.Lock()
	defer d.mu.Unlock()
	read := d.read
	d.read = nil
	return read
}

type escalateHarness struct {
	servedModelHarness
	models *turnsBackend
	reader *answerReader
}

var escalateAPIs = map[llmprotocol.WireFormat]struct{ api, provider, path string }{
	llmprotocol.OpenAIChatV1:        {"openai", "vllm", "/v1/chat/completions"},
	llmprotocol.OpenAIResponsesV1:   {"responses", "vllm", "/v1/responses"},
	llmprotocol.AnthropicMessagesV1: {"messages", "anthropic", "/v1/messages"},
}

// newEscalateHarness serves escalateConfig, after any edits, to clients of
// every API, with small and strong behind the given ones.
func newEscalateHarness(t *testing.T, small, strong llmprotocol.WireFormat, turns map[string][]modelTurn, edits ...string) *escalateHarness {
	t.Helper()
	for _, reset := range []func(){sessiontelemetry.ResetRouterSessionMemoryForTesting, resetHeldFailoversForTesting, resetReasoningSignersForTesting, resetCompactionContinuityForTesting} {
		reset()
		t.Cleanup(reset)
	}
	backend := &turnsBackend{t: t, turns: turns}
	server := httptest.NewServer(backend)
	t.Cleanup(server.Close)
	document := strings.NewReplacer(edits...).Replace(escalateConfig)
	document = strings.NewReplacer("BACKEND", strings.TrimPrefix(server.URL, "http://"),
		"SMALLAPI", escalateAPIs[small].api, "SMALLPROVIDER", escalateAPIs[small].provider,
		"STRONGAPI", escalateAPIs[strong].api, "STRONGPROVIDER", escalateAPIs[strong].provider).Replace(document)
	cfg, err := config.ParseYAMLBytes([]byte(document))
	require.NoError(t, err)
	router := newLooperRouter(t, cfg)
	reader := &answerReader{}
	classifier, ok := router.RecipeClassifiers.ForRecipe("default")
	require.True(t, ok)
	classifier.SetDecisionDecider(reader)
	opts := routing.DefaultOptions
	opts.ExecutesFallback = true
	return &escalateHarness{
		servedModelHarness: servedModelHarness{router: router, engine: routing.NewEngine(router, opts), set: router.upstreamSet(), backend: &backend.servedModelBackend},
		models:             backend, reader: reader,
	}
}

// ask sends one user instruction in the client's API.
func (h *escalateHarness) ask(t *testing.T, client llmprotocol.WireFormat, stream bool) servedCall {
	t.Helper()
	return h.send(t, escalateAPIs[client].path, instructionBody(t, client, stream))
}

func instructionBody(t *testing.T, client llmprotocol.WireFormat, stream bool) string {
	t.Helper()
	const instruction = "Finish the migration."
	body := map[string]any{"model": "vllm-sr/auto", "stream": stream}
	tool := map[string]any{"type": "object", "properties": map[string]any{"command": map[string]any{"type": "string"}}}
	switch client {
	case llmprotocol.OpenAIResponsesV1:
		body["input"], body["store"] = instruction, false
		body["tools"] = []any{map[string]any{"type": "function", "name": "Bash", "parameters": tool, "strict": false}}
	case llmprotocol.AnthropicMessagesV1:
		body["messages"], body["max_tokens"] = []any{agentUserText(instruction)}, 4096
		body["tools"] = []any{map[string]any{"name": "Bash", "input_schema": tool}}
	default:
		body["messages"] = []any{map[string]any{"role": "user", "content": instruction}}
		body["tools"] = []any{map[string]any{"type": "function", "function": map[string]any{"name": "Bash", "parameters": tool}}}
		if stream {
			body["stream_options"] = map[string]any{"include_usage": true}
		}
	}
	return string(umbrellaBody(t, body))
}
