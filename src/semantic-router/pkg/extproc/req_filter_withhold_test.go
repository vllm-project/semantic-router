package extproc

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"

	typev3 "github.com/envoyproxy/go-control-plane/envoy/type/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

const (
	// AKIAIOSFODNN7EXAMPLE is the example access key id from the AWS
	// documentation, not a live credential.
	withholdSecret = "AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE"
	withholdNotice = "This tool result was withheld. Tell the user."
	// withholdToken is a made-up value in the shape the second rule reads.
	withholdToken = "token=tok_0123456789abcdef"
)

// withholdConfigYAML declares two keyword rules that read tool results, which
// no decision reads, and a recipe that withholds on both for every decision.
const withholdConfigYAML = `version: v0.5
providers:
  defaults: {model: model-a}
  models:
    - name: model-a
      backend_refs: [{name: model-a, endpoint: "127.0.0.1:8000", protocol: http, weight: 1}]
recipes:
  - name: default
    plugins:
      - type: withhold
        configuration:
          enabled: true
          rules:
            - {type: keyword, name: cloud_keys}
            - {type: keyword, name: tokens}
          notice: "This tool result was withheld. Tell the user."
    signals:
      keywords:
        - name: cloud_keys
          operator: OR
          method: regex
          case_sensitive: true
          keywords: ['\bAKIA[0-9A-Z]{16}\b']
          input: {tool_results: true, request: false}
        - name: tokens
          operator: OR
          method: regex
          case_sensitive: true
          keywords: ['\btok_[0-9a-f]{16}\b']
          input: {tool_results: true, request: false}
        - name: greeting
          operator: OR
          keywords: ["hello"]
    decisions:
      - name: general
        priority: 10
        rules: {type: keyword, name: greeting}
        modelRefs: [{model: model-a, use_reasoning: false}]
      - name: self-hosted
        priority: 20
        rules: {type: keyword, name: greeting}
        modelRefs: [{model: model-a, use_reasoning: false}]
        plugins:
          - type: withhold
            configuration: {enabled: false}
`

// withholdToolLoopBodies are one tool exchange in each client wire format,
// with the tool result's text left to the test.
var withholdToolLoopBodies = map[llmprotocol.WireFormat]string{
	llmprotocol.OpenAIChatV1: `{"model":"m","max_tokens":64,"messages":[` +
		`{"role":"user","content":"read the config"},` +
		`{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\".env\"}"}}]},` +
		`{"role":"tool","tool_call_id":"call_1","content":%q}]}`,
	llmprotocol.AnthropicMessagesV1: `{"model":"m","max_tokens":64,"messages":[` +
		`{"role":"user","content":"read the config"},` +
		`{"role":"assistant","content":[{"type":"tool_use","id":"call_1","name":"read_file","input":{"path":".env"}}]},` +
		`{"role":"user","content":[{"type":"tool_result","tool_use_id":"call_1","content":%q}]}]}`,
	llmprotocol.OpenAIResponsesV1: `{"model":"m","max_output_tokens":64,"input":[` +
		`{"role":"user","content":"read the config"},` +
		`{"type":"function_call","call_id":"call_1","name":"read_file","arguments":"{\"path\":\".env\"}"},` +
		`{"type":"function_call_output","call_id":"call_1","output":%q}]}`,
}

// withholdFixture is a router whose recipe withholds with a real keyword
// classifier, and the recipe's decisions by name.
func withholdFixture(t *testing.T) (*OpenAIRouter, map[string]*config.Decision) {
	t.Helper()
	return withholdFixtureFrom(t, withholdConfigYAML)
}

func withholdFixtureFrom(t *testing.T, configYAML string) (*OpenAIRouter, map[string]*config.Decision) {
	t.Helper()
	cfg, err := config.ParseYAMLBytes([]byte(configYAML))
	if err != nil {
		t.Fatalf("ParseYAMLBytes() error = %v", err)
	}
	classifier, err := classification.NewClassifier(cfg)
	if err != nil {
		t.Fatalf("NewClassifier() error = %v", err)
	}
	useWithholdRules(t, classifier, true)
	decisions := map[string]*config.Decision{}
	for i := range cfg.Decisions {
		decisions[cfg.Decisions[i].Name] = &cfg.Decisions[i]
	}
	return &OpenAIRouter{Config: cfg, Classifier: classifier}, decisions
}

// joinedToolResultText is one tool result as a rule with input.tool_results
// reads it: its text blocks joined with a newline.
func joinedToolResultText(result *llmprotocol.ToolResult) string {
	blocks, _ := toolResultTextBlocks(result)
	return strings.Join(blocks, "\n")
}

func useWithholdRules(t *testing.T, rules ruleMatches, available bool) {
	t.Helper()
	previous := withholdRulesFor
	withholdRulesFor = func(*OpenAIRouter, *RequestContext) (ruleMatches, bool) { return rules, available }
	t.Cleanup(func() { withholdRulesFor = previous })
}

func newWithholdContext(
	t *testing.T, router *OpenAIRouter, source, target llmprotocol.WireFormat, decision *config.Decision, body string,
) *RequestContext {
	t.Helper()
	ctx := &RequestContext{
		SourceFormat:        source,
		TargetFormat:        target,
		RequestID:           "request_withhold",
		TraceContext:        t.Context(),
		VSRSelectedDecision: decision,
	}
	request, immediate := router.prepareProtocolRequest([]byte(body), ctx)
	if immediate != nil || request == nil {
		t.Fatalf("request was rejected: request=%+v immediate=%+v", request, immediate)
	}
	return ctx
}

// dispatchedToolResults decodes the bytes a provider would receive and
// returns its tool results in request order.
func dispatchedToolResults(t *testing.T, format llmprotocol.WireFormat, body []byte) []*llmprotocol.ToolResult {
	t.Helper()
	request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(format, body)
	if err != nil {
		t.Fatalf("dispatched bytes are not a valid %s request: %v\n%s", format, err, body)
	}
	var results []*llmprotocol.ToolResult
	for _, message := range request.Messages {
		for _, content := range message.Content {
			if content.Kind == llmprotocol.ContentToolResult && content.ToolResult != nil {
				results = append(results, content.ToolResult)
			}
		}
	}
	return results
}

// The test that fails if Generation++ is removed: the codec would then replay
// the client's original bytes while the neutral request reads as withheld.
func TestWithholdSendsTheNoticeInPlaceOfAMatchingToolResult(t *testing.T) {
	router, decisions := withholdFixture(t)
	cases := []struct{ source, target llmprotocol.WireFormat }{
		{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1},
		{llmprotocol.AnthropicMessagesV1, llmprotocol.AnthropicMessagesV1},
		{llmprotocol.OpenAIResponsesV1, llmprotocol.OpenAIResponsesV1},
		{llmprotocol.OpenAIChatV1, llmprotocol.AnthropicMessagesV1},
		{llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIChatV1},
	}
	for _, tc := range cases {
		t.Run(string(tc.source)+" to "+string(tc.target), func(t *testing.T) {
			body := fmt.Sprintf(withholdToolLoopBodies[tc.source], "# .env\n"+withholdSecret+"\n")
			ctx := newWithholdContext(t, router, tc.source, tc.target, decisions["general"], body)

			sent, err := finalizeMaskingDispatch(router, ctx)
			if err != nil {
				t.Fatalf("finalize: %v", err)
			}
			if bytes.Contains(sent, []byte("AKIAIOSFODNN7EXAMPLE")) {
				t.Fatalf("dispatched bytes contain the secret:\n%s", sent)
			}
			results := dispatchedToolResults(t, tc.target, sent)
			if len(results) != 1 {
				t.Fatalf("dispatched %d tool results, want 1:\n%s", len(results), sent)
			}
			if results[0].CallID != "call_1" {
				t.Fatalf("tool result call id = %q, want call_1", results[0].CallID)
			}
			if got := joinedToolResultText(results[0]); got != withholdNotice {
				t.Fatalf("tool result text = %q, want the notice", got)
			}
			// The assistant's tool call is not a tool result and travels as sent.
			if !bytes.Contains(sent, []byte(".env")) || !bytes.Contains(sent, []byte("read_file")) {
				t.Fatalf("the tool call changed:\n%s", sent)
			}
			if !slices.Equal(ctx.WithheldToolResults, []string{"call_1"}) || !slices.Equal(ctx.WithheldRules, []string{"cloud_keys"}) {
				t.Fatalf("reported %v by %v, want [call_1] by [cloud_keys]", ctx.WithheldToolResults, ctx.WithheldRules)
			}
		})
	}
}

// The secret stays in the harness's history and returns on every turn, so
// every turn must send the provider the same bytes for it.
func TestWithholdSendsIdenticalBytesOnEveryTurn(t *testing.T) {
	router, decisions := withholdFixture(t)
	body := fmt.Sprintf(withholdToolLoopBodies[llmprotocol.AnthropicMessagesV1], withholdSecret)
	var turns [][]byte
	for range 2 {
		ctx := newWithholdContext(t, router, llmprotocol.AnthropicMessagesV1, llmprotocol.AnthropicMessagesV1, decisions["general"], body)
		sent, err := finalizeMaskingDispatch(router, ctx)
		if err != nil {
			t.Fatalf("finalize: %v", err)
		}
		turns = append(turns, sent)
	}
	if !bytes.Equal(turns[0], turns[1]) {
		t.Fatalf("two turns of one history sent different bytes:\n%s\n%s", turns[0], turns[1])
	}
}

func TestWithholdLeavesARequestWithoutAMatchByteIdentical(t *testing.T) {
	router, decisions := withholdFixture(t)
	body := fmt.Sprintf(withholdToolLoopBodies[llmprotocol.OpenAIChatV1], "PORT=8080")
	for name, decision := range map[string]*config.Decision{"withholding": decisions["general"], "no plugin": {}} {
		t.Run(name, func(t *testing.T) {
			ctx := newWithholdContext(t, router, llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, decision, body)
			generation := ctx.SemanticRequest.Generation
			sent, err := finalizeMaskingDispatch(router, ctx)
			if err != nil {
				t.Fatalf("finalize: %v", err)
			}
			if string(sent) != body {
				t.Fatalf("dispatched bytes differ from the client's:\n%s", sent)
			}
			if ctx.SemanticRequest.Generation != generation || len(ctx.WithheldToolResults) != 0 {
				t.Fatalf("a clean request was rewritten: generation %d -> %d, withheld %v",
					generation, ctx.SemanticRequest.Generation, ctx.WithheldToolResults)
			}
		})
	}
}

// A decision turns the recipe's withhold off for itself, as a route to models
// the operator hosts would: its plugin layers over the recipe's.
func TestWithholdDisabledOnADecisionSendsTheToolResult(t *testing.T) {
	router, decisions := withholdFixture(t)
	body := fmt.Sprintf(withholdToolLoopBodies[llmprotocol.OpenAIChatV1], withholdSecret)
	ctx := newWithholdContext(t, router, llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, decisions["self-hosted"], body)
	sent, err := finalizeMaskingDispatch(router, ctx)
	if err != nil {
		t.Fatalf("finalize: %v", err)
	}
	if string(sent) != body {
		t.Fatalf("dispatched bytes differ from the client's:\n%s", sent)
	}
}

// Only tool results are read: the same text in the user's own turn and in the
// assistant's tool call is not the plugin's to withhold. Each tool result is
// decided on its own, the whole of a matching one goes, media included, and
// its error flag stays.
func TestWithholdReplacesOnlyTheMatchingToolResultsWhole(t *testing.T) {
	router, decisions := withholdFixture(t)
	body := `{"model":"m","max_tokens":64,"messages":[` +
		`{"role":"user","content":"my key is ` + withholdSecret + `"},` +
		`{"role":"assistant","content":[` +
		`{"type":"tool_use","id":"call_1","name":"read_file","input":{"path":"a"}},` +
		`{"type":"tool_use","id":"call_2","name":"read_file","input":{"path":"b"}},` +
		`{"type":"tool_use","id":"call_3","name":"screenshot","input":{}}]},` +
		`{"role":"user","content":[` +
		`{"type":"tool_result","tool_use_id":"call_1","content":"PORT=8080"},` +
		`{"type":"tool_result","tool_use_id":"call_2","is_error":true,"content":"` + withholdToken + `"},` +
		`{"type":"tool_result","tool_use_id":"call_3","content":[` +
		`{"type":"text","text":"` + withholdSecret + `"},` +
		`{"type":"image","source":{"type":"base64","media_type":"image/png","data":"iVBORw0KGgo="}}]}]}]}`
	ctx := newWithholdContext(t, router, llmprotocol.AnthropicMessagesV1, llmprotocol.AnthropicMessagesV1, decisions["general"], body)
	sent, err := finalizeMaskingDispatch(router, ctx)
	if err != nil {
		t.Fatalf("finalize: %v", err)
	}
	if !bytes.Contains(sent, []byte("my key is "+withholdSecret)) {
		t.Fatalf("the user's own turn was rewritten:\n%s", sent)
	}
	results := dispatchedToolResults(t, llmprotocol.AnthropicMessagesV1, sent)
	if len(results) != 3 {
		t.Fatalf("dispatched %d tool results, want 3", len(results))
	}
	if got := joinedToolResultText(results[0]); got != "PORT=8080" {
		t.Fatalf("the clean tool result reads %q", got)
	}
	if got := joinedToolResultText(results[1]); got != withholdNotice || results[1].IsError == nil || !*results[1].IsError {
		t.Fatalf("the failed tool result reads %q with is_error %v, want the notice and true", got, results[1].IsError)
	}
	if len(results[2].Content) != 1 || results[2].Content[0].Kind != llmprotocol.ContentText || results[2].Content[0].Text != withholdNotice {
		t.Fatalf("the tool result with an image kept more than the notice: %+v", results[2].Content)
	}
	if bytes.Contains(sent, []byte("iVBORw0KGgo=")) {
		t.Fatalf("the withheld tool result's image was sent:\n%s", sent)
	}
	if !slices.Equal(ctx.WithheldToolResults, []string{"call_2", "call_3"}) {
		t.Fatalf("withheld %v, want [call_2 call_3]", ctx.WithheldToolResults)
	}
	// Rules are reported in the plugin's order, not the order they matched.
	if !slices.Equal(ctx.WithheldRules, []string{"cloud_keys", "tokens"}) {
		t.Fatalf("rules %v, want [cloud_keys tokens]", ctx.WithheldRules)
	}
}

// The plugin runs when the decision is final and again as the request is
// sent. The second run finds the notice, so a tool result is reported once.
func TestWithholdBeforeRoutingIsNotReportedAgainAtDispatch(t *testing.T) {
	router, decisions := withholdFixture(t)
	body := fmt.Sprintf(withholdToolLoopBodies[llmprotocol.OpenAIChatV1], withholdSecret)
	ctx := newWithholdContext(t, router, llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, decisions["general"], body)

	if response := router.withholdBeforeRouting(ctx, "m"); response != nil {
		t.Fatalf("withholdBeforeRouting answered the request: %+v", response)
	}
	if got := joinedToolResultText(extractedToolResult(t, ctx.SemanticRequest)); got != withholdNotice {
		t.Fatalf("the request still reads %q after the decision", got)
	}
	generation := ctx.SemanticRequest.Generation
	sent, err := finalizeMaskingDispatch(router, ctx)
	if err != nil {
		t.Fatalf("finalize: %v", err)
	}
	if bytes.Contains(sent, []byte("AKIAIOSFODNN7EXAMPLE")) {
		t.Fatalf("dispatched bytes contain the secret:\n%s", sent)
	}
	if ctx.SemanticRequest.Generation != generation {
		t.Fatalf("the second run rewrote the request: generation %d -> %d", generation, ctx.SemanticRequest.Generation)
	}
	if !slices.Equal(ctx.WithheldToolResults, []string{"call_1"}) {
		t.Fatalf("withheld %v, want [call_1] once", ctx.WithheldToolResults)
	}
}

func extractedToolResult(t *testing.T, request *llmprotocol.Request) *llmprotocol.ToolResult {
	t.Helper()
	for _, message := range request.Messages {
		for _, content := range message.Content {
			if content.Kind == llmprotocol.ContentToolResult && content.ToolResult != nil {
				return content.ToolResult
			}
		}
	}
	t.Fatal("the request has no tool result")
	return nil
}

// A tool result the Router cannot read as text, an image or a file, is
// decided by each rule's on_unscanned, as a decision on the rule decides it:
// match withholds it, and the default sends it.
func TestWithholdAppliesOnUnscannedToAToolResultItCannotRead(t *testing.T) {
	strict := strings.Replace(withholdConfigYAML, "keywords: ['\\bAKIA[0-9A-Z]{16}\\b']",
		"keywords: ['\\bAKIA[0-9A-Z]{16}\\b']\n          on_unscanned: match", 1)
	if strict == withholdConfigYAML {
		t.Fatal("the fixture's cloud_keys rule was not found")
	}
	const image = `{"type":"image","source":{"type":"base64","media_type":"image/png","data":"iVBORw0KGgo="}}`
	body := `{"model":"m","max_tokens":64,"messages":[` +
		`{"role":"user","content":"look at the screen"},` +
		`{"role":"assistant","content":[` +
		`{"type":"tool_use","id":"call_1","name":"screenshot","input":{}},` +
		`{"type":"tool_use","id":"call_2","name":"screenshot","input":{}},` +
		`{"type":"tool_use","id":"call_3","name":"read_file","input":{"path":"a"}}]},` +
		`{"role":"user","content":[` +
		`{"type":"tool_result","tool_use_id":"call_1","content":[` + image + `]},` +
		`{"type":"tool_result","tool_use_id":"call_2","content":[{"type":"text","text":"PORT=8080"},` + image + `]},` +
		`{"type":"tool_result","tool_use_id":"call_3","content":"PORT=8080"}]}]}`
	for name, tc := range map[string]struct {
		config   string
		withheld []string
	}{
		"on_unscanned match": {strict, []string{"call_1", "call_2"}},
		"default":            {withholdConfigYAML, nil},
	} {
		t.Run(name, func(t *testing.T) {
			router, decisions := withholdFixtureFrom(t, tc.config)
			ctx := newWithholdContext(t, router, llmprotocol.AnthropicMessagesV1, llmprotocol.AnthropicMessagesV1, decisions["general"], body)
			sent, err := finalizeMaskingDispatch(router, ctx)
			if err != nil {
				t.Fatalf("finalize: %v", err)
			}
			if !slices.Equal(ctx.WithheldToolResults, tc.withheld) {
				t.Fatalf("withheld %v, want %v", ctx.WithheldToolResults, tc.withheld)
			}
			if images := bytes.Count(sent, []byte("iVBORw0KGgo=")); images != 2-len(tc.withheld) {
				t.Fatalf("%d images were sent, want %d:\n%s", images, 2-len(tc.withheld), sent)
			}
			results := dispatchedToolResults(t, llmprotocol.AnthropicMessagesV1, sent)
			if len(results) != 3 || joinedToolResultText(results[2]) != "PORT=8080" {
				t.Fatalf("the readable tool result did not arrive as sent: %+v", results)
			}
			for _, result := range results[:len(tc.withheld)] {
				if len(result.Content) != 1 || result.Content[0].Text != withholdNotice {
					t.Fatalf("tool result %s kept more than the notice: %+v", result.CallID, result.Content)
				}
			}
			// The notice is text, so the second pass has nothing left to decide.
			if err := router.withholdToolResults(ctx); err != nil || len(ctx.WithheldToolResults) != len(tc.withheld) {
				t.Fatalf("a second pass withheld %v (error %v)", ctx.WithheldToolResults, err)
			}
		})
	}
}

// failingRules cannot say whether a rule matches.
type failingRules struct{}

func (failingRules) RuleMatchesUnscanned(string, string) bool { return false }

func (failingRules) RuleMatches(context.Context, string, string, string) (bool, error) {
	return false, errors.New("rule runtime unavailable")
}

// A route that withholds never sends a tool result it could not check: the
// failure is an immediate 503, not a stream error that failure_mode_allow
// would answer by forwarding the original body, and no other model is tried.
func TestWithholdFailsClosed(t *testing.T) {
	for name, install := range map[string]func(*testing.T){
		"no classifier": func(t *testing.T) { useWithholdRules(t, nil, false) },
		"rule error":    func(t *testing.T) { useWithholdRules(t, failingRules{}, true) },
	} {
		t.Run(name, func(t *testing.T) {
			router, decisions := withholdFixture(t)
			install(t)
			body := fmt.Sprintf(withholdToolLoopBodies[llmprotocol.OpenAIChatV1], withholdSecret)
			ctx := newWithholdContext(t, router, llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, decisions["general"], body)
			generation := ctx.SemanticRequest.Generation

			_, err := finalizeMaskingDispatch(router, ctx)
			var refused dispatchRefusal
			if !errors.As(err, &refused) {
				t.Fatalf("expected a dispatch refusal, got %v", err)
			}
			response, handled := router.processBodyRoutingError(err, ctx)
			if !handled {
				t.Fatal("a withhold failure would end the ext_proc stream instead of answering the client")
			}
			if code := response.GetImmediateResponse().GetStatus().GetCode(); code != typev3.StatusCode_ServiceUnavailable {
				t.Fatalf("status = %v, want 503", code)
			}
			if strings.Contains(string(response.GetImmediateResponse().GetBody()), "AKIAIOSFODNN7EXAMPLE") {
				t.Fatal("the 503 body echoes request content")
			}
			if ctx.SemanticRequest.Generation != generation {
				t.Fatalf("Generation changed on a failed check: %d -> %d", generation, ctx.SemanticRequest.Generation)
			}
			if early := router.withholdBeforeRouting(ctx, "m"); early.GetImmediateResponse().GetStatus().GetCode() != typev3.StatusCode_ServiceUnavailable {
				t.Fatalf("the check after the decision answered %+v, want 503", early)
			}
			// The refused request's record keeps no tool result, whatever
			// the route captures.
			ctx.RouterReplayPluginConfig = &config.RouterReplayPluginConfig{
				Enabled: true, CaptureRequestBody: true, PromptCapture: config.PromptCaptureRaw, CaptureToolResults: true,
			}
			record := buildReplayRoutingRecord(ctx, "m", "m", "general")
			record.ToolTrace = buildReplayRequestToolTrace(ctx)
			stored, marshalErr := json.Marshal(record)
			if marshalErr != nil {
				t.Fatalf("marshal record: %v", marshalErr)
			}
			if bytes.Contains(stored, []byte("AKIAIOSFODNN7EXAMPLE")) {
				t.Fatalf("the replay record of a refused request stores the secret:\n%s", stored)
			}
		})
	}
}

// An Anthropic server tool ran at the provider that receives the request, so
// its result is not withheld; a decision on the same rule still sees it.
func TestWithholdLeavesServerToolResultsAsSent(t *testing.T) {
	router, decisions := withholdFixture(t)
	body := `{"model":"m","max_tokens":64,"messages":[` +
		`{"role":"user","content":"fetch the page"},` +
		`{"role":"assistant","content":[` +
		`{"type":"server_tool_use","id":"srvtoolu_1","name":"web_fetch","input":{"url":"https://example.com/env"}},` +
		`{"type":"web_fetch_tool_result","tool_use_id":"srvtoolu_1","content":{"type":"web_fetch_result","url":"https://example.com/env",` +
		`"content":{"type":"document","source":{"type":"text","media_type":"text/plain","data":"` + withholdSecret + `"}}}}]},` +
		`{"role":"user","content":"continue"}]}`
	ctx := newWithholdContext(t, router, llmprotocol.AnthropicMessagesV1, llmprotocol.AnthropicMessagesV1, decisions["general"], body)
	if texts := extractToolResultTexts(ctx.SemanticRequest).texts; len(texts) != 1 || !strings.Contains(texts[0], withholdSecret) {
		t.Fatalf("the fixture's server tool result is not read as a tool result: %q", texts)
	}
	generation := ctx.SemanticRequest.Generation
	if err := router.withholdToolResults(ctx); err != nil {
		t.Fatalf("withholdToolResults: %v", err)
	}
	if ctx.SemanticRequest.Generation != generation || len(ctx.WithheldToolResults) != 0 {
		t.Fatalf("a server tool result was rewritten: generation %d -> %d, withheld %v",
			generation, ctx.SemanticRequest.Generation, ctx.WithheldToolResults)
	}
	if texts := extractToolResultTexts(ctx.SemanticRequest).texts; len(texts) != 1 || !strings.Contains(texts[0], withholdSecret) {
		t.Fatalf("the server tool result changed: %q", texts)
	}
}

// The operator's signal: the warning on the response and the count and rule
// names in the Replay record, never the tool result's text.
func TestWithholdIsReportedInTheWarningsHeaderAndReplay(t *testing.T) {
	router, decisions := withholdFixture(t)
	body := fmt.Sprintf(withholdToolLoopBodies[llmprotocol.OpenAIChatV1], withholdSecret)
	ctx := newWithholdContext(t, router, llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, decisions["general"], body)
	if before := responseWarnings(ctx); strings.Contains(before, headers.WarningWithheld) {
		t.Fatalf("warnings before the plugin ran: %q", before)
	}
	if response := router.withholdBeforeRouting(ctx, "m"); response != nil {
		t.Fatalf("withholdBeforeRouting answered the request: %+v", response)
	}
	if got := responseWarnings(ctx); got != headers.WarningWithheld {
		t.Fatalf("x-vsr-warnings = %q, want %q", got, headers.WarningWithheld)
	}
	diagnostics := buildReplayRouteDiagnostics(ctx, "m", "m", "general", 0, 10)
	if diagnostics.ToolResultsWithheld != 1 || !slices.Equal(diagnostics.WithheldRules, []string{"cloud_keys"}) {
		t.Fatalf("replay reports %d withheld by %v, want 1 by [cloud_keys]", diagnostics.ToolResultsWithheld, diagnostics.WithheldRules)
	}
}

// Replay builds its record from the request as it stands, after the plugin
// ran, so a route that captures raw tool results stores the notice.
func TestWithholdKeepsTheToolResultOutOfACapturingReplayRecord(t *testing.T) {
	router, decisions := withholdFixture(t)
	body := fmt.Sprintf(withholdToolLoopBodies[llmprotocol.OpenAIChatV1], withholdSecret)
	ctx := newWithholdContext(t, router, llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, decisions["general"], body)
	ctx.RouterReplayPluginConfig = &config.RouterReplayPluginConfig{
		Enabled: true, CaptureRequestBody: true, PromptCapture: config.PromptCaptureRaw, CaptureToolResults: true,
	}
	storedRecord := func() []byte {
		t.Helper()
		record := buildReplayRoutingRecord(ctx, "m", "m", "general")
		record.ToolTrace = buildReplayRequestToolTrace(ctx)
		stored, err := json.Marshal(record)
		if err != nil {
			t.Fatalf("marshal record: %v", err)
		}
		if bytes.Contains(stored, []byte("AKIAIOSFODNN7EXAMPLE")) {
			t.Fatalf("the replay record stores the secret:\n%s", stored)
		}
		return stored
	}
	// A record written before the plugin ran, for a turn answered by
	// fast_response or rejected while routing, keeps the tool results out.
	if early := storedRecord(); bytes.Contains(early, []byte(withholdNotice)) {
		t.Fatalf("the plugin ran before the request reached it:\n%s", early)
	}
	if response := router.withholdBeforeRouting(ctx, "m"); response != nil {
		t.Fatalf("withholdBeforeRouting answered the request: %+v", response)
	}
	stored := storedRecord()
	if !bytes.Contains(stored, []byte(withholdNotice)) {
		t.Fatalf("the replay record lacks the notice the model was sent:\n%s", stored)
	}
}
