package extproc

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

// claudeThinkingReply is a Messages backend's answer whose thinking the model
// signed with signature.
func claudeThinkingReply(model, signature string) []byte {
	return []byte(`{"id":"msg_1","type":"message","role":"assistant","model":"` + model + `","content":[` +
		`{"type":"thinking","thinking":"Checking the deal.","signature":"` + signature + `"},` +
		`{"type":"text","text":"The price is 120."}],"stop_reason":"end_turn","stop_sequence":null,` +
		`"usage":{"input_tokens":10,"output_tokens":5}}`)
}

func claudeThinkingStream(model, signature string) []byte {
	events := []string{
		`event: message_start` + "\n" + `data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"` + model + `","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":1}}}`,
		`event: content_block_start` + "\n" + `data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}`,
		`event: content_block_delta` + "\n" + `data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Checking the deal."}}`,
		`event: content_block_delta` + "\n" + `data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"` + signature + `"}}`,
		`event: content_block_stop` + "\n" + `data: {"type":"content_block_stop","index":0}`,
		`event: content_block_start` + "\n" + `data: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}`,
		`event: content_block_delta` + "\n" + `data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"The price is 120."}}`,
		`event: content_block_stop` + "\n" + `data: {"type":"content_block_stop","index":1}`,
		`event: message_delta` + "\n" + `data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":5}}`,
		`event: message_stop` + "\n" + `data: {"type":"message_stop"}`,
	}
	return []byte(strings.Join(events, "\n\n") + "\n\n")
}

// errEmpty500 is how the gateway answers Claude-Fable-5-2 for a request whose
// history holds thinking another model signed.
var errEmpty500 = errors.New("500 with an empty body")

// fableGatewayCheck answers a Messages request as the gateway does for Fable:
// every thinking block it receives must carry Fable's own signature.
func fableGatewayCheck(t *testing.T, body []byte, own string) error {
	t.Helper()
	var request struct {
		Messages []struct {
			Content json.RawMessage `json:"content"`
		} `json:"messages"`
	}
	require.NoError(t, json.Unmarshal(body, &request), string(body))
	for _, message := range request.Messages {
		var blocks []map[string]any
		if json.Unmarshal(message.Content, &blocks) != nil {
			continue
		}
		for _, block := range blocks {
			switch block["type"] {
			case "thinking":
				if block["signature"] != own {
					return errEmpty500
				}
			case "redacted_thinking":
				if block["data"] != own {
					return errEmpty500
				}
			}
		}
	}
	return nil
}

func claudeContext(t *testing.T, client llmprotocol.WireFormat, model string) *RequestContext {
	t.Helper()
	return &RequestContext{
		SourceFormat: client, TargetFormat: llmprotocol.AnthropicMessagesV1,
		RequestModel: model, VSRSelectedModel: model, TraceContext: t.Context(),
		SessionID: "claude-code-session-1", SessionProvenance: SessionProvenanceHeader,
		SemanticRequest: &llmprotocol.Request{Generation: 2},
	}
}

// dispatchToClaude encodes the client's request for model as the Router sends
// it to a Messages backend.
func dispatchToClaude(t *testing.T, router *OpenAIRouter, client llmprotocol.WireFormat, body, model string) []byte {
	t.Helper()
	request, envelope, _, err := protocolcodec.NewBuiltinEngine().DecodeRequestForMutation(client, []byte(body))
	require.NoError(t, err)
	ctx := claudeContext(t, client, model)
	ctx.SemanticRequest, ctx.ProtocolEnvelope = &request, envelope
	dispatched, err := router.encodeDispatchRequest(ctx)
	require.NoError(t, err)
	return dispatched
}

// escalation is Claude Code's next instruction after the answer an Opus turn
// signed: the history keeps that turn's thinking.
func escalation(signature string) string {
	return `{"model":"vllm-sr/auto","max_tokens":256,"messages":[` +
		`{"role":"user","content":"Price the deal."},` +
		`{"role":"assistant","content":[{"type":"thinking","thinking":"Checking the deal.","signature":"` + signature + `"},{"type":"text","text":"The price is 120."}]},` +
		`{"role":"user","content":"That's wrong. Try again."}]}`
}

func resetReasoningSigners(t *testing.T) {
	resetReasoningSignersForTesting()
	t.Cleanup(resetReasoningSignersForTesting)
}

// What backend reproduced at the gateway: one Opus-signed thinking block in the
// history makes Fable answer an empty 500. A session that moves from Opus to
// Fable sends Fable the history without it, buffered or streamed, and Opus
// still gets its own thinking back.
func TestThinkingAnotherModelSignedLeavesTheRequest(t *testing.T) {
	for _, streamed := range []bool{false, true} {
		t.Run(map[bool]string{false: "buffered", true: "streamed"}[streamed], func(t *testing.T) {
			resetReasoningSigners(t)
			router := &OpenAIRouter{}
			ctx := claudeContext(t, llmprotocol.AnthropicMessagesV1, "claude-opus")
			if streamed {
				router.handleSemanticStreamingResponseBody(claudeThinkingStream("claude-opus", "sig-opus-1"), true, ctx)
			} else {
				router.handleNonStreamingResponseBody(claudeThinkingReply("claude-opus", "sig-opus-1"), ctx, 0, false)
			}

			toFable := dispatchToClaude(t, router, llmprotocol.AnthropicMessagesV1, escalation("sig-opus-1"), "claude-fable")
			require.NoError(t, fableGatewayCheck(t, toFable, "sig-fable"))
			require.Contains(t, string(toFable), "The price is 120.", "the turn keeps its answer")

			toOpus := dispatchToClaude(t, router, llmprotocol.AnthropicMessagesV1, escalation("sig-opus-1"), "claude-opus")
			require.Contains(t, string(toOpus), `"signature":"sig-opus-1"`, "the model that signed the thinking gets it back")
		})
	}
}

// A request without a session the Router can remember sends the history as
// the client wrote it, and Fable refuses it as the gateway does today.
func TestWithoutASessionTheGatewayRefusesForeignThinking(t *testing.T) {
	resetReasoningSigners(t)
	router := &OpenAIRouter{}
	ctx := claudeContext(t, llmprotocol.AnthropicMessagesV1, "claude-opus")
	ctx.SessionProvenance = SessionProvenanceRequestID
	router.handleNonStreamingResponseBody(claudeThinkingReply("claude-opus", "sig-opus-1"), ctx, 0, false)

	request, envelope, _, err := protocolcodec.NewBuiltinEngine().DecodeRequestForMutation(llmprotocol.AnthropicMessagesV1, []byte(escalation("sig-opus-1")))
	require.NoError(t, err)
	dispatch := claudeContext(t, llmprotocol.AnthropicMessagesV1, "claude-fable")
	dispatch.SessionProvenance = SessionProvenanceRequestID
	dispatch.SemanticRequest, dispatch.ProtocolEnvelope = &request, envelope
	body, err := router.encodeDispatchRequest(dispatch)
	require.NoError(t, err)
	require.ErrorIs(t, fableGatewayCheck(t, body, "sig-fable"), errEmpty500)
}

// A model must find its own thinking in the tool loop it answers, so the turn
// in progress keeps its blocks whoever signed them, text Claude Code sends
// beside its tool results included; earlier turns lose those another model
// signed, redacted ones too. Blocks the session does not know stay.
func TestOnlyEarlierTurnsLoseThinkingAnotherModelSigned(t *testing.T) {
	resetReasoningSigners(t)
	router := &OpenAIRouter{}
	ctx := claudeContext(t, llmprotocol.AnthropicMessagesV1, "claude-opus")
	router.recordReasoningSigners(ctx, &llmprotocol.Response{Output: []llmprotocol.OutputItem{{Content: []llmprotocol.Content{
		{Kind: llmprotocol.ContentReasoning, Text: "first", Signature: "sig-opus-1"},
		{Kind: llmprotocol.ContentReasoning, Text: "loop", Signature: "sig-opus-2"},
		{Kind: llmprotocol.ContentReasoning, Reasoning: llmprotocol.ReasoningScopeRedacted, Signature: "redacted-opus"},
	}}}}, "claude-opus")

	body := `{"model":"vllm-sr/auto","max_tokens":256,"tools":[{"name":"Bash","input_schema":{"type":"object"}}],"messages":[` +
		`{"role":"user","content":"Price the deal."},` +
		`{"role":"assistant","content":[{"type":"thinking","thinking":"first","signature":"sig-opus-1"},{"type":"redacted_thinking","data":"redacted-opus"},{"type":"thinking","thinking":"elsewhere","signature":"sig-unknown"},{"type":"text","text":"The price is 120."}]},` +
		`{"role":"user","content":"Check the discount."},` +
		`{"role":"assistant","content":[{"type":"thinking","thinking":"loop","signature":"sig-opus-2"},{"type":"tool_use","id":"toolu_1","name":"Bash","input":{"command":"cat deal.md"}}]},` +
		`{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"discount 10%"},{"type":"text","text":"<system-reminder>Keep going.</system-reminder>"}]}]}`
	toFable := string(dispatchToClaude(t, router, llmprotocol.AnthropicMessagesV1, body, "claude-fable"))
	require.NotContains(t, toFable, "sig-opus-1")
	require.NotContains(t, toFable, "redacted-opus")
	require.Contains(t, toFable, "sig-unknown", "a block the session does not know stays")
	require.Contains(t, toFable, "sig-opus-2", "the tool loop in progress keeps its thinking")

	elsewhere := claudeContext(t, llmprotocol.AnthropicMessagesV1, "claude-fable")
	elsewhere.SessionID = "another-session"
	request := llmprotocol.Request{Messages: []llmprotocol.Message{
		{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{
			{Kind: llmprotocol.ContentReasoning, Text: "first", Signature: "sig-opus-1"}, {Kind: llmprotocol.ContentText, Text: "The price is 120."},
		}},
		{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "That's wrong."}}},
	}}
	require.Len(t, router.projectReasoningSigners(elsewhere, request, "claude-fable").Messages[0].Content, 2,
		"another session's record says nothing about this one")
}

// A Chat client gets a Claude model's thinking without its signature, buffered
// or streamed, once the operator accepts that loss in allow_lossy_translation,
// so its history never holds signed thinking, and its session moves to another
// Claude model as it does today.
func TestAChatClientMovesBetweenClaudeModels(t *testing.T) {
	for _, streamed := range []bool{false, true} {
		t.Run(map[bool]string{false: "buffered", true: "streamed"}[streamed], func(t *testing.T) {
			resetReasoningSigners(t)
			router := &OpenAIRouter{Config: &config.RouterConfig{}}
			router.Config.AllowLossyTranslation = []string{llmprotocol.LossyFieldReasoningSignature}
			ctx := claudeContext(t, llmprotocol.OpenAIChatV1, "claude-opus")
			var reply []byte
			if streamed {
				reply = router.handleSemanticStreamingResponseBody(claudeThinkingStream("claude-opus", "sig-opus-1"), true, ctx).
					GetResponseBody().GetResponse().GetBodyMutation().GetBody()
			} else {
				reply = router.handleNonStreamingResponseBody(claudeThinkingReply("claude-opus", "sig-opus-1"), ctx, 0, false).
					GetResponseBody().GetResponse().GetBodyMutation().GetBody()
			}
			require.Contains(t, string(reply), "The price is 120.")
			require.NotContains(t, string(reply), "sig-opus-1")

			body := `{"model":"vllm-sr/auto","messages":[` +
				`{"role":"user","content":"Price the deal."},` +
				`{"role":"assistant","content":"The price is 120."},` +
				`{"role":"user","content":"That's wrong. Try again."}]}`
			require.NoError(t, fableGatewayCheck(t, dispatchToClaude(t, router, llmprotocol.OpenAIChatV1, body, "claude-fable"), "sig-fable"))
		})
	}
}

// An earlier assistant turn that held nothing but thinking another model
// signed leaves the request whole, since an empty turn is not a valid one.
func TestAnEarlierTurnOfOnlyForeignThinkingGoes(t *testing.T) {
	resetReasoningSigners(t)
	router := &OpenAIRouter{}
	ctx := claudeContext(t, llmprotocol.AnthropicMessagesV1, "claude-fable")
	router.recordReasoningSigners(ctx, &llmprotocol.Response{Output: []llmprotocol.OutputItem{{Content: []llmprotocol.Content{
		{Kind: llmprotocol.ContentReasoning, Text: "first", Signature: "sig-opus-1"},
	}}}}, "claude-opus")
	request := llmprotocol.Request{Messages: []llmprotocol.Message{
		{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Price the deal."}}},
		{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentReasoning, Text: "first", Signature: "sig-opus-1"}}},
		{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Go on."}}},
	}}
	projected := router.projectReasoningSigners(ctx, request, "claude-fable")
	require.Len(t, projected.Messages, 2)
	require.Equal(t, llmprotocol.RoleUser, projected.Messages[1].Role)
	require.Len(t, request.Messages, 3, "the client's request is not edited in place")
}

func TestReasoningSignatureReadsEverySignedForm(t *testing.T) {
	for want, content := range map[string]llmprotocol.Content{
		"thinking": {Kind: llmprotocol.ContentReasoning, Signature: "thinking"},
		"detail":   {Kind: llmprotocol.ContentReasoning, ReasoningDetail: &llmprotocol.ReasoningDetail{Signature: llmprotocol.OptionalString{Value: "detail", Present: true}}},
		"data":     {Kind: llmprotocol.ContentReasoning, ReasoningDetail: &llmprotocol.ReasoningDetail{Data: llmprotocol.OptionalString{Value: "data", Present: true}}},
		"":         {Kind: llmprotocol.ContentText, Signature: "not reasoning"},
	} {
		require.Equal(t, want, reasoningSignature(content))
	}
	require.Empty(t, reasoningSignature(llmprotocol.Content{Kind: llmprotocol.ContentReasoning, Text: "unsigned"}))
}

// errUnsignedThinking stands for Anthropic's answer to a thinking block without
// a signature: Field required when the Router encodes it with none, Invalid
// signature when the client's empty one passes through.
var errUnsignedThinking = errors.New("400 thinking.signature: Field required")

func anthropicThinkingCheck(t *testing.T, body []byte) error {
	t.Helper()
	var request struct {
		Messages []struct {
			Content json.RawMessage `json:"content"`
		} `json:"messages"`
	}
	require.NoError(t, json.Unmarshal(body, &request), string(body))
	for _, message := range request.Messages {
		var blocks []map[string]any
		if json.Unmarshal(message.Content, &blocks) != nil {
			continue
		}
		for _, block := range blocks {
			if signature, _ := block["signature"].(string); block["type"] == "thinking" && signature == "" {
				return errUnsignedThinking
			}
		}
	}
	return nil
}

// inklingToolCall is a Chat backend's reply that reasons without signing and
// calls a tool.
const inklingToolCall = `{"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"inkling","choices":[{"index":0,"message":{"role":"assistant",` +
	`"reasoning_content":"Read the deal first.","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"Bash",` +
	`"arguments":"{\"command\":\"cat deal.md\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}`

// A session that moves from a Chat backend to a Claude model mid tool loop
// sends Claude the history without the reasoning the Chat backend wrote, since
// Anthropic accepts no unsigned thinking, with or without a session the Router
// remembers. The tool loop itself stays.
func TestUnsignedThinkingNeverReachesAMessagesBackend(t *testing.T) {
	chatClient := `{"model":"vllm-sr/auto","tools":[{"type":"function","function":{"name":"Bash","parameters":{"type":"object"}}}],"messages":[` +
		`{"role":"user","content":"Price the deal."},` +
		`{"role":"assistant","content":null,"reasoning_content":"Read the deal first.","tool_calls":[{"id":"call_1","type":"function","function":{"name":"Bash","arguments":"{\"command\":\"cat deal.md\"}"}}]},` +
		`{"role":"tool","tool_call_id":"call_1","content":"discount 10%"}]}`
	claudeCode := `{"model":"vllm-sr/auto","max_tokens":256,"tools":[{"name":"Bash","input_schema":{"type":"object"}}],"messages":[` +
		`{"role":"user","content":"Price the deal."},` +
		`{"role":"assistant","content":[{"type":"thinking","thinking":"Read the deal first.","signature":""},{"type":"tool_use","id":"toolu_1","name":"Bash","input":{"command":"cat deal.md"}}]},` +
		`{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"discount 10%"}]}]}`
	for _, client := range []struct {
		format llmprotocol.WireFormat
		body   string
	}{{llmprotocol.OpenAIChatV1, chatClient}, {llmprotocol.AnthropicMessagesV1, claudeCode}} {
		for _, provenance := range []SessionProvenance{SessionProvenanceHeader, SessionProvenanceRequestID} {
			t.Run(string(client.format)+"/"+string(provenance), func(t *testing.T) {
				resetReasoningSigners(t)
				router := serverToolRouter()
				request, envelope, _, err := protocolcodec.NewBuiltinEngine().DecodeRequestForMutation(client.format, []byte(client.body))
				require.NoError(t, err)
				ctx := claudeContext(t, client.format, "claude")
				ctx.SessionProvenance = provenance
				ctx.SemanticRequest, ctx.ProtocolEnvelope = &request, envelope
				toOpus, err := router.encodeDispatchRequest(ctx)
				require.NoError(t, err)
				require.NoError(t, anthropicThinkingCheck(t, toOpus), string(toOpus))
				require.NotContains(t, string(toOpus), "Read the deal first.")
				require.Contains(t, string(toOpus), `"type":"tool_use"`)
				require.Contains(t, string(toOpus), `"type":"tool_result"`)
			})
		}
	}
}

// Claude Code receives a Chat backend's reasoning as thinking with an empty
// signature and sends it back. When the session then returns to Opus, Opus
// gets its own signed thinking from the earlier turn and none of the unsigned
// thinking of the tool loop in progress.
func TestClaudeCodeReturnsToOpusAfterAChatBackend(t *testing.T) {
	resetReasoningSigners(t)
	router := serverToolRouter()
	opus := claudeContext(t, llmprotocol.AnthropicMessagesV1, "claude")
	router.handleNonStreamingResponseBody(claudeThinkingReply("claude", "sig-opus-1"), opus, 0, false)

	inkling := claudeContext(t, llmprotocol.AnthropicMessagesV1, "inkling")
	inkling.TargetFormat = llmprotocol.OpenAIChatV1
	reply := router.handleNonStreamingResponseBody([]byte(inklingToolCall), inkling, 0, false).
		GetResponseBody().GetResponse().GetBodyMutation().GetBody()
	var message struct {
		Content []map[string]any `json:"content"`
	}
	require.NoError(t, json.Unmarshal(reply, &message), string(reply))
	require.Len(t, message.Content, 2, string(reply))
	require.Equal(t, "thinking", message.Content[0]["type"])
	require.Empty(t, message.Content[0]["signature"], "nobody signed the Chat backend's reasoning")
	content, err := json.Marshal(message.Content)
	require.NoError(t, err)

	body := `{"model":"vllm-sr/auto","max_tokens":256,"tools":[{"name":"Bash","input_schema":{"type":"object"}}],"messages":[` +
		`{"role":"user","content":"Price the deal."},` +
		`{"role":"assistant","content":[{"type":"thinking","thinking":"Checking the deal.","signature":"sig-opus-1"},{"type":"text","text":"The price is 120."}]},` +
		`{"role":"user","content":"Check the discount."},` +
		`{"role":"assistant","content":` + string(content) + `},` +
		`{"role":"user","content":[{"type":"tool_result","tool_use_id":"` + message.Content[1]["id"].(string) + `","content":"discount 10%"}]}]}`
	toOpus := dispatchToClaude(t, router, llmprotocol.AnthropicMessagesV1, body, "claude")
	require.NoError(t, anthropicThinkingCheck(t, toOpus), string(toOpus))
	require.Contains(t, string(toOpus), `"signature":"sig-opus-1"`, "Opus gets its own thinking back")
	require.NotContains(t, string(toOpus), "Read the deal first.")
	require.Contains(t, string(toOpus), `"type":"tool_use"`)
}

// Only an Anthropic provider verifies thinking signatures. A model server
// such as vLLM that speaks the Messages format takes its model's unsigned
// reasoning back, which a model that thinks between tool calls needs.
func TestAModelServerOverMessagesKeepsItsReasoning(t *testing.T) {
	body := `{"model":"vllm-sr/auto","max_tokens":256,"tools":[{"name":"Bash","input_schema":{"type":"object"}}],"messages":[` +
		`{"role":"user","content":"Price the deal."},` +
		`{"role":"assistant","content":[{"type":"thinking","thinking":"Read the deal first.","signature":""},{"type":"tool_use","id":"toolu_1","name":"Bash","input":{"command":"cat deal.md"}}]},` +
		`{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"discount 10%"}]}]}`
	for model, kept := range map[string]bool{"qwen-msg": true, "gateway": false, "claude": false} {
		resetReasoningSigners(t)
		sent := dispatchToClaude(t, serverToolRouter(), llmprotocol.AnthropicMessagesV1, body, model)
		require.Equal(t, kept, strings.Contains(string(sent), "Read the deal first."), "%s: %s", model, sent)
	}
}
