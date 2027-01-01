package protocolcodec

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

const claudeChatReply = `{"id":"r","model":"m","usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3},"choices":[{"index":0,"message":{"role":"assistant","content":"Done","reasoning":"Look up the price.","reasoning_details":[
{"type":"reasoning.text","format":"anthropic-claude-v1","text":"Look up the price.","signature":"signed","index":0},
{"type":"reasoning.encrypted","format":"anthropic-claude-v1","data":"opaque","index":1}]},"finish_reason":"stop"}]}`

func TestOpenRouterClaudeMessages(t *testing.T) {
	engine := NewBuiltinEngine()
	target := llmprotocol.AnthropicMessagesV1
	response, envelope, _, err := engine.DecodeResponse(llmprotocol.OpenAIChatV1, []byte(claudeChatReply))
	require.NoError(t, err)
	result, err := engine.EncodeResponse(target, response, envelope)
	require.NoError(t, err)
	require.Empty(t, result.Diagnostics)
	var wire struct{ Content json.RawMessage }
	require.NoError(t, json.Unmarshal(result.Body, &wire))
	require.JSONEq(t, `[{"type":"thinking","thinking":"Look up the price.","signature":"signed"},{"type":"redacted_thinking","data":"opaque"},{"type":"text","text":"Done"}]`, string(wire.Content))

	replay, diagnostics, err := engine.EncodeResponseStream(target, response, llmprotocol.StreamContext{Context: t.Context()})
	require.NoError(t, err)
	require.Empty(t, diagnostics)
	require.Contains(t, string(replay), `"signature":"signed"`)
	require.Contains(t, string(replay), `"data":"opaque"`)
	require.NotNil(t, response.Output[0].Content[0].ReasoningDetail)
	require.Len(t, response.Output[0].Content, 4)
}

func TestOpenRouterClaudeMessagesStream(t *testing.T) {
	engine := NewBuiltinEngine()
	stream, err := engine.NewStream(llmprotocol.OpenAIChatV1, llmprotocol.AnthropicMessagesV1, llmprotocol.StreamContext{Context: t.Context()})
	require.NoError(t, err)
	var reply strings.Builder
	for i, delta := range []string{
		`{"reasoning":"Look ","reasoning_details":[{"type":"reasoning.text","format":"anthropic-claude-v1","index":0,"text":"Look ","signature":null}]}`,
		`{"reasoning":"up","reasoning_details":[{"type":"reasoning.text","index":0,"text":"up","signature":"sig-"},{"type":"reasoning.encrypted","format":"anthropic-claude-v1","index":1,"data":"opaque-"}]}`,
		`{"reasoning_details":[{"type":"reasoning.encrypted","index":1,"data":"data"},{"type":"reasoning.text","index":0,"signature":"end"}]}`,
		`{"content":"Done"}`,
	} {
		frames, _, ds, pushErr := stream.Push([]byte(`data: {"id":"r","model":"m","choices":[{"index":0,"delta":` + delta + `}]}` + "\n\n"))
		require.NoError(t, pushErr)
		require.Empty(t, ds)
		if i == 0 {
			require.True(t, stream.HasPendingContent())
			require.False(t, stream.HasPendingAnswer())
		}
		reply.Write(bytes.Join(frames, nil))
	}
	finish := `data: {"id":"r","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}` + "\n\ndata: [DONE]\n\n"
	frames, _, _, err := stream.Push([]byte(finish))
	require.NoError(t, err)
	reply.Write(bytes.Join(frames, nil))
	frames, _, _, err = stream.Finalize(nil)
	require.NoError(t, err)
	reply.Write(bytes.Join(frames, nil))
	wire := reply.String()
	require.Equal(t, 1, strings.Count(wire, "Look "))
	require.Equal(t, 1, strings.Count(wire, "sig-end"))
	require.Contains(t, wire, `"type":"redacted_thinking"`)
	for _, part := range []string{`"thinking":"Look up"`, `"signature":"sig-end"`, `"data":"opaque-data"`, `"text":"Done"`} {
		require.Contains(t, wire, part)
		_, wire, _ = strings.Cut(wire, part)
	}
}

func TestOpenRouterClaudeThinkingSpansToolDelta(t *testing.T) {
	stream, err := NewBuiltinEngine().NewStream(llmprotocol.OpenAIChatV1, llmprotocol.AnthropicMessagesV1, llmprotocol.StreamContext{Context: t.Context()})
	require.NoError(t, err)
	var reply strings.Builder
	for _, choice := range []string{
		`{"delta":{"reasoning_details":[{"type":"reasoning.text","format":"anthropic-claude-v1","index":0,"text":"Look ","signature":"sig-"},{"type":"reasoning.encrypted","format":"anthropic-claude-v1","id":"secret","data":"opaque-"}]}}`,
		`{"delta":{"tool_calls":[{"index":0,"id":"toolu_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]}}`,
		`{"delta":{"reasoning_details":[{"type":"reasoning.text","index":0,"text":"up","signature":"end"},{"type":"reasoning.encrypted","id":"secret","data":"data"}]}}`,
		`{"delta":{},"finish_reason":"tool_calls"}`,
	} {
		frames, _, _, pushErr := stream.Push([]byte(`data: {"id":"r","model":"m","choices":[` + choice + `]}` + "\n\n"))
		require.NoError(t, pushErr)
		reply.Write(bytes.Join(frames, nil))
	}
	frames, _, _, err := stream.Push([]byte("data: [DONE]\n\n"))
	require.NoError(t, err)
	reply.Write(bytes.Join(frames, nil))
	frames, _, _, err = stream.Finalize(nil)
	require.NoError(t, err)
	reply.Write(bytes.Join(frames, nil))
	wire := reply.String()
	require.Equal(t, 1, strings.Count(wire, "Look "))
	require.Equal(t, 1, strings.Count(wire, `"type":"redacted_thinking"`))
	assertInOrder(t, wire, `"thinking":"Look up"`, `"signature":"sig-end"`, `"data":"opaque-data"`, `"type":"tool_use"`, `"type":"message_stop"`)
	require.NotContains(t, wire, `"type":"error"`)
}

func TestOpenRouterClaudeEmittedThinkingCannotReopen(t *testing.T) {
	body := chatStream(
		`{"reasoning_details":[{"type":"reasoning.text","format":"anthropic-claude-v1","index":0,"text":"first","signature":"sig"}]}`,
		`{"content":"answer"}`,
		`{"reasoning_details":[{"type":"reasoning.text","index":0,"text":"late"}]}`,
	)
	wire, err := pushStreamInChunks(NewBuiltinEngine(), llmprotocol.OpenAIChatV1, llmprotocol.AnthropicMessagesV1, []byte(body), 17)
	requireProtocolErrorCode(t, err, "reasoning_detail_after_release")
	require.Equal(t, 1, bytes.Count(wire, []byte(`"thinking":"first"`)))
	require.NotContains(t, string(wire), "late")
}

func TestOpenRouterClaudeSignatureOnlyThinking(t *testing.T) {
	engine := NewBuiltinEngine()
	target := llmprotocol.AnthropicMessagesV1
	for name, field := range map[string]string{"omitted": "", "null": `"text":null,`, "empty": `"text":"",`} {
		t.Run(name, func(t *testing.T) {
			body := `{"id":"r","model":"m","usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3},"choices":[{"index":0,"message":{"role":"assistant","content":"Done","reasoning_details":[{"type":"reasoning.text","format":"anthropic-claude-v1",` + field + `"signature":"signed","index":0}]},"finish_reason":"stop"}]}`
			response, envelope, _, err := engine.DecodeResponse(llmprotocol.OpenAIChatV1, []byte(body))
			require.NoError(t, err)
			result, err := engine.EncodeResponse(target, response, envelope)
			require.NoError(t, err)
			var wire struct{ Content json.RawMessage }
			require.NoError(t, json.Unmarshal(result.Body, &wire))
			require.JSONEq(t, `[{"type":"thinking","thinking":"","signature":"signed"},{"type":"text","text":"Done"}]`, string(wire.Content))
			require.Empty(t, result.Diagnostics)

			replay, diagnostics, err := engine.EncodeResponseStream(target, response, llmprotocol.StreamContext{Context: t.Context()})
			require.NoError(t, err)
			require.Empty(t, diagnostics)
			require.Contains(t, string(replay), `"thinking":""`)
			require.NotContains(t, string(replay), `"thinking_delta"`)
			require.Equal(t, 1, bytes.Count(replay, []byte(`"signature":"signed"`)))
		})
	}
}
