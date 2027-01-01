package protocolcodec

import (
	"bytes"
	"errors"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

const redactedPayload = "EmwKAhgB...opaque=="

// Anthropic to Anthropic keeps a redacted thinking block byte-for-byte, in a
// request history and in a buffered reply, as signed thinking already does.
func TestRedactedThinkingSurvivesAnthropicToAnthropic(t *testing.T) {
	engine := NewBuiltinEngine()
	requestBody := []byte(`{"model":"m","max_tokens":2048,"thinking":{"type":"enabled","budget_tokens":1024},` +
		`"messages":[{"role":"user","content":"hi"},` +
		`{"role":"assistant","content":[{"type":"redacted_thinking","data":"` + redactedPayload + `"},{"type":"text","text":"x"}]},` +
		`{"role":"user","content":"y"}]}`)
	request, envelope, _, err := engine.DecodeRequest(llmprotocol.AnthropicMessagesV1, requestBody)
	if err != nil {
		t.Fatalf("DecodeRequest() error = %v", err)
	}
	block := request.Messages[1].Content[0]
	if block.Kind != llmprotocol.ContentReasoning || block.Reasoning != llmprotocol.ReasoningScopeRedacted ||
		block.Signature != redactedPayload || block.Text != "" {
		t.Fatalf("decoded redacted block = %+v", block)
	}
	if !llmprotocol.RequiredCapabilities(request).Supports(llmprotocol.CapabilityReasoningSignature) {
		t.Fatal("redacted reasoning must require the reasoning-signature capability")
	}
	encoded, err := engine.EncodeRequest(llmprotocol.AnthropicMessagesV1, request, envelope)
	if err != nil {
		t.Fatalf("EncodeRequest() error = %v", err)
	}
	if !bytes.Contains(encoded.Body, []byte(`"type":"redacted_thinking"`)) ||
		!bytes.Contains(encoded.Body, []byte(redactedPayload)) {
		t.Fatalf("request wire = %s", encoded.Body)
	}

	responseBody := []byte(`{"id":"msg_1","type":"message","role":"assistant","model":"m",` +
		`"content":[{"type":"redacted_thinking","data":"` + redactedPayload + `"},{"type":"text","text":"hello"}],` +
		`"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`)
	result, err := engine.TranslateResponse(llmprotocol.AnthropicMessagesV1, llmprotocol.AnthropicMessagesV1, responseBody, nil)
	if err != nil {
		t.Fatalf("TranslateResponse() error = %v", err)
	}
	if !bytes.Contains(result.Body, []byte(`"type":"redacted_thinking"`)) ||
		bytes.Count(result.Body, []byte(redactedPayload)) != 1 || !bytes.Contains(result.Body, []byte("hello")) {
		t.Fatalf("response wire = %s", result.Body)
	}
}

// A client of another API can't carry a redacted block, and neither can a backend of
// one. Where the operator accepts the loss of signatures the block stays out, whole and
// streamed, and the loss is reported. Elsewhere it is refused.
func TestRedactedThinkingStaysOutOfOpenAIFormats(t *testing.T) {
	history := `{"model":"m","max_tokens":64,"messages":[{"role":"user","content":"Look."},` +
		`{"role":"assistant","content":[{"type":"redacted_thinking","data":"` + redactedPayload + `"}]},` +
		`{"role":"assistant","content":[{"type":"redacted_thinking","data":"` + redactedPayload + `"},{"type":"thinking","thinking":"Hm.","signature":"c2ln"},{"type":"text","text":"I looked."}]},` +
		`{"role":"user","content":"And?"}]}`
	reply := `{"id":"msg_1","type":"message","role":"assistant","model":"m",` +
		`"content":[{"type":"redacted_thinking","data":"` + redactedPayload + `"},{"type":"thinking","thinking":"Hm.","signature":"c2ln"},{"type":"redacted_thinking","data":"` + redactedPayload + `"},{"type":"text","text":"Yes."}],` +
		`"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`
	for _, target := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1} {
		t.Run(string(target), func(t *testing.T) {
			_, err := NewBuiltinEngine().TranslateRequest(llmprotocol.AnthropicMessagesV1, target, []byte(history), nil)
			assertUnsupportedCapability(t, err)
			_, err = NewBuiltinEngine().TranslateResponse(llmprotocol.AnthropicMessagesV1, target, []byte(reply), nil)
			assertUnsupportedCapability(t, err)
			_, err = translateRedactedStream(t, NewBuiltinEngine(), target, "")
			assertUnsupportedCapability(t, err)

			accepts := signatureOptInEngine(t)
			request, _, _, err := accepts.DecodeRequest(llmprotocol.AnthropicMessagesV1, []byte(history))
			require.NoError(t, err)
			request.Messages = append(request.Messages, llmprotocol.Message{Role: llmprotocol.RoleSystem, ReasoningEffort: "high"})
			projected, diagnostics := llmprotocol.ProjectReasoningSignatures(request, target)
			require.Len(t, diagnostics, 1)
			require.Len(t, projected.Messages, 4, "a message with nothing but the block goes, and no other without content")
			require.Equal(t, []string{"Hm.", "I looked."}, contentTexts(projected.Messages[1].Content))
			require.Len(t, request.Messages[2].Content, 3, "the client's request changed")
			require.False(t, llmprotocol.RequiredCapabilities(projected).Supports(llmprotocol.CapabilityReasoningSignature))

			whole, err := accepts.TranslateResponse(llmprotocol.AnthropicMessagesV1, target, []byte(reply), nil)
			require.NoError(t, err)
			require.True(t, hasDiagnostic(whole.Diagnostics, "reasoning.signature", llmprotocol.DiagnosticApproximated))
			_, err = accepts.TranslateResponse(llmprotocol.AnthropicMessagesV1, target, []byte(strings.Replace(reply, `,{"type":"text","text":"Yes."}`, "", 1)), nil)
			require.NoError(t, err)
			_, err = accepts.TranslateResponse(llmprotocol.AnthropicMessagesV1, target, []byte(`{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[{"type":"redacted_thinking","data":"`+redactedPayload+`"}],"stop_reason":"max_tokens","usage":{"input_tokens":1,"output_tokens":1}}`), nil)
			require.NoError(t, err, "a reply that the limit cut has nothing else")
			for _, estimate := range []string{"", redactedEstimate} {
				streamed, err := translateRedactedStream(t, accepts, target, estimate)
				require.NoError(t, err)
				for _, wire := range []string{string(whole.Body), streamed} {
					require.NotContains(t, wire, redactedPayload)
					require.Contains(t, wire, "Yes.")
				}
				decoded, _, err := accepts.DecodeResponseStream(target, []byte(streamed), llmprotocol.StreamContext{PublicModel: "m"})
				require.NoError(t, err)
				require.Len(t, decoded.Output, 1, "no empty item stands for the block")
			}
		})
	}
}

func contentTexts(contents []llmprotocol.Content) (texts []string) {
	for _, content := range contents {
		texts = append(texts, content.Text)
	}
	return texts
}

// redactedEstimate is what can follow a redacted block on Claude 5.6.
const redactedEstimate = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"\",\"estimated_tokens\":50}}\n\n"

func translateRedactedStream(t *testing.T, engine *Engine, target llmprotocol.WireFormat, estimate string) (string, error) {
	t.Helper()
	stream, err := engine.NewStream(llmprotocol.AnthropicMessagesV1, target, llmprotocol.StreamContext{PublicModel: "m"})
	require.NoError(t, err)
	frames, events, diagnostics, err := stream.Push([]byte(strings.Replace(redactedStream, "event: content_block_stop\n", estimate+"event: content_block_stop\n", 1)))
	if err != nil {
		return "", err
	}
	require.Equal(t, target != llmprotocol.AnthropicMessagesV1, hasDiagnostic(diagnostics, "reasoning.signature", llmprotocol.DiagnosticApproximated))
	final, _, _, err := stream.Finalize(nil)
	for _, event := range events {
		require.False(t, target != llmprotocol.AnthropicMessagesV1 && event.ItemIndex == 0 && event.Type == llmprotocol.EventOutputItemStarted, "the Router keeps no trace of it either")
	}
	return string(joinFrames(append(frames, final...))), err
}

const redactedStream = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"response_1\",\"model\":\"model\",\"usage\":{\"input_tokens\":1,\"output_tokens\":0}}}\n\n" +
	"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"redacted_thinking\",\"data\":\"" + redactedPayload + "\"}}\n\n" +
	"event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n" +
	"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n" +
	"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"Yes.\"}}\n\n" +
	"event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":1}\n\n" +
	"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":3}}\n\n" +
	"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"

// A Messages client gets the block as it is, whether or not Anthropic says how much is
// behind it.
func TestRedactedThinkingStreamsToAMessagesClient(t *testing.T) {
	for _, estimate := range []string{"", redactedEstimate} {
		streamed, err := translateRedactedStream(t, NewBuiltinEngine(), llmprotocol.AnthropicMessagesV1, estimate)
		require.NoError(t, err)
		for _, part := range []string{`"type":"redacted_thinking"`, redactedPayload, "Yes.", "message_stop"} {
			require.Contains(t, streamed, part)
		}
		require.NotContains(t, streamed, "signature_delta", "the block has its state at its start")
	}
	_, err := translateRedactedStream(t, NewBuiltinEngine(), llmprotocol.AnthropicMessagesV1, strings.Replace(redactedEstimate, `"thinking":""`, `"thinking":"words"`, 1))
	require.ErrorContains(t, err, "stream_reasoning_scope_mismatch", "a redacted block has none")
}

// Nor does an estimate say anything of another block. It still shows a client of another
// API that the model is at work.
func TestAnEstimateOfThinkingIsASignOfLife(t *testing.T) {
	stream, err := NewBuiltinEngine().NewStream(llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIChatV1, llmprotocol.StreamContext{PublicModel: "m"})
	require.NoError(t, err)
	start, _, _ := strings.Cut(redactedStream, "event: content_block_stop")
	_, _, _, err = stream.Push([]byte(strings.Replace(start, `"type":"redacted_thinking","data":"`+redactedPayload+`"`, `"type":"thinking","thinking":"","signature":""`, 1)))
	require.NoError(t, err)
	frames, _, _, err := stream.Push([]byte(redactedEstimate))
	require.NoError(t, err)
	require.Contains(t, string(joinFrames(frames)), `"reasoning_content":""`)
}

func assertUnsupportedCapability(t *testing.T, err error) {
	t.Helper()
	var protocolError *llmprotocol.ProtocolError
	if !errors.As(err, &protocolError) || protocolError.Code != "unsupported_capability" {
		t.Fatalf("error = %v, want unsupported_capability", err)
	}
}

// A buffered reply decoded first and then streamed (cache replay and synthetic
// producers take this path) must keep the redacted block. neutralResponseEvents
// puts the opaque data on its own item-start event so the encoder never needs
// to stream a signature delta into a redacted block.
func TestRedactedThinkingBufferedDecodeThenStream(t *testing.T) {
	engine := NewBuiltinEngine()
	responseBody := []byte(`{"id":"msg_1","type":"message","role":"assistant","model":"m",` +
		`"content":[{"type":"redacted_thinking","data":"` + redactedPayload + `"},{"type":"text","text":"hello"}],` +
		`"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`)
	response, _, _, err := engine.DecodeResponse(llmprotocol.AnthropicMessagesV1, responseBody)
	if err != nil {
		t.Fatalf("DecodeResponse() error = %v", err)
	}
	wire, _, err := engine.EncodeResponseStream(
		llmprotocol.AnthropicMessagesV1, response,
		llmprotocol.StreamContext{Context: t.Context(), PublicModel: response.Model},
	)
	if err != nil {
		t.Fatalf("EncodeResponseStream() error = %v", err)
	}
	if !bytes.Contains(wire, []byte(`"type":"redacted_thinking"`)) ||
		!bytes.Contains(wire, []byte(redactedPayload)) ||
		!bytes.Contains(wire, []byte("hello")) {
		t.Fatalf("replayed stream lost the redacted block or answer: %s", wire)
	}
	if bytes.Contains(wire, []byte(`"signature_delta"`)) {
		t.Fatal("a redacted block must not emit a synthetic signature delta: " + string(wire))
	}
	// The replayed stream decodes back to the same redacted block, not plain
	// reasoning, so the capability gate still refuses it for Chat/Responses.
	replayed, _, err := engine.DecodeResponseStream(
		llmprotocol.AnthropicMessagesV1, wire,
		llmprotocol.StreamContext{Context: t.Context(), PublicModel: response.Model},
	)
	if err != nil {
		t.Fatalf("DecodeResponseStream() error = %v\n%s", err, wire)
	}
	var redactedFound bool
	for _, output := range replayed.Output {
		for _, block := range output.Content {
			if block.Reasoning == llmprotocol.ReasoningScopeRedacted {
				redactedFound = true
				if block.Signature != redactedPayload {
					t.Fatalf("replayed redacted payload = %q, want %q", block.Signature, redactedPayload)
				}
			}
		}
	}
	if !redactedFound {
		t.Fatalf("replayed stream lost the redacted scope: %+v", replayed.Output)
	}
}

// A signed thinking block after a redacted one must not join the redacted
// group: the redacted block has no delta, so a mixed group asks the encoder to
// stream a signature into it and fails. Buffered decode then stream of this
// order is a valid Anthropic-to-Anthropic replay.
func TestRedactedThinkingFollowedBySignedThinkingReplays(t *testing.T) {
	engine := NewBuiltinEngine()
	const signedPayload = "signed-opaque-payload"
	responseBody := []byte(`{"id":"msg_1","type":"message","role":"assistant","model":"m",` +
		`"content":[{"type":"redacted_thinking","data":"` + redactedPayload + `"},` +
		`{"type":"thinking","thinking":"consider","signature":"` + signedPayload + `"},` +
		`{"type":"text","text":"answer"}],` +
		`"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`)
	response, _, _, err := engine.DecodeResponse(llmprotocol.AnthropicMessagesV1, responseBody)
	if err != nil {
		t.Fatalf("DecodeResponse() error = %v", err)
	}
	wire, _, err := engine.EncodeResponseStream(
		llmprotocol.AnthropicMessagesV1, response,
		llmprotocol.StreamContext{Context: t.Context(), PublicModel: response.Model},
	)
	if err != nil {
		t.Fatalf("EncodeResponseStream() error = %v", err)
	}
	if !bytes.Contains(wire, []byte(`"type":"redacted_thinking"`)) ||
		!bytes.Contains(wire, []byte(redactedPayload)) ||
		!bytes.Contains(wire, []byte(signedPayload)) ||
		!bytes.Contains(wire, []byte("answer")) {
		t.Fatalf("replayed stream lost a block: %s", wire)
	}
	if bytes.Contains(wire, []byte(`"signature_delta":"`+redactedPayload)) {
		t.Fatal("a redacted block must not emit a synthetic signature delta: " + string(wire))
	}
	replayed, _, err := engine.DecodeResponseStream(
		llmprotocol.AnthropicMessagesV1, wire,
		llmprotocol.StreamContext{Context: t.Context(), PublicModel: response.Model},
	)
	if err != nil {
		t.Fatalf("DecodeResponseStream() error = %v\n%s", err, wire)
	}
	var redactedFound, signedFound bool
	for _, output := range replayed.Output {
		for _, block := range output.Content {
			if block.Reasoning == llmprotocol.ReasoningScopeRedacted && block.Signature == redactedPayload {
				redactedFound = true
			}
			if block.Signature == signedPayload {
				signedFound = true
			}
		}
	}
	if !redactedFound || !signedFound {
		t.Fatalf("replayed stream lost the redacted or signed block: redacted=%v signed=%v: %+v", redactedFound, signedFound, replayed.Output)
	}
}
