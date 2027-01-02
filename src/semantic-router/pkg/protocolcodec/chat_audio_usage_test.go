package protocolcodec

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

const audioUsageField = "usage.completion_tokens_details.audio_tokens"

func chatAudioUsageBody(detail string) []byte {
	return []byte(fmt.Sprintf(`{"id":"chatcmpl-audio","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":40,"total_tokens":50,"completion_tokens_details":{"reasoning_tokens":4%s}}}`, detail))
}

func outputAudioCount(t *testing.T, body []byte) *int64 {
	t.Helper()
	var wire struct {
		Usage struct {
			Details struct {
				Audio *int64 `json:"audio_tokens"`
			} `json:"completion_tokens_details"`
		} `json:"usage"`
	}
	require.NoError(t, json.Unmarshal(body, &wire))
	return wire.Usage.Details.Audio
}

func audioUsageLosses(diagnostics llmprotocol.Diagnostics) []llmprotocol.Diagnostic {
	var found []llmprotocol.Diagnostic
	for _, diagnostic := range diagnostics {
		if strings.HasSuffix(diagnostic.Field, audioUsageField) {
			found = append(found, diagnostic)
		}
	}
	return found
}

func TestChatOutputAudioUsageRoundTrip(t *testing.T) {
	for _, test := range []struct {
		name, detail string
		want         *int64
	}{
		{name: "known", detail: `,"audio_tokens":30`, want: llmprotocol.Int64(30)},
		{name: "explicit_zero", detail: `,"audio_tokens":0`, want: llmprotocol.Int64(0)},
		{name: "unknown"},
	} {
		t.Run(test.name, func(t *testing.T) {
			body := chatAudioUsageBody(test.detail)
			engine := NewBuiltinEngine()
			replayed, err := engine.TranslateResponse(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, body, nil)
			require.NoError(t, err)
			require.Equal(t, body, replayed.Body)
			require.Empty(t, audioUsageLosses(replayed.Diagnostics))
			require.Equal(t, test.want, replayed.Response.Usage.OutputAudio.Value)
			if test.want != nil {
				require.Equal(t, llmprotocol.UsageAuthoritative, replayed.Response.Usage.OutputAudio.Provenance)
			}
			require.EqualValues(t, 40, *replayed.Response.Usage.OutputTotal.Value)
			require.EqualValues(t, 36, *replayed.Response.Usage.OutputOther.Value)
			rewritten, err := engine.TranslateResponse(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, body, func(response *llmprotocol.Response) error {
				response.Model = "public"
				return nil
			})
			require.NoError(t, err)
			require.Contains(t, string(rewritten.Body), `"model":"public"`)
			require.Equal(t, test.want, outputAudioCount(t, rewritten.Body))
			require.Empty(t, audioUsageLosses(rewritten.Diagnostics))
			for _, target := range []llmprotocol.WireFormat{llmprotocol.OpenAIResponsesV1, llmprotocol.AnthropicMessagesV1} {
				translated, err := engine.TranslateResponse(llmprotocol.OpenAIChatV1, target, body, nil)
				require.NoError(t, err)
				losses := audioUsageLosses(translated.Diagnostics)
				if test.want == nil || *test.want == 0 {
					require.Empty(t, losses)
				} else {
					require.Len(t, losses, 1)
					require.Equal(t, llmprotocol.DiagnosticDropped, losses[0].Action)
					require.Equal(t, target, losses[0].Target)
				}
			}
		})
	}
}

func TestChatOutputAudioUsageInStream(t *testing.T) {
	for _, test := range []struct {
		name, detail string
		want         *int64
	}{
		{name: "known", detail: `,"audio_tokens":30`, want: llmprotocol.Int64(30)},
		{name: "explicit_zero", detail: `,"audio_tokens":0`, want: llmprotocol.Int64(0)},
		{name: "unknown"},
	} {
		t.Run(test.name, func(t *testing.T) {
			stream := []byte(
				"data: {\"id\":\"r\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hello\"},\"finish_reason\":null}]}\n\n" +
					"data: {\"id\":\"r\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n" +
					`data: {"id":"r","model":"m","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":40,"total_tokens":50,"completion_tokens_details":{"reasoning_tokens":4` + test.detail + "}}}\n\ndata: [DONE]\n\n")
			for _, target := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, llmprotocol.AnthropicMessagesV1} {
				t.Run(string(target), func(t *testing.T) {
					engine := NewBuiltinEngine()
					translator, err := engine.NewStream(llmprotocol.OpenAIChatV1, target, llmprotocol.StreamContext{
						Context: t.Context(), PublicModel: "public", Options: llmprotocol.StreamOptions{IncludeUsage: boolPointer(true)},
					})
					require.NoError(t, err)
					frames, _, diagnostics, err := translator.Push(stream)
					require.NoError(t, err)
					final, _, finalDiagnostics, err := translator.Finalize(nil)
					require.NoError(t, err)
					body := bytes.Join(append(frames, final...), nil)
					losses := audioUsageLosses(append(diagnostics, finalDiagnostics...))
					if target == llmprotocol.OpenAIChatV1 && test.want != nil {
						require.Contains(t, string(body), fmt.Sprintf(`"audio_tokens":%d`, *test.want))
					} else {
						require.NotContains(t, string(body), `"audio_tokens"`)
					}
					if target == llmprotocol.OpenAIChatV1 || test.want == nil || *test.want == 0 {
						require.Empty(t, losses)
					} else {
						require.Len(t, losses, 1)
						require.Equal(t, target, losses[0].Target)
					}
				})
			}
		})
	}
}

// An upstream may send an audio usage snapshot before the last usage frame,
// then omit the detail from its later aggregate. The earlier evidence remains.
func TestChatOutputAudioUsageRetainsEarlierStreamDetail(t *testing.T) {
	stream := []byte(`data: {"id":"r","model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"hello"},"finish_reason":null}]}

data: {"id":"r","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: {"id":"r","model":"m","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":40,"total_tokens":50,"completion_tokens_details":{"reasoning_tokens":4,"audio_tokens":30}}}

data: {"id":"r","model":"m","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":40,"total_tokens":50,"completion_tokens_details":{"reasoning_tokens":4}}}

data: [DONE]

`)
	engine := NewBuiltinEngine()
	translated, err := engine.NewStream(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, llmprotocol.StreamContext{Context: t.Context(), Options: llmprotocol.StreamOptions{IncludeUsage: boolPointer(true)}})
	require.NoError(t, err)
	frames, events, diagnostics, err := translated.Push(stream)
	require.NoError(t, err)
	final, finalEvents, finalDiagnostics, err := translated.Finalize(nil)
	require.NoError(t, err)
	body := bytes.Join(append(frames, final...), nil)
	require.Contains(t, string(body), `"audio_tokens":30`)
	require.Empty(t, audioUsageLosses(append(diagnostics, finalDiagnostics...)))
	for _, event := range append(events, finalEvents...) {
		if event.Type == llmprotocol.EventResponseCompleted {
			require.EqualValues(t, 30, *event.Usage.OutputAudio.Value)
			return
		}
	}
	t.Fatal("no completed event")
}

func TestChatOutputAudioUsageRejectsNegativeCount(t *testing.T) {
	_, _, _, err := NewBuiltinEngine().DecodeResponse(llmprotocol.OpenAIChatV1, chatAudioUsageBody(`,"audio_tokens":-1`))
	var failure *llmprotocol.ProtocolError
	require.ErrorAs(t, err, &failure)
	require.Equal(t, "negative_usage", failure.Code)
}
