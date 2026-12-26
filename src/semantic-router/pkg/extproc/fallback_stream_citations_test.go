package extproc

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"testing"

	typev3 "github.com/envoyproxy/go-control-plane/envoy/type/v3"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

// The primary answers 503 and the fallback candidate returns ASCII text close
// to 1 MiB for a streaming request. Every frame of the candidate's own stream
// fits; the response guard's note then pushes the one text frame over the
// 1 MiB SSE frame limit, so the handler sends the text in deltas of 64 KiB. The
// client still reads one text block with the note once and each citation once.
func TestFallbackCandidateStreamInDeltasKeepsCitationsOnce(t *testing.T) {
	chatReply := func(text string, start int) []byte {
		return []byte(fmt.Sprintf(`{"id":"chatcmpl-fallback","object":"chat.completion","created":1234567890,"model":"model-fallback-1",`+
			`"choices":[{"index":0,"message":{"role":"assistant","content":%q,"annotations":[{"type":"url_citation","url_citation":`+
			`{"url":"https://example.com","title":"Paris","start_index":%d,"end_index":%d}}]},"finish_reason":"stop"}],`+
			`"usage":{"prompt_tokens":10,"completion_tokens":100,"total_tokens":110}}`, text, start, start+5))
	}
	messagesReply := func(text, citations string) []byte {
		return []byte(fmt.Sprintf(`{"id":"msg_fallback","type":"message","role":"assistant","model":"model-fallback-2",`+
			`"content":[{"type":"text","text":%q%s}],"stop_reason":"end_turn","stop_sequence":null,`+
			`"usage":{"input_tokens":10,"output_tokens":100}}`, text, citations))
	}
	// Close enough to 1 MiB that the note does not fit in the frame with it.
	early, late, short := longFallbackText(375, 10), longFallbackText(375, 70000), longFallbackText(200, 10)
	const searchCitation = `[{"type":"web_search_result_location","url":"https://example.com","title":"Paris","encrypted_index":"abc","cited_text":"Paris"}]`

	for _, tc := range []struct {
		name      string
		client    llmprotocol.WireFormat
		model     string
		text      string
		candidate []byte
		// marker counts the citations on the wire; cited is how many the
		// answer has, and offsets how many of them are URL citations with
		// offsets into the text.
		marker  string
		cited   int
		offsets int
		// blocks is how many text blocks a Messages stream opens, and listed
		// how many of them it opens with a list of citations, as it opens a
		// cited block that is sent in one delta.
		blocks int
		listed int
	}{
		{
			name: "Chat, cited in the first delta", client: llmprotocol.OpenAIChatV1, model: "model-fallback-1",
			text: early, candidate: chatReply(early, 10), marker: `"type":"url_citation"`, cited: 1, offsets: 1,
		},
		{
			name: "Chat, cited in a later delta", client: llmprotocol.OpenAIChatV1, model: "model-fallback-1",
			text: late, candidate: chatReply(late, 70000), marker: `"type":"url_citation"`, cited: 1, offsets: 1,
		},
		{
			name: "Messages, cited by a search", client: llmprotocol.AnthropicMessagesV1, model: "model-fallback-2",
			text: short, candidate: messagesReply(short, `,"citations":`+searchCitation), marker: `"type":"citations_delta"`, cited: 1, blocks: 1, listed: 1,
		},
		{
			name: "Messages, not cited", client: llmprotocol.AnthropicMessagesV1, model: "model-fallback-2",
			text: short, candidate: messagesReply(short, ""), marker: `"type":"citations_delta"`, blocks: 1,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			router, _ := setupFallbackTestRouter(t, fallback.DefaultEnabledPolicy())
			ctx := testFallbackRequestContext("model-primary", []string{"model-primary", tc.model})
			ctx.SourceFormat = tc.client
			ctx.UpstreamStatusCode = 503
			ctx.ExpectStreamingResponse = true
			ctx.SemanticRequest.Stream = true
			usage := tc.client == llmprotocol.OpenAIChatV1
			ctx.SemanticRequest.StreamOptions.IncludeUsage = &usage
			ctx.VSRSelectedDecision = responseGuardDecision(groundedGuard(config.ResponseGuardAnnotate, true, ""))
			router.fallbackCaller = func(_ context.Context, model string, _ []byte, _ map[string]string) ([]byte, int, error) {
				if model == tc.model {
					return tc.candidate, http.StatusOK, nil
				}
				return nil, http.StatusInternalServerError, errors.New("unexpected model")
			}

			immediate := router.handleUpstreamTransportError([]byte("upstream 503"), ctx).GetImmediateResponse()
			if immediate == nil || immediate.GetStatus().GetCode() != typev3.StatusCode_OK {
				if ctx.FallbackRecord != nil {
					for _, attempt := range ctx.FallbackRecord.Attempts {
						t.Logf("attempt on %s: discarded=%t error=%q", attempt.Model, attempt.Discarded, attempt.ErrorMessage)
					}
				}
				t.Fatalf("the handler returns no fallback answer; selected model %q", ctx.VSRSelectedModel)
			}
			require.Equal(t, tc.model, ctx.VSRSelectedModel)
			body := immediate.GetBody()
			engine := protocolcodec.NewBuiltinEngine()
			require.NoError(t, engine.ValidateEncodedResponse(body, true))
			require.Contains(t, string(body), `"model":"`+tc.model+`"`)
			require.Equal(t, 1, strings.Count(string(body), "[Unverified Response]"), "the note is in the stream once")
			require.Equal(t, tc.cited, strings.Count(string(body), tc.marker), "citations on the wire")
			if usage {
				// The client asked for the usage chunk, and the second stream has it.
				require.Equal(t, 1, strings.Count(string(body), `"usage":{"prompt_tokens":10,"completion_tokens":100,"total_tokens":110`))
			}

			// One frame could not hold the text, which is the candidate's with
			// the note before it: it went out in deltas of 64 KiB and a rest.
			held := answerTextBlocks(t, *ctx.SemanticResponse)
			require.Len(t, held, 1)
			require.True(t, strings.HasPrefix(held[0].Text, "[Unverified Response]"))
			require.True(t, strings.HasSuffix(held[0].Text, "\n\n"+tc.text))
			deltas, blocks, listed := streamTextDeltas(t, body)
			require.Len(t, deltas, 16)
			for index, delta := range deltas[:15] {
				require.Len(t, delta, 64*1024, "text delta %d", index)
			}
			require.Equal(t, held[0].Text, strings.Join(deltas, ""))
			require.Equal(t, tc.blocks, blocks, "text blocks the stream opens")
			require.Equal(t, tc.listed, listed, "blocks opened with a list of citations")

			// The client reads the block the Router holds, citations included.
			read, _, err := engine.DecodeResponseStream(tc.client, body, llmprotocol.StreamContext{
				Context: t.Context(), Source: tc.client, Target: tc.client, PublicModel: tc.model,
			})
			require.NoError(t, err)
			got := answerTextBlocks(t, read)
			require.Len(t, got, 1, "the client reads one text block")
			require.Equal(t, held[0].Text, got[0].Text)
			require.Equal(t, held[0].Citations, got[0].Citations)
			require.Len(t, got[0].Citations, tc.offsets)
			if len(held[0].Raw) == 0 {
				require.Empty(t, got[0].Raw)
			} else {
				require.JSONEq(t, string(held[0].Raw), string(got[0].Raw))
				require.JSONEq(t, searchCitation, string(got[0].Raw))
			}
		})
	}
}

// The events that close a Responses text block repeat its whole text, so
// sending the text in several deltas does not bring those frames under the
// limit. The handler validates the second stream as it does the first, and
// gives the candidate up.
func TestFallbackCandidateStreamInDeltasIsValidatedAgain(t *testing.T) {
	candidate := []byte(fmt.Sprintf(`{"id":"chatcmpl-fallback","object":"chat.completion","created":1234567890,"model":"model-fallback-1",`+
		`"choices":[{"index":0,"message":{"role":"assistant","content":%q},"finish_reason":"stop"}],`+
		`"usage":{"prompt_tokens":10,"completion_tokens":100,"total_tokens":110}}`, longFallbackText(800, 10)))
	for _, note := range []bool{false, true} {
		t.Run(fmt.Sprintf("note %t", note), func(t *testing.T) {
			router, _ := setupFallbackTestRouter(t, fallback.DefaultEnabledPolicy())
			ctx := testFallbackRequestContext("model-primary", []string{"model-primary", "model-fallback-1"})
			ctx.SourceFormat = llmprotocol.OpenAIResponsesV1
			ctx.TraceContext = t.Context()
			store := false
			ctx.SemanticRequest.Store = &store
			state, err := router.prepareResponseObjectState(&RequestContext{TraceContext: t.Context()}, *ctx.SemanticRequest, nil)
			require.NoError(t, err)
			ctx.ResponseObjectState = state
			ctx.UpstreamStatusCode = 503
			ctx.ExpectStreamingResponse = true
			ctx.SemanticRequest.Stream = true
			ctx.VSRSelectedDecision = responseGuardDecision(groundedGuard(config.ResponseGuardAnnotate, note, ""))
			router.fallbackCaller = func(_ context.Context, _ string, _ []byte, _ map[string]string) ([]byte, int, error) {
				return candidate, http.StatusOK, nil
			}

			immediate := router.handleUpstreamTransportError([]byte("upstream 503"), ctx).GetImmediateResponse()
			delivered := immediate != nil && immediate.GetStatus().GetCode() == typev3.StatusCode_OK
			if !note {
				// Without the note every frame fits, the closing ones too.
				require.True(t, delivered, "the answer without the note is delivered")
				require.NoError(t, protocolcodec.NewBuiltinEngine().ValidateEncodedResponse(immediate.GetBody(), true))
				return
			}
			require.False(t, delivered, "a stream with a frame over the limit is not delivered")
			require.NotNil(t, ctx.FallbackRecord)
			require.Len(t, ctx.FallbackRecord.Attempts, 2, "the primary's attempt and the candidate's")
			attempt := ctx.FallbackRecord.Attempts[1]
			require.Equal(t, "model-fallback-1", attempt.Model)
			require.True(t, attempt.Discarded)
			require.Contains(t, attempt.ErrorMessage, "sse_frame_limit")
		})
	}
}

// longFallbackText is ASCII text `under` bytes short of 1 MiB with "Paris" at
// byte `start`.
func longFallbackText(under, start int) string {
	return strings.Repeat("x", start) + "Paris" + strings.Repeat("x", (1<<20)-under-start-5)
}

// streamTextDeltas reads a Chat or Messages stream as a client does: the text
// deltas in order, how many text blocks a Messages stream opens, and how many
// of them it opens with a list of citations.
func streamTextDeltas(t *testing.T, body []byte) (deltas []string, blocks, listed int) {
	t.Helper()
	for _, frame := range strings.Split(string(body), "\n\n") {
		_, data, found := strings.Cut(frame, "data: ")
		if !found || data == "[DONE]" {
			continue
		}
		var event struct {
			Type    string `json:"type"`
			Choices []struct {
				Delta struct {
					Content string `json:"content"`
				} `json:"delta"`
			} `json:"choices"`
			Delta struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"delta"`
			ContentBlock map[string]json.RawMessage `json:"content_block"`
		}
		require.NoError(t, json.Unmarshal([]byte(data), &event))
		switch {
		case len(event.Choices) == 1 && event.Choices[0].Delta.Content != "":
			deltas = append(deltas, event.Choices[0].Delta.Content)
		case event.Type == "content_block_delta" && event.Delta.Type == "text_delta":
			deltas = append(deltas, event.Delta.Text)
		case event.Type == "content_block_start" && string(event.ContentBlock["type"]) == `"text"`:
			blocks++
			if list, opens := event.ContentBlock["citations"]; opens {
				require.JSONEq(t, "[]", string(list), "a block opens with an empty list of citations")
				listed++
			}
		}
	}
	return deltas, blocks, listed
}

// answerTextBlocks is the text blocks of an answer's only choice.
func answerTextBlocks(t *testing.T, answer llmprotocol.Response) []llmprotocol.Content {
	t.Helper()
	var texts []llmprotocol.Content
	for _, item := range answer.Output {
		for _, content := range item.Content {
			if content.Kind == llmprotocol.ContentText {
				texts = append(texts, content)
			}
		}
	}
	return texts
}
