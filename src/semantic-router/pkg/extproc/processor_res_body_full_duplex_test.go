package extproc

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	http_ext "github.com/envoyproxy/go-control-plane/envoy/extensions/filters/http/ext_proc/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
)

// runFullDuplexResponse delivers msgs to the Router as a gateway that
// negotiated FULL_DUPLEX_STREAMED response bodies, and returns every reply.
func runFullDuplexResponse(t *testing.T, router *OpenAIRouter, ctx *RequestContext, msgs ...*ext_proc.ProcessingRequest) []*ext_proc.ProcessingResponse {
	t.Helper()
	stream := NewMockStream(nil)
	msgs[0].ProtocolConfig = &ext_proc.ProtocolConfiguration{
		RequestBodyMode:  http_ext.ProcessingMode_FULL_DUPLEX_STREAMED,
		ResponseBodyMode: http_ext.ProcessingMode_FULL_DUPLEX_STREAMED,
	}
	for _, msg := range msgs {
		require.NoError(t, router.handleProcessRequest(stream, msg, ctx))
	}
	return stream.Responses
}

func fullDuplexResponseHeaders(contentType string, encoding string) *ext_proc.ProcessingRequest {
	headers := upstreamReplyHeaders(200, contentType, encoding, 0)
	return &ext_proc.ProcessingRequest{Request: headers}
}

func fullDuplexResponseBody(part []byte, endOfStream bool) *ext_proc.ProcessingRequest {
	return &ext_proc.ProcessingRequest{Request: &ext_proc.ProcessingRequest_ResponseBody{
		ResponseBody: &ext_proc.HttpBody{Body: part, EndOfStream: endOfStream},
	}}
}

func fullDuplexResponseTrailers() *ext_proc.ProcessingRequest {
	return &ext_proc.ProcessingRequest{Request: &ext_proc.ProcessingRequest_ResponseTrailers{
		ResponseTrailers: &ext_proc.HttpTrailers{},
	}}
}

// streamedParts returns the streamed body replies after the header reply, and
// what the client receives from them.
func streamedParts(t *testing.T, replies []*ext_proc.ProcessingResponse) ([]*ext_proc.StreamedBodyResponse, string) {
	t.Helper()
	var client bytes.Buffer
	var parts []*ext_proc.StreamedBodyResponse
	for i, reply := range replies {
		body := reply.GetResponseBody()
		if body == nil {
			continue
		}
		common := body.GetResponse()
		streamed := common.GetBodyMutation().GetStreamedResponse()
		require.NotNil(t, streamed, "body reply %d must carry a streamed_response: %v", i, reply)
		assert.Nil(t, common.GetHeaderMutation(), "body reply %d: header mutations have no effect in full duplex", i)
		client.Write(streamed.GetBody())
		parts = append(parts, streamed)
	}
	return parts, client.String()
}

func mutationSetValue(mutation *ext_proc.HeaderMutation, name string) string {
	for _, option := range mutation.GetSetHeaders() {
		if option.GetHeader().GetKey() == name {
			if raw := option.GetHeader().GetRawValue(); len(raw) > 0 {
				return string(raw)
			}
			return option.GetHeader().GetValue()
		}
	}
	return ""
}

func TestFullDuplexResponseStreamsSSEParts(t *testing.T) {
	format := llmprotocol.OpenAIChatV1
	parts := streamOf(format, benignAnswer)
	router := &OpenAIRouter{}
	ctx := &RequestContext{Headers: map[string]string{}, TraceContext: t.Context()}
	streamingClient(ctx, format)

	msgs := []*ext_proc.ProcessingRequest{fullDuplexResponseHeaders("text/event-stream", "")}
	for i, part := range parts {
		msgs = append(msgs, fullDuplexResponseBody(part, i == len(parts)-1))
	}
	replies := runFullDuplexResponse(t, router, ctx, msgs...)

	require.Len(t, replies, len(parts)+1, "one reply per message")
	require.NotNil(t, replies[0].GetResponseHeaders())
	assert.Nil(t, replies[0].GetModeOverride(), "no mode_override applies to a full-duplex response")
	streamed, client := streamedParts(t, replies)
	require.Len(t, streamed, len(parts))
	for i, part := range streamed {
		assert.Equal(t, i == len(streamed)-1, part.GetEndOfStream(), "part %d end_of_stream", i)
	}
	assert.Equal(t, streamedThroughUnguarded(t, format, parts), client)
	assert.True(t, ctx.responseComplete)
}

// A streamed part larger than one reply should carry goes back in several
// bounded streamed_response replies, since its headers are already out.
func TestFullDuplexResponseSplitsALargeStreamedPart(t *testing.T) {
	format := llmprotocol.OpenAIChatV1
	delta := `data: {"id":"response_1","model":"source-model","choices":[{"index":0,"delta":{"content":"` + strings.Repeat("a", 200<<10) + `"}}]}` + "\n\n"
	parts := append([][]byte{[]byte(delta)}, streamOf(format, benignAnswer)...)
	ctx := &RequestContext{Headers: map[string]string{}, TraceContext: t.Context()}
	streamingClient(ctx, format)

	msgs := []*ext_proc.ProcessingRequest{fullDuplexResponseHeaders("text/event-stream", "")}
	for i, part := range parts {
		msgs = append(msgs, fullDuplexResponseBody(part, i == len(parts)-1))
	}
	replies := runFullDuplexResponse(t, &OpenAIRouter{}, ctx, msgs...)

	streamed, client := streamedParts(t, replies)
	require.Greater(t, len(streamed), len(parts))
	for i, part := range streamed {
		assert.LessOrEqual(t, len(part.GetBody()), fullDuplexResponseChunkBytes, "part %d", i)
		assert.Equal(t, i == len(streamed)-1, part.GetEndOfStream(), "part %d end_of_stream", i)
	}
	assert.Equal(t, streamedThroughUnguarded(t, format, parts), client)
}

func TestFullDuplexResponseReadsJSONWhole(t *testing.T) {
	reply := extProcResponseFixture(llmprotocol.OpenAIChatV1)
	identity := runBufferedReply(t, &OpenAIRouter{}, looperTransportContext(llmprotocol.OpenAIChatV1, false), 200, reply, "")
	compressed := gzipBytes(t, reply)
	half := len(compressed) / 2
	ctx := looperTransportContext(llmprotocol.OpenAIChatV1, false)

	stream := NewMockStream(nil)
	router := &OpenAIRouter{}
	first := fullDuplexResponseHeaders("application/json", "gzip")
	first.ProtocolConfig = &ext_proc.ProtocolConfiguration{ResponseBodyMode: http_ext.ProcessingMode_FULL_DUPLEX_STREAMED}
	for _, msg := range []*ext_proc.ProcessingRequest{
		first,
		fullDuplexResponseBody(compressed[:half], false),
		fullDuplexResponseBody(compressed[half:], false),
	} {
		require.NoError(t, router.handleProcessRequest(stream, msg, ctx))
	}
	require.Empty(t, stream.Responses, "the header reply waits for the whole body")

	require.NoError(t, router.handleProcessRequest(stream, fullDuplexResponseBody(nil, true), ctx))
	replies := stream.Responses
	require.Len(t, replies, 2)
	headerMutation := replies[0].GetResponseHeaders().GetResponse().GetHeaderMutation()
	require.NotNil(t, replies[0].GetResponseHeaders())
	assert.Contains(t, headerMutation.GetRemoveHeaders(), "content-encoding",
		"the body stage's header changes travel on the held header reply")
	assert.Contains(t, headerMutation.GetRemoveHeaders(), "content-length")
	streamed, client := streamedParts(t, replies)
	require.Len(t, streamed, 1)
	assert.True(t, streamed[0].GetEndOfStream())
	assert.Equal(t, string(identity.clientBody), client)
	assert.True(t, ctx.responseComplete)
}

func TestFullDuplexResponseReadsAClientJSONAnswerWhole(t *testing.T) {
	reply := extProcResponseFixture(llmprotocol.OpenAIChatV1)
	newContext := func() *RequestContext {
		return &RequestContext{
			Headers: map[string]string{}, TraceContext: t.Context(),
			SourceFormat: llmprotocol.OpenAIChatV1, TargetFormat: llmprotocol.OpenAIChatV1,
		}
	}
	buffered := runBufferedReply(t, &OpenAIRouter{}, newContext(), 200, reply, "")
	ctx := newContext()
	replies := runFullDuplexResponse(t, &OpenAIRouter{}, ctx,
		fullDuplexResponseHeaders("application/json", ""),
		fullDuplexResponseBody(reply[:20], false),
		fullDuplexResponseBody(reply[20:], true),
	)

	require.Len(t, replies, 2)
	require.NotNil(t, replies[0].GetResponseHeaders())
	_, client := streamedParts(t, replies)
	assert.Equal(t, string(buffered.clientBody), client)
	assert.True(t, json.Valid([]byte(client)))
}

// A response the header phase already answered, as a fallback does, ends
// there: body messages the gateway sent before that answer reach no phase.
func TestFullDuplexResponseAnsweredAtItsHeadersReadsNoBody(t *testing.T) {
	router, _ := setupFallbackTestRouter(t, fallback.DefaultEnabledPolicy())
	ctx := testFallbackRequestContext("model-primary", []string{"model-primary", "model-fallback-1"})
	calls := 0
	router.fallbackCaller = func(context.Context, string, []byte, map[string]string) ([]byte, int, error) {
		calls++
		return extProcResponseFixture(llmprotocol.OpenAIChatV1), http.StatusOK, nil
	}

	replies := runFullDuplexResponse(t, router, ctx,
		&ext_proc.ProcessingRequest{Request: upstreamReplyHeaders(503, "application/json", "", 0)},
		fullDuplexResponseBody([]byte(`{"error":{"message":"primary overloaded"}}`), true),
		fullDuplexResponseTrailers(),
	)

	require.Len(t, replies, 1, "only the header phase's immediate response")
	require.NotNil(t, replies[0].GetImmediateResponse())
	assert.Equal(t, 1, calls)
}

func TestFullDuplexResponseTrailersEndTheBody(t *testing.T) {
	t.Run("streamed", func(t *testing.T) {
		format := llmprotocol.OpenAIChatV1
		parts := streamOf(format, benignAnswer)
		ctx := &RequestContext{Headers: map[string]string{}, TraceContext: t.Context()}
		streamingClient(ctx, format)
		msgs := []*ext_proc.ProcessingRequest{fullDuplexResponseHeaders("text/event-stream", "")}
		for _, part := range parts {
			msgs = append(msgs, fullDuplexResponseBody(part, false))
		}
		replies := runFullDuplexResponse(t, &OpenAIRouter{}, ctx, append(msgs, fullDuplexResponseTrailers())...)

		require.NotNil(t, replies[len(replies)-1].GetResponseTrailers(), "trailers are answered last")
		streamed, client := streamedParts(t, replies)
		for i, part := range streamed {
			assert.False(t, part.GetEndOfStream(), "part %d: trailers end the stream, not a body part", i)
		}
		assert.Equal(t, streamedThroughUnguarded(t, format, parts), client)
		assert.True(t, ctx.responseComplete)
	})
	t.Run("json", func(t *testing.T) {
		reply := extProcResponseFixture(llmprotocol.OpenAIChatV1)
		ctx := looperTransportContext(llmprotocol.OpenAIChatV1, false)
		replies := runFullDuplexResponse(t, &OpenAIRouter{}, ctx,
			fullDuplexResponseHeaders("application/json", ""),
			fullDuplexResponseBody(reply, false),
			fullDuplexResponseTrailers(),
		)

		require.Len(t, replies, 3)
		require.NotNil(t, replies[0].GetResponseHeaders())
		require.NotNil(t, replies[2].GetResponseTrailers())
		streamed, _ := streamedParts(t, replies)
		require.Len(t, streamed, 1)
		assert.False(t, streamed[0].GetEndOfStream())
		assert.True(t, ctx.responseComplete)
	})
	t.Run("without a body", func(t *testing.T) {
		ctx := looperTransportContext(llmprotocol.OpenAIChatV1, false)
		replies := runFullDuplexResponse(t, &OpenAIRouter{}, ctx,
			fullDuplexResponseHeaders("application/json", ""),
			fullDuplexResponseTrailers(),
		)

		require.Len(t, replies, 2)
		require.NotNil(t, replies[0].GetResponseHeaders())
		require.NotNil(t, replies[1].GetResponseTrailers())
	})
	t.Run("after the last body part", func(t *testing.T) {
		reply := extProcResponseFixture(llmprotocol.OpenAIChatV1)
		ctx := looperTransportContext(llmprotocol.OpenAIChatV1, false)
		replies := runFullDuplexResponse(t, &OpenAIRouter{}, ctx,
			fullDuplexResponseHeaders("application/json", ""),
			fullDuplexResponseBody(reply, true),
			fullDuplexResponseTrailers(),
		)

		require.Len(t, replies, 3, "the body is read once")
		require.NotNil(t, replies[2].GetResponseTrailers())
	})
}

func TestFullDuplexResponseOverTheLimitIsRefused(t *testing.T) {
	limit := responseGuardHoldLimit
	t.Cleanup(func() { responseGuardHoldLimit = limit })
	reply := extProcResponseFixture(llmprotocol.OpenAIChatV1)
	responseGuardHoldLimit = len(reply) - 1
	ctx := looperTransportContext(llmprotocol.OpenAIChatV1, false)

	replies := runFullDuplexResponse(t, &OpenAIRouter{}, ctx,
		fullDuplexResponseHeaders("application/json", ""),
		fullDuplexResponseBody(reply[:10], false),
		fullDuplexResponseBody(reply[10:], false),
		fullDuplexResponseBody(nil, true),
	)

	require.Len(t, replies, 1, "an immediate response replaces the held header reply")
	immediate := replies[0].GetImmediateResponse()
	require.NotNil(t, immediate)
	assert.EqualValues(t, 502, immediate.GetStatus().GetCode())
}

// A body read whole must fit in the one ExtProc message that carries it back.
func TestFullDuplexResponseOverTheMessageLimitIsRefused(t *testing.T) {
	router := &OpenAIRouter{Config: &config.RouterConfig{}}
	router.Config.Looper.GRPCMaxMsgSizeMB = 1
	ctx := looperTransportContext(llmprotocol.OpenAIChatV1, false)
	part := []byte(strings.Repeat(" ", 600<<10))

	replies := runFullDuplexResponse(t, router, ctx,
		fullDuplexResponseHeaders("application/json", ""),
		fullDuplexResponseBody(part, false),
		fullDuplexResponseBody(part, true),
	)

	require.Len(t, replies, 1)
	immediate := replies[0].GetImmediateResponse()
	require.NotNil(t, immediate)
	assert.EqualValues(t, 502, immediate.GetStatus().GetCode())
}

// The smallest message limit still carries an ordinary answer.
func TestFullDuplexResponseFitsTheSmallestMessageLimit(t *testing.T) {
	router := &OpenAIRouter{Config: &config.RouterConfig{}}
	router.Config.Looper.GRPCMaxMsgSizeMB = 1
	reply := extProcResponseFixture(llmprotocol.OpenAIChatV1)
	ctx := looperTransportContext(llmprotocol.OpenAIChatV1, false)

	replies := runFullDuplexResponse(t, router, ctx,
		fullDuplexResponseHeaders("application/json", ""),
		fullDuplexResponseBody(reply, true),
	)

	require.Len(t, replies, 2)
	require.NotNil(t, replies[0].GetResponseHeaders())
}

// A body that fits the limit on the wire but not once decoded is refused
// before the held header reply goes out.
func TestFullDuplexResponseDecodedOverTheMessageLimitIsRefused(t *testing.T) {
	router := &OpenAIRouter{Config: &config.RouterConfig{}}
	router.Config.Looper.GRPCMaxMsgSizeMB = 1
	reply := bytes.Replace(extProcResponseFixture(llmprotocol.OpenAIChatV1), []byte("hello"), bytes.Repeat([]byte("a"), 2<<20), 1)
	compressed := gzipBytes(t, reply)
	require.Less(t, len(compressed), router.fullDuplexResponseLimit())
	ctx := looperTransportContext(llmprotocol.OpenAIChatV1, false)

	openReplay(t, router, ctx, "public-model", "all")

	replies := runFullDuplexResponse(t, router, ctx,
		fullDuplexResponseHeaders("application/json", "gzip"),
		fullDuplexResponseBody(compressed, true),
	)

	require.Len(t, replies, 1, "an immediate response replaces the held header reply")
	immediate := replies[0].GetImmediateResponse()
	require.NotNil(t, immediate)
	assert.EqualValues(t, 502, immediate.GetStatus().GetCode())
	requireReplayEnd(t, router, ctx, routerreplay.LifecycleFailed, "upstream_invalid_response", http.StatusBadGateway)
}

// An answer refused for the size of its reply leaves no trace of being
// delivered: no cache entry, and a replay record of the 502 the client got.
func TestFullDuplexResponseRefusedForItsSizeKeepsNoAnswer(t *testing.T) {
	small := extProcResponseFixture(llmprotocol.OpenAIChatV1)
	large := bytes.Replace(small, []byte("hello"), bytes.Repeat([]byte("a"), 2<<20), 1)
	for name, tc := range map[string]struct {
		reply  []byte
		status int
		state  string
		reason string
	}{
		"fits":                   {small, http.StatusOK, routerreplay.LifecycleCompleted, "response_complete"},
		"decoded over the limit": {large, http.StatusBadGateway, routerreplay.LifecycleFailed, "upstream_invalid_response"},
	} {
		t.Run(name, func(t *testing.T) {
			cache, router, decision := cacheRouterForDecision(config.Decision{
				Name:      "cache-decision",
				ModelRefs: []config.ModelRef{{Model: "test"}},
				Plugins: []config.DecisionPlugin{{
					Type:          config.DecisionPluginResponseCache,
					Configuration: config.MustStructuredPayload(map[string]interface{}{"enabled": true}),
				}},
			})
			router.Config.Looper.GRPCMaxMsgSizeMB = 1
			ctx := withSelectedDecision(&RequestContext{
				RequestID: "req-1", RequestModel: "test", RequestQuery: "hello", TraceContext: t.Context(),
				SourceFormat: llmprotocol.OpenAIChatV1, TargetFormat: llmprotocol.OpenAIChatV1,
				SemanticRequest: testNeutralRequest("test", "hello"),
			}, decision)
			openReplay(t, router, ctx, "test", decision.Name)

			replies := runFullDuplexResponse(t, router, ctx,
				fullDuplexResponseHeaders("application/json", "gzip"),
				fullDuplexResponseBody(gzipBytes(t, tc.reply), true),
			)

			if tc.status == http.StatusOK {
				require.Len(t, replies, 2)
				require.NotNil(t, replies[0].GetResponseHeaders())
			} else {
				require.Len(t, replies, 1)
				assert.EqualValues(t, tc.status, replies[0].GetImmediateResponse().GetStatus().GetCode())
			}
			assert.Equal(t, tc.status == http.StatusOK, cache.addEntryCalled || cache.updateCalled, "cache write")
			requireReplayEnd(t, router, ctx, tc.state, tc.reason, tc.status)
		})
	}
}

func TestFullDuplexResponseHoldsAGuardedStream(t *testing.T) {
	server, _ := newHallucinationDecider([]string{"450 meters"}, false)
	router, ctx := newHallucinationSignalRouter(t, server, groundedGuard(config.ResponseGuardAnnotate, true, ""))
	streamingClient(ctx, llmprotocol.OpenAIChatV1)
	parts := streamOf(llmprotocol.OpenAIChatV1, hallucinationAnswer)

	msgs := []*ext_proc.ProcessingRequest{fullDuplexResponseHeaders("text/event-stream", "")}
	for i, part := range parts {
		msgs = append(msgs, fullDuplexResponseBody(part, i == len(parts)-1))
	}
	replies := runFullDuplexResponse(t, router, ctx, msgs...)

	require.NotNil(t, replies[0].GetResponseHeaders())
	assert.Nil(t, replies[0].GetModeOverride())
	warnings := mutationSetValue(replies[0].GetResponseHeaders().GetResponse().GetHeaderMutation(), headers.VSRWarnings)
	assert.Contains(t, warnings, headers.WarningHallucination, "the guard's headers travel on the held header reply")
	require.Len(t, replies, 2, "the held parts reach the client with the guard's answer")
	streamed, client := streamedParts(t, replies)
	assert.True(t, streamed[0].GetEndOfStream())
	assert.Contains(t, chatStreamContent(client), "[Hallucination Warning]")
}

// A guarded stream held past the message limit is refused before the held
// header reply goes out.
func TestFullDuplexResponseGuardedStreamOverTheMessageLimitIsRefused(t *testing.T) {
	server, _ := newHallucinationDecider([]string{"450 meters"}, false)
	router, ctx := newHallucinationSignalRouter(t, server, groundedGuard(config.ResponseGuardAnnotate, true, ""))
	router.Config.Looper.GRPCMaxMsgSizeMB = 1
	startResponseStageReplay(t, router, ctx)
	streamingClient(ctx, llmprotocol.OpenAIChatV1)
	delta := `data: {"id":"response_1","model":"source-model","choices":[{"index":0,"delta":{"content":"` + strings.Repeat("a", 64<<10) + `"}}]}` + "\n\n"
	var parts [][]byte
	for range 20 {
		parts = append(parts, []byte(delta))
	}
	parts = append(parts, streamOf(llmprotocol.OpenAIChatV1, hallucinationAnswer)...)

	msgs := []*ext_proc.ProcessingRequest{fullDuplexResponseHeaders("text/event-stream", "")}
	for i, part := range parts {
		msgs = append(msgs, fullDuplexResponseBody(part, i == len(parts)-1))
	}
	replies := runFullDuplexResponse(t, router, ctx, msgs...)

	require.Len(t, replies, 1, "an immediate response replaces the held header reply")
	immediate := replies[0].GetImmediateResponse()
	require.NotNil(t, immediate)
	assert.EqualValues(t, 502, immediate.GetStatus().GetCode())
	requireReplayEnd(t, router, ctx, routerreplay.LifecycleFailed, "upstream_invalid_response", http.StatusBadGateway)
}

func TestBufferedResponseKeepsItsReplies(t *testing.T) {
	stream := NewMockStream(nil)
	ctx := &RequestContext{Headers: map[string]string{}, TraceContext: t.Context()}
	streamingClient(ctx, llmprotocol.OpenAIChatV1)
	headers := fullDuplexResponseHeaders("text/event-stream", "")
	headers.ProtocolConfig = &ext_proc.ProtocolConfiguration{
		RequestBodyMode:  http_ext.ProcessingMode_FULL_DUPLEX_STREAMED,
		ResponseBodyMode: http_ext.ProcessingMode_BUFFERED,
	}
	require.NoError(t, (&OpenAIRouter{}).handleProcessRequest(stream, headers, ctx))

	require.Len(t, stream.Responses, 1)
	assert.Equal(t, http_ext.ProcessingMode_STREAMED, stream.Responses[0].GetModeOverride().GetResponseBodyMode())
}
