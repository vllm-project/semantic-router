package extproc

import (
	"context"
	"errors"
	"io"
	"strings"
	"testing"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	http_ext "github.com/envoyproxy/go-control-plane/envoy/extensions/filters/http/ext_proc/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/looper"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/ratelimit"
)

// tokenBudgetRouter limits user-1 to limit tokens a minute, and returns what
// that budget has left.
func tokenBudgetRouter(t *testing.T, limit int) (*OpenAIRouter, func() int64) {
	t.Helper()
	cfg := &config.RouterConfig{}
	cfg.RateLimit.Providers = []config.RateLimitProviderConfig{{
		Type:  "local-limiter",
		Rules: []config.RateLimitRule{{Name: "token-budget", Match: config.RateLimitMatch{User: "user-1"}, TokensPerUnit: limit, Unit: "minute"}},
	}}
	router := &OpenAIRouter{Config: cfg, RateLimiter: buildRateLimitResolver(cfg)}
	return router, func() int64 {
		decision, err := router.RateLimiter.Check(ratelimit.Context{UserID: "user-1"})
		require.NoError(t, err)
		return decision.Remaining
	}
}

// A stream cut short, by its client or its backend, carried tokens the provider
// generated and bills. They come off the user's token budget, or closing each
// stream just before its last event would make every answer free.
func TestAbortedStreamDebitsWhatItStreamedFromTheBudget(t *testing.T) {
	reported := func(tokens int64) llmprotocol.TokenCount {
		return llmprotocol.TokenCount{Value: llmprotocol.Int64(tokens), Provenance: llmprotocol.UsageAuthoritative}
	}
	partial := llmprotocol.Usage{State: llmprotocol.UsageAvailable, InputTotal: reported(50), OutputTotal: reported(1)}
	streamed := strings.Repeat("answer ", 400)
	for name, tc := range map[string]struct {
		text         string
		usage        llmprotocol.Usage
		minimum, max int64
	}{
		"no usage yet, as OpenAI streams it last":  {streamed, llmprotocol.Usage{}, 300, 1000},
		"Anthropic's prompt count and first token": {streamed, partial, 350, 1050},
		"nothing streamed":                         {"", llmprotocol.Usage{}, 0, 0},
	} {
		for cut, end := range map[string]func(*OpenAIRouter, *RequestContext){
			"by the client": func(router *OpenAIRouter, ctx *RequestContext) {
				require.NoError(t, router.handleProcessReceiveError(ctx, context.Canceled))
			},
			"by the backend": func(router *OpenAIRouter, ctx *RequestContext) {
				router.finalizeSemanticStreamingResponse(ctx, io.ErrUnexpectedEOF)
			},
		} {
			t.Run(name+"/"+cut, func(t *testing.T) {
				router, remaining := tokenBudgetRouter(t, 10_000)
				state := &semanticResponseStreamState{usage: tc.usage}
				if tc.text != "" {
					state.items, state.order = map[int]*semanticStreamItem{0: {textParts: map[int]*semanticTextPart{0: {text: tc.text}}}}, []int{0}
				}
				ctx := &RequestContext{
					RequestID: "req-aborted", RequestModel: "model-a", IsStreamingResponse: true,
					RateLimitCtx: &ratelimit.Context{UserID: "user-1"}, SemanticStreamState: state,
				}
				before := remaining()

				end(router, ctx)

				spent := before - remaining()
				require.GreaterOrEqual(t, spent, tc.minimum)
				require.LessOrEqual(t, spent, tc.max)
			})
		}
	}
}

// An aborted Looper stream is debited once, with the calls it made before the
// final one and what the final one streamed.
func TestAbortedLooperStreamDebitsItsCallsOnce(t *testing.T) {
	router, remaining := tokenBudgetRouter(t, 10_000)
	ctx := &RequestContext{
		RequestID: "req-aborted-looper", IsStreamingResponse: true, LooperStreamingActive: true,
		RateLimitCtx:            &ratelimit.Context{UserID: "user-1"},
		LooperIntermediateUsage: looper.TokenUsage{PromptTokens: 200, CompletionTokens: 100, TotalTokens: 300},
	}
	before := remaining()

	require.NoError(t, router.handleProcessReceiveError(ctx, context.Canceled))
	require.NoError(t, router.handleProcessReceiveError(ctx, context.Canceled))

	require.EqualValues(t, 300, before-remaining())
}

// The limiter sets the input of a report off against the estimate it admitted
// the request with. The call whose answer the Looper streams counts as well, or
// aborting it would refund what the request was charged.
func TestAbortedLooperStreamKeepsTheChargeOfItsFinalPrompt(t *testing.T) {
	reported := llmprotocol.Usage{
		State:       llmprotocol.UsageAvailable,
		InputTotal:  llmprotocol.TokenCount{Value: llmprotocol.Int64(1200), Provenance: llmprotocol.UsageAuthoritative},
		OutputTotal: llmprotocol.TokenCount{Value: llmprotocol.Int64(1), Provenance: llmprotocol.UsageAuthoritative},
	}
	for name, tc := range map[string]struct {
		usage llmprotocol.Usage
		spent int64
	}{
		"the provider reported it": {reported, 501},
		"no usage yet":             {llmprotocol.Usage{}, 300},
	} {
		t.Run(name, func(t *testing.T) {
			router, remaining := tokenBudgetRouter(t, 10_000)
			ctx := &RequestContext{
				RequestID: "req-aborted-looper", IsStreamingResponse: true, LooperStreamingActive: true,
				RateLimitCtx:            &ratelimit.Context{UserID: "user-1", TokenCount: 1000},
				LooperIntermediateUsage: looper.TokenUsage{PromptTokens: 200, CompletionTokens: 100, TotalTokens: 300},
				SemanticStreamState:     &semanticResponseStreamState{usage: tc.usage},
			}
			before := remaining()

			require.NoError(t, router.handleProcessReceiveError(ctx, context.Canceled))

			require.Equal(t, tc.spent, before-remaining())
		})
	}
}

// The provider reads the prompt of a Looper's last call as soon as it answers
// with successful headers, so the admission estimate stays charged from then on,
// next to the 300 tokens of the calls before. Before the headers it is refunded.
func TestAbortedLooperStreamKeepsItsAdmissionAfterTheHeaders(t *testing.T) {
	for name, tc := range map[string]struct {
		answered bool
		state    *semanticResponseStreamState
		spent    int64
	}{
		"before the headers":        {spent: 300},
		"after the headers":         {answered: true, spent: 1300},
		"after the first keepalive": {answered: true, state: &semanticResponseStreamState{}, spent: 1300},
	} {
		t.Run(name, func(t *testing.T) {
			router, remaining := tokenBudgetRouter(t, 10_000)
			before := remaining()
			ctx := &RequestContext{
				RequestID: "req-aborted-looper", IsStreamingResponse: tc.answered, LooperStreamingActive: true,
				LooperIntermediateUsage: looper.TokenUsage{PromptTokens: 200, CompletionTokens: 100, TotalTokens: 300},
				SemanticStreamState:     tc.state,
			}
			limitContext := ratelimit.Context{UserID: "user-1", TokenCount: 1000}
			decision, err := router.RateLimiter.Check(limitContext)
			require.NoError(t, err)
			require.Nil(t, router.finishRateLimitCheck(ctx, limitContext, decision, nil))
			require.EqualValues(t, 1000, before-remaining())

			require.NoError(t, router.handleProcessReceiveError(ctx, context.Canceled))

			require.Equal(t, tc.spent, before-remaining())
		})
	}
}

// failingSendStream fails every send from the one numbered failAt on.
type failingSendStream struct {
	*MockStream
	sends, failAt int
}

func (s *failingSendStream) Send(response *ext_proc.ProcessingResponse) error {
	if s.sends++; s.failAt > 0 && s.sends >= s.failAt {
		return errors.New("the gateway is gone")
	}
	return s.MockStream.Send(response)
}

// A stream also ends early when a reply can't be sent to the gateway. It is
// debited once, as if the client had closed it after the same chunks.
func TestStreamIsDebitedWhenASendFails(t *testing.T) {
	chunk := func(text string) *ext_proc.ProcessingRequest {
		data := `data: {"id":"chatcmpl-1","object":"chat.completion.chunk","model":"worker","choices":[{"index":0,"delta":{"role":"assistant","content":"` + text + `"}}]}` + "\n\n"
		return &ext_proc.ProcessingRequest{Request: &ext_proc.ProcessingRequest_ResponseBody{ResponseBody: &ext_proc.HttpBody{Body: []byte(data)}}}
	}
	requests := []*ext_proc.ProcessingRequest{
		headersRequest(http_ext.ProcessingMode_BUFFERED, "POST", "/v1/chat/completions", false, &core.HeaderValue{Key: headers.AuthzUserID, RawValue: []byte("user-1")}),
		bodyRequest(`{"model":"worker","stream":true,"messages":[{"role":"user","content":"hello"}]}`, true),
		{Request: looperTransportHeaders(200, "text/event-stream")},
		chunk(strings.Repeat("answer ", 200)),
		chunk(strings.Repeat("more ", 200)),
	}
	spent := func(t *testing.T, failAt int) int64 {
		limited, remaining := tokenBudgetRouter(t, 10_000)
		router := fullDuplexRoutingRouter()
		router.RateLimiter = limited.RateLimiter
		before := remaining()
		stream := &failingSendStream{MockStream: NewMockStream(requests), failAt: failAt}
		err := router.Process(stream)
		if failAt > 0 {
			require.Error(t, err)
			require.Equal(t, failAt, stream.sends)
		}
		return before - remaining()
	}

	closed := spent(t, 0)
	require.GreaterOrEqual(t, closed, int64(300))
	require.Equal(t, closed, spent(t, len(requests)))
}

// A Looper answer that ends without usage is estimated once, although the
// stream completes and the Looper settles its calls after it.
func TestLooperAnswerWithoutUsageIsDebitedOnce(t *testing.T) {
	router, remaining := tokenBudgetRouter(t, 10_000)
	state := &semanticResponseStreamState{
		terminal: true,
		items:    map[int]*semanticStreamItem{0: {completed: true, textParts: map[int]*semanticTextPart{0: {text: strings.Repeat("answer ", 400)}}}},
		order:    []int{0},
	}
	ctx := &RequestContext{
		RequestID: "req-looper", IsStreamingResponse: true, LooperStreamingActive: true,
		RateLimitCtx:            &ratelimit.Context{UserID: "user-1"},
		LooperIntermediateUsage: looper.TokenUsage{PromptTokens: 200, CompletionTokens: 100, TotalTokens: 300},
		SemanticStreamState:     state,
	}
	before := remaining()

	router.finalizeSemanticStreamingResponse(ctx, nil)

	require.NotNil(t, ctx.SemanticResponse)
	require.EqualValues(t, 300+estimateStreamedOutputTokens(state), before-remaining())
}
