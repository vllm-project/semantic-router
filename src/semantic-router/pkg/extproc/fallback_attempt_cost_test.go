package extproc

import (
	"context"
	"net/http"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

// The calls a chain made before the candidate whose answer is settled count
// as unpriced whatever path the response then takes, such as a response guard
// blocking the candidate's answer. The native gateway's candidate is never
// one of them, before or after its attempt closes as a failure: its cost is
// the request's. Its refused answer is, once another vendor answers in its
// place. A call that got no reply charged nothing, and a chain no candidate
// answered settles no candidate's answer.
func TestUnpricedFallbackAttemptsFollowTheChainNotTheResponsePath(t *testing.T) {
	failed := fallback.AttemptOutcome{Model: "a", StatusCode: http.StatusTooManyRequests, Discarded: true}
	served := fallback.AttemptOutcome{Model: "b", StatusCode: http.StatusOK}
	unreachable := fallback.AttemptOutcome{Model: "a", StatusCode: http.StatusServiceUnavailable, LocalReply: true, Discarded: true}
	timedOut := fallback.AttemptOutcome{Model: "c", Discarded: true}
	rejected := fallback.AttemptOutcome{Model: "b", StatusCode: http.StatusBadGateway, Discarded: true}
	cut := fallback.AttemptOutcome{Model: "b", StatusCode: http.StatusOK, ErrorMessage: "upstream_invalid_response", Discarded: true}
	refused := fallback.AttemptOutcome{Model: "b", StatusCode: http.StatusOK, ErrorMessage: refusedAttemptMessage, Discarded: true}
	otherVendor := fallback.AttemptOutcome{Model: "c", StatusCode: http.StatusOK}
	for _, tc := range []struct {
		name     string
		attempts []fallback.AttemptOutcome
		path     string
		// nativeAnswer is how many attempts the chain had recorded when the
		// native gateway's candidate sent its headers; inFlight keeps its
		// response pending.
		nativeAnswer int
		inFlight     bool
		want         int
	}{
		{name: "answer the guard blocked", attempts: []fallback.AttemptOutcome{failed, served}, path: headers.ResponsePathBlocked, want: 1},
		{name: "native candidate in flight", attempts: []fallback.AttemptOutcome{failed}, path: headers.ResponsePathFallback, nativeAnswer: 1, inFlight: true, want: 1},
		{name: "native candidate whose answer was cut", attempts: []fallback.AttemptOutcome{failed, cut}, path: headers.ResponsePathFallback, nativeAnswer: 1, want: 1},
		{name: "native candidate's refusal answered by another vendor", attempts: []fallback.AttemptOutcome{failed, refused, otherVendor}, path: headers.ResponsePathFallback, nativeAnswer: 1, inFlight: true, want: 2},
		{name: "no reply", attempts: []fallback.AttemptOutcome{unreachable, timedOut, served}, path: headers.ResponsePathFallback},
		{name: "no candidate answered", attempts: []fallback.AttemptOutcome{failed, rejected}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := &RequestContext{
				ResponsePath:         tc.path,
				FallbackRecord:       &fallback.ExecutionRecord{Attempts: tc.attempts},
				nativeFallbackAnswer: tc.nativeAnswer,
			}
			if tc.inFlight {
				ctx.nativeFallbackResponse = &nativeFallbackResponse{}
			}
			require.Equal(t, tc.want, unpricedFallbackAttempts(ctx))
		})
	}
}

// The attempt that served the response is priced from its own usage, as a
// Looper hop's call is, whether or not the request settled a cost of its own.
func TestTheServedAttemptIsPricedFromItsOwnUsage(t *testing.T) {
	count := func(value int64) llmprotocol.TokenCount {
		return llmprotocol.TokenCount{Value: llmprotocol.Int64(value), Provenance: llmprotocol.UsageAuthoritative}
	}
	router := &OpenAIRouter{Config: &config.RouterConfig{BackendModels: config.BackendModels{ModelConfig: map[string]config.ModelParams{
		"b": {Pricing: config.ModelPricing{Currency: "usd", PromptPer1M: 2, CompletionPer1M: 10}},
	}}}}
	usage := llmprotocol.Usage{
		State: llmprotocol.UsageAvailable, InputTotal: count(9), OutputTotal: count(4), Total: count(13),
	}
	attempt := fallback.AttemptOutcome{Model: "b"}
	router.noteAttemptCost(&attempt, usage)
	require.NotNil(t, attempt.Cost)
	require.InDelta(t, (9*2.0+4*10.0)/1e6, *attempt.Cost, 1e-12)
	require.Equal(t, "USD", attempt.Currency)

	unreported := fallback.AttemptOutcome{Model: "b"}
	router.noteAttemptCost(&unreported, llmprotocol.Usage{State: llmprotocol.UsageUnavailable})
	require.Nil(t, unreported.Cost, "a call that reported no usage was given a cost")
}

// A settled answer that counts a second call, as one that replaced an empty
// filtered stream does, is the attempt's usage; a stream cut short has only
// what it reported.
func TestTheServedAttemptsUsageIsWhatTheRouterSettled(t *testing.T) {
	streamed := llmprotocol.Usage{State: llmprotocol.UsageAvailable, Total: llmprotocol.TokenCount{Value: llmprotocol.Int64(13)}}
	settled := llmprotocol.Usage{State: llmprotocol.UsageAvailable, Total: llmprotocol.TokenCount{Value: llmprotocol.Int64(26)}}
	ctx := &RequestContext{
		SemanticStreamState: &semanticResponseStreamState{usage: streamed},
		SemanticResponse:    &llmprotocol.Response{Usage: settled},
		StreamingComplete:   true,
	}
	require.Equal(t, int64(26), *settledAttemptUsage(ctx).Total.Value)
	ctx.StreamingAborted = true
	require.Equal(t, int64(13), *settledAttemptUsage(ctx).Total.Value)
}

// A settled answer without usage still writes its accounting when failed
// fallback attempts left calls of unknown cost, so the record says what it
// misses; without them a record without usage keeps nothing, as before.
func TestARecordWithoutUsageKeepsItsUnpricedAttempts(t *testing.T) {
	for _, unpriced := range []int{0, 1} {
		memory := store.NewMemoryStore(10, 0)
		id, err := memory.Add(context.Background(), store.Record{})
		require.NoError(t, err)
		router := &OpenAIRouter{Config: &config.RouterConfig{}, ReplayRecorder: routerreplay.NewRecorder(memory)}
		router.updateRouterReplayUsageCost(&RequestContext{RouterReplayID: id}, routerreplay.UsageCost{
			CostAccounting: &store.CostAccounting{UnpricedReason: store.UnpricedNoUsage, UnpricedAttempts: unpriced},
		})
		record, _, err := memory.Get(context.Background(), id)
		require.NoError(t, err)
		if unpriced == 0 {
			require.Nil(t, record.CostAccounting)
			continue
		}
		require.NotNil(t, record.CostAccounting)
		require.Equal(t, 1, record.CostAccounting.UnpricedAttempts)
	}
}

// A native candidate whose answer settled and then failed, refused by a
// response guard or cut short, is discarded, yet the request's cost is its
// call's: its attempt keeps that cost, and the 503 before it keeps none.
func TestANativeCandidateWhoseSettledAnswerFailedKeepsItsCost(t *testing.T) {
	session := nativeFallbackSession(t, fallback.DefaultEnabledPolicy(), "model-primary", "model-fallback-1")
	params := session.router.Config.ModelConfig["model-fallback-1"]
	params.Pricing = config.ModelPricing{Currency: "USD", PromptPer1M: 2, CompletionPer1M: 10}
	session.router.Config.ModelConfig["model-fallback-1"] = params
	ctx := session.ctx
	step, err := session.Fallback().Next(context.Background(), failedWith(http.StatusServiceUnavailable, "unavailable"))
	require.NoError(t, err)
	require.NotNil(t, step.Call)
	session.fallback.beginResponse(http.StatusOK)
	count := func(value int64) llmprotocol.TokenCount {
		return llmprotocol.TokenCount{Value: llmprotocol.Int64(value), Provenance: llmprotocol.UsageAuthoritative}
	}
	ctx.SemanticResponse = &llmprotocol.Response{Usage: llmprotocol.Usage{
		State: llmprotocol.UsageAvailable, InputTotal: count(9), OutputTotal: count(4), Total: count(13),
	}}
	require.Equal(t, 1, unpricedFallbackAttempts(ctx))

	session.router.finishNativeFallbackResponse(ctx, "policy_blocked")
	attempts := ctx.FallbackRecord.Attempts
	require.Len(t, attempts, 2)
	require.Nil(t, attempts[0].Cost)
	require.True(t, attempts[1].Discarded)
	require.NotNil(t, attempts[1].Cost, "the attempt whose answer the request paid for lost its cost")
	require.InDelta(t, (9*2.0+4*10.0)/1e6, *attempts[1].Cost, 1e-12)
}
