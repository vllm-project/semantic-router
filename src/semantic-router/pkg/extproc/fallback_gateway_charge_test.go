package extproc

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

// gatewayChargeModels: limited-model refuses every call with a 429 and no
// usage, and openrouter-model, an OpenRouter backend, streams the OpenRouter
// stream fixture.
const gatewayChargeModels = `    - name: limited-model
      provider_model_id: limited-model
      api_format: openai
      backend_refs: [{name: fake-limited, endpoint: BACKEND, protocol: http, provider: vllm}]
    - name: openrouter-model
      provider_model_id: openrouter-model
      api_format: openai
      pricing: {currency: USD, prompt_per_1m: 2.0, completion_per_1m: 10.0}
      backend_refs: [{name: fake-openrouter, endpoint: BACKEND, protocol: http, provider: openrouter}]
`

const gatewayChargeSignals = `        - {name: gatewaycharge, operator: OR, keywords: ["GATEWAYCHARGE"], case_sensitive: true}
`

const gatewayChargeDecisions = `      - name: gatewaycharge
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: gatewaycharge}]}
        modelRefs: [{model: limited-model}, {model: openrouter-model}]
        fallback: {enabled: true, max_attempts: 2, retryable_status_codes: [429]}
`

func withGatewayCharge(cfg string) string {
	cfg = strings.Replace(cfg, "entrypoints:\n", strings.ReplaceAll(gatewayChargeModels, "BACKEND", servedBackendAddress(cfg))+"entrypoints:\n", 1)
	return strings.Replace(cfg, "    decisions:\n      - name: block\n", gatewayChargeSignals+"    decisions:\n"+gatewayChargeDecisions+"      - name: block\n", 1)
}

// A marker in a request's last message changes how openrouter-model sends
// the fixture: with its usage.cost set to zero or left out, or ended between
// its two stop chunks, before the one that carries usage, by closing the
// stream or by dropping the connection. Without one it is sent whole, through
// [DONE].
const (
	openRouterZeroCost = "__openrouter_zero_cost__"
	openRouterNoCost   = "__openrouter_no_cost__"
	openRouterClosed   = "__openrouter_closed__"
	openRouterCut      = "__openrouter_cut__"
)

// writeRateLimited refuses a call as a rate limit does: a 429 with no usage.
func writeRateLimited(w http.ResponseWriter) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusTooManyRequests)
	_, _ = w.Write([]byte(`{"error":{"message":"rate limited","type":"rate_limit_exceeded"}}`))
}

// writeOpenRouterStream streams the OpenRouter fixture as the marker in the
// request's last message says.
func writeOpenRouterStream(w http.ResponseWriter, body map[string]any) {
	fixture, err := os.ReadFile("../protocolcodec/testdata/contracts/openrouter-chat-stream-in.json")
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	last := ""
	if messages, _ := body["messages"].([]any); len(messages) > 0 {
		encoded, _ := json.Marshal(messages[len(messages)-1])
		last = string(encoded)
	}
	text := string(fixture)
	switch {
	case strings.Contains(last, openRouterZeroCost):
		text = strings.Replace(text, `"cost": 0.00014,`, `"cost": 0,`, 1)
	case strings.Contains(last, openRouterNoCost):
		text = strings.Replace(text, `"cost": 0.00014,`, "", 1)
	}
	var stream struct {
		Chunks []json.RawMessage `json:"chunks"`
	}
	if err := json.Unmarshal([]byte(text), &stream); err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	closed, cut := strings.Contains(last, openRouterClosed), strings.Contains(last, openRouterCut)
	chunks := stream.Chunks
	if closed || cut {
		chunks = chunks[:2]
	}
	w.Header().Set("Content-Type", "text/event-stream")
	for _, chunk := range chunks {
		var compact bytes.Buffer
		_ = json.Compact(&compact, chunk)
		_, _ = fmt.Fprintf(w, "data: %s\n\n", compact.Bytes())
	}
	w.(http.Flusher).Flush()
	if cut {
		panic(http.ErrAbortHandler)
	}
	if !closed {
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	}
}

// fallbackExecution is the attempts a record's fallback outcome audits.
func fallbackExecution(t *testing.T, record routerreplay.RoutingRecord) fallback.ExecutionRecord {
	t.Helper()
	outcomes := fallbackOutcomes(record)
	require.Len(t, outcomes, 1)
	var execution fallback.ExecutionRecord
	require.NoError(t, json.Unmarshal([]byte(outcomes[0].Metadata["execution_record"]), &execution))
	return execution
}

func credits(amount float64) *float64 { return &amount }

func requireReportedCharge(t *testing.T, want, got *float64, unit string) {
	t.Helper()
	if want == nil {
		require.Nil(t, got, "a charge the gateway did not report was recorded")
		require.Empty(t, unit)
		return
	}
	require.NotNil(t, got, "the gateway's charge was lost")
	require.Equal(t, *want, *got)
	require.Equal(t, llmprotocol.ChargeUnitCredits, unit)
}

// A fallback chain whose first call a gateway refused with a 429 and no
// usage, and whose second streamed the OpenRouter fixture, keeps the two
// attempts apart. The second attempt and the request carry OpenRouter's
// charge once, in credits, with the request's 13 tokens once: a charge of
// zero stays zero, a missing one is not reported, never the upstream
// inference cost in its place, and a stream that ended before its usage has
// no charge, no usage and no cost. The 429's unknown cost erases none of
// that, and leaves the request, and the run it belongs to, partly priced at
// best and claiming no saving. A stream that closed before its usage still
// settles, so its record says it leaves out the 429; one whose connection
// dropped ends the chain unsettled, with no cost at all. The client never
// receives the charge.
func TestFallbackRecordsEachAttemptsReportedChargeOnce(t *testing.T) {
	for _, tc := range []struct {
		name    string
		marker  string
		charge  *float64
		tokens  int
		settled bool
	}{
		{name: "through_done", charge: credits(0.00014), tokens: 13, settled: true},
		{name: "zero_cost", marker: openRouterZeroCost, charge: credits(0), tokens: 13, settled: true},
		{name: "no_cost", marker: openRouterNoCost, tokens: 13, settled: true},
		{name: "closed_after_first_stop", marker: openRouterClosed, settled: true},
		{name: "cut_after_first_stop", marker: openRouterCut},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := newServedModelHarness(t, withGatewayCharge)
			call := h.send(t, "/v1/chat/completions", chatBody("GATEWAYCHARGE say hello "+tc.marker, `,"stream":true`))
			require.Equal(t, []string{"limited-model", "openrouter-model"}, call.called)
			for _, field := range []string{`"cost":`, `"total_cost":`, `"upstream_inference_cost":`} {
				require.NotContains(t, string(call.body), field, "the client received the gateway's charge")
			}

			execution := fallbackExecution(t, call.record)
			evidence, err := json.Marshal(map[string]any{
				"attempts": execution.Attempts, "usage_summary": execution.UsageSummary,
				"actual_cost": call.record.ActualCost, "currency": call.record.Currency, "cost_accounting": call.record.CostAccounting,
			})
			require.NoError(t, err)
			t.Logf("Replay: %s", evidence)
			require.Len(t, execution.Attempts, 2)
			limited, served := execution.Attempts[0], execution.Attempts[1]
			require.Equal(t, "limited-model", limited.Model)
			require.Equal(t, http.StatusTooManyRequests, limited.StatusCode)
			require.True(t, limited.Discarded)
			require.Nil(t, limited.Cost, "the 429's unknown cost was recorded")
			require.Nil(t, limited.ReportedCharge)
			require.Zero(t, limited.TotalTokens)
			require.Equal(t, "openrouter-model", served.Model)
			require.Equal(t, tc.tokens, served.TotalTokens)
			require.Equal(t, tc.tokens, execution.UsageSummary.BillableTotalTokens)
			requireReportedCharge(t, tc.charge, served.ReportedCharge, served.ReportedChargeUnit)

			require.Nil(t, call.record.CostSavings, "a cost that leaves out the 429 claimed a saving")
			coverage := buildRouterReplayAggregateCostSummary([]routerreplay.RoutingRecord{call.record}).Coverage
			require.Zero(t, coverage.PricedRecords, "the request reads as fully priced")
			run := newReplayRunBuilder("gateway-charge")
			run.add(call.record)
			summary, _ := run.build()
			require.Equal(t, 1, summary.Cost.UnpricedRecords, "the run reads as fully priced")
			accounting := call.record.CostAccounting
			if tc.tokens == 0 {
				require.Nil(t, served.Cost, "a stream that ended before its usage was given a cost")
				require.Nil(t, call.record.ActualCost, "a stream that ended before its usage was given a cost")
				require.Nil(t, call.record.TotalTokens)
			}
			if !tc.settled {
				require.True(t, accounting == nil || accounting.ReportedCharge == nil && accounting.CostSource == "", "%+v", accounting)
				return
			}
			require.NotNil(t, accounting, "the record does not say it leaves out the 429")
			require.Equal(t, 1, accounting.UnpricedAttempts)
			requireReportedCharge(t, tc.charge, accounting.ReportedCharge, accounting.ReportedChargeUnit)
			if tc.tokens == 0 {
				require.Equal(t, store.UnpricedNoUsage, accounting.UnpricedReason)
				return
			}
			// The usage at the model's rates stays the call's cost, in USD,
			// beside the charge in credits: 9 prompt and 4 completion tokens.
			const priced = (9*2.0 + 4*10.0) / 1e6
			require.NotNil(t, served.Cost)
			require.InDelta(t, priced, *served.Cost, 1e-12)
			require.Equal(t, "USD", served.Currency)
			require.Equal(t, store.CostSourcePriced, served.CostSource)
			require.NotNil(t, call.record.ActualCost)
			require.InDelta(t, priced, *call.record.ActualCost, 1e-12)
			require.Equal(t, store.CostSourcePriced, accounting.CostSource)
			require.Equal(t, store.UnpricedFallbackAttempt, accounting.BaselineUnavailable)
			require.Equal(t, 1, coverage.PartlyPricedRecords)
			require.Equal(t, 1, coverage.UnpricedReasons[store.UnpricedFallbackAttempt])
		})
	}
}

// The response-phase fallback calls its candidate, an OpenRouter backend,
// buffered: the attempt that answered keeps OpenRouter's charge in credits
// beside its priced cost, and the 429 before it is the attempt whose cost is
// unknown.
func TestResponsePhaseFallbackRecordsTheCandidatesReportedCharge(t *testing.T) {
	policy := fallback.DefaultEnabledPolicy()
	policy.RetryableStatusCodes = []int{http.StatusTooManyRequests}
	router, cfg := setupFallbackTestRouter(t, policy)
	params := cfg.ModelConfig["model-fallback-1"]
	params.Pricing = config.ModelPricing{Currency: "USD", PromptPer1M: 2, CompletionPer1M: 10}
	cfg.ModelConfig["model-fallback-1"] = params
	cfg.ProviderProfiles["prof-openrouter"] = config.ProviderProfile{Type: "openrouter", BaseURL: "http://127.0.0.1:8002"}
	cfg.VLLMEndpoints[1].ProviderProfileName = "prof-openrouter"
	reply, err := os.ReadFile("../protocolcodec/testdata/contracts/openrouter-chat-response-in.json")
	require.NoError(t, err)
	router.fallbackCaller = func(context.Context, string, []byte, map[string]string) ([]byte, int, error) {
		return reply, http.StatusOK, nil
	}
	ctx := testFallbackRequestContext("model-primary", []string{"model-primary", "model-fallback-1"})
	ctx.UpstreamStatusCode = http.StatusTooManyRequests

	require.NotNil(t, router.maybeExecuteFallback([]byte(`{"error":{"message":"rate limited"}}`), true, ctx).GetImmediateResponse())
	attempts := ctx.FallbackRecord.Attempts
	require.Len(t, attempts, 2)
	require.Equal(t, http.StatusTooManyRequests, attempts[0].StatusCode)
	require.Nil(t, attempts[0].Cost)
	require.Nil(t, attempts[0].ReportedCharge)
	requireReportedCharge(t, credits(0.00014), attempts[1].ReportedCharge, attempts[1].ReportedChargeUnit)
	require.NotNil(t, attempts[1].Cost)
	require.InDelta(t, (9*2.0+4*10.0)/1e6, *attempts[1].Cost, 1e-12)
	require.Equal(t, store.CostSourcePriced, attempts[1].CostSource)
	require.Equal(t, 1, unpricedFallbackAttempts(ctx))
}
