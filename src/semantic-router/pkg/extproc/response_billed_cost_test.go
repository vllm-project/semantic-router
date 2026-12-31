package extproc

import (
	"context"
	"math"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

// billedCostPricing is what the Router prices both models' tokens at.
var billedCostPricing = config.ModelPricing{Currency: "USD", PromptPer1M: 2, CachedInputPer1M: extprocFloat64Ptr(0.5), CompletionPer1M: 10}

// Replies as a gateway that bills per call sends them: a GPT call on Chat
// Completions, whose usage reports no cache detail when the request carries
// tools, a Claude call on Messages with prompt cache reads, and one of Grok's, whose
// reasoning stands beside its completion tokens. priced is what their tokens cost at
// billedCostPricing, billed what the gateway charged.
var billedCostReplies = []struct {
	name, model    string
	format         llmprotocol.WireFormat
	reply, cost    string
	priced, billed float64
}{
	{
		name: "chat", model: "gpt", format: llmprotocol.OpenAIChatV1, cost: `,"total_cost":0.013`, priced: 0.023, billed: 0.013,
		reply: `{"id":"c1","object":"chat.completion","created":1,"model":"gpt","choices":[{"index":0,"message":{"role":"assistant","content":"done"},"finish_reason":"stop"}],` +
			`"usage":{"prompt_tokens":11300,"completion_tokens":40,"total_tokens":11340,"total_cost":0.013}}`,
	},
	{
		name: "messages", model: "claude", format: llmprotocol.AnthropicMessagesV1, cost: `,"total_cost":2.53e-03`, priced: 0.004064, billed: 2.53e-03,
		reply: `{"id":"msg_1","type":"message","role":"assistant","model":"claude","content":[{"type":"text","text":"done"}],"stop_reason":"end_turn","stop_sequence":null,` +
			`"usage":{"input_tokens":12,"cache_read_input_tokens":8000,"output_tokens":4,"total_cost":2.53e-03}}`,
	},
	{
		name: "reasoning beside the completion", model: "grok", format: llmprotocol.OpenAIChatV1, cost: `,"total_cost":0.0031`, priced: 0.0044, billed: 0.0031,
		reply: `{"id":"c2","object":"chat.completion","created":1,"model":"grok","choices":[{"index":0,"message":{"role":"assistant","content":"done"},"finish_reason":"stop"}],` +
			`"usage":{"prompt_tokens":1000,"completion_tokens":40,"total_tokens":1240,"completion_tokens_details":{"reasoning_tokens":200},"total_cost":0.0031}}`,
	},
}

func billedCostRouter(memory store.Storage) *OpenAIRouter {
	return &OpenAIRouter{
		Config: &config.RouterConfig{BackendModels: config.BackendModels{ModelConfig: map[string]config.ModelParams{
			"gpt": {Pricing: billedCostPricing}, "claude": {Pricing: billedCostPricing}, "grok": {Pricing: billedCostPricing},
		}}},
		ReplayRecorder: routerreplay.NewRecorder(memory),
	}
}

// decodeBilledCostReply decodes a reply as the Router receives it: buffered,
// or as the provider streams it.
func decodeBilledCostReply(t *testing.T, format llmprotocol.WireFormat, reply string, streamed bool) llmprotocol.Response {
	t.Helper()
	engine := protocolcodec.NewBuiltinEngine()
	response, _, _, err := engine.DecodeResponse(format, []byte(reply))
	if err != nil {
		t.Fatal(err)
	}
	if !streamed {
		return response
	}
	// The Router asks a Chat backend for the usage chunk of its stream.
	includeUsage := true
	streamContext := llmprotocol.StreamContext{
		Context: context.Background(), PublicModel: response.Model,
		Options: llmprotocol.StreamOptions{IncludeUsage: &includeUsage},
	}
	stream, _, err := engine.EncodeResponseStream(format, response, streamContext)
	if err != nil {
		t.Fatal(err)
	}
	response, _, err = engine.DecodeResponseStream(format, stream, streamContext)
	if err != nil {
		t.Fatal(err)
	}
	return response
}

// settleBilledCostReply settles a reply as the Router does once it ends and
// returns the request and its Replay record.
func settleBilledCostReply(t *testing.T, model string, response llmprotocol.Response, streamed bool) (*RequestContext, store.Record) {
	t.Helper()
	memory := store.NewMemoryStore(10, 0)
	id, err := memory.Add(context.Background(), store.Record{})
	if err != nil {
		t.Fatal(err)
	}
	router := billedCostRouter(memory)
	ctx := &RequestContext{RequestModel: model, RouterReplayID: id, SemanticResponse: &response}
	usage := router.takeNeutralResponseUsage(ctx)
	if streamed {
		router.reportSemanticStreamingUsage(ctx, 0, usage)
	} else {
		router.reportNonStreamingUsage(ctx, 0, usage)
	}
	record, _, err := memory.Get(context.Background(), id)
	if err != nil {
		t.Fatal(err)
	}
	return ctx, record
}

// The gateway's charge is the cost the Router reports and records, buffered
// or streamed, on Chat Completions and Messages alike; without it the tokens
// are priced as before, cache reads at their own rate.
func TestBilledCostIsTheCostTheRouterReportsAndRecords(t *testing.T) {
	for _, reply := range billedCostReplies {
		for _, billed := range []bool{true, false} {
			for _, streamed := range []bool{false, true} {
				body, want, source := reply.reply, reply.billed, store.CostSourceBilled
				if !billed {
					body = strings.Replace(body, reply.cost, "", 1)
					want, source = reply.priced, store.CostSourcePriced
				}
				name := reply.name + map[bool]string{true: " billed", false: " priced"}[billed] + map[bool]string{true: " streamed", false: " buffered"}[streamed]
				t.Run(name, func(t *testing.T) {
					response := decodeBilledCostReply(t, reply.format, body, streamed)
					ctx, record := settleBilledCostReply(t, reply.model, response, streamed)
					if !ctx.RequestCostPriced || math.Abs(ctx.RequestCost-want) > 1e-12 || ctx.RequestCostSource != source || ctx.RequestCostCurrency != "USD" {
						t.Fatalf("request cost = %v %s (%s, priced %v), want %v USD (%s)",
							ctx.RequestCost, ctx.RequestCostCurrency, ctx.RequestCostSource, ctx.RequestCostPriced, want, source)
					}
					if record.ActualCost == nil || math.Abs(*record.ActualCost-want) > 1e-12 ||
						record.CostAccounting == nil || record.CostAccounting.CostSource != source {
						t.Fatalf("Replay cost = %v (%+v), want %v (%s)", record.ActualCost, record.CostAccounting, want, source)
					}
					usage := responseUsageFromSemanticUsage(response.Usage)
					if got := sessionTurnCost(usage, billedCostRouter(store.NewMemoryStore(1, 0)).sessionTurnPricing(reply.model)); math.Abs(got-want) > 1e-12 {
						t.Fatalf("session turn cost = %v, want %v", got, want)
					}
					if reply.format == llmprotocol.AnthropicMessagesV1 &&
						(record.ProviderCache == nil || record.ProviderCache.CacheRead.Cost == nil || math.Abs(*record.ProviderCache.CacheRead.Cost-0.004) > 1e-12) {
						t.Fatalf("Claude cache accounting changed: %+v", record.ProviderCache)
					}
					if streamed {
						return
					}
					reply := buildResponseBodyContinueResponse(nil, nil)
					addResponseCostHeaders(ctx, reply)
					mutation := reply.GetResponseBody().GetResponse().GetHeaderMutation()
					if got, _ := accountingHeaderValue(mutation, headers.VSRCostSource); got != source {
						t.Fatalf("%s = %q, want %s", headers.VSRCostSource, got, source)
					}
					if got, _ := accountingHeaderValue(mutation, headers.VSRCost); got == "" || got[0] == '-' {
						t.Fatalf("%s = %q", headers.VSRCost, got)
					}
				})
			}
		}
	}
}

// A billed cost needs no pricing: it is read in USD, the Router's default
// currency, when the model has none.
func TestBilledCostOfAnUnpricedModelIsInUSD(t *testing.T) {
	memory := store.NewMemoryStore(10, 0)
	id, err := memory.Add(context.Background(), store.Record{})
	if err != nil {
		t.Fatal(err)
	}
	router := &OpenAIRouter{Config: &config.RouterConfig{}, ReplayRecorder: routerreplay.NewRecorder(memory)}
	response := decodeBilledCostReply(t, llmprotocol.OpenAIChatV1, billedCostReplies[0].reply, false)
	ctx := &RequestContext{RequestModel: "unpriced", RouterReplayID: id, SemanticResponse: &response}
	router.reportNonStreamingUsage(ctx, 0, router.takeNeutralResponseUsage(ctx))
	record, _, err := memory.Get(context.Background(), id)
	if err != nil {
		t.Fatal(err)
	}
	if ctx.RequestCost != 0.013 || ctx.RequestCostCurrency != "USD" || ctx.RequestCostSource != store.CostSourceBilled {
		t.Fatalf("request cost = %v %s (%s)", ctx.RequestCost, ctx.RequestCostCurrency, ctx.RequestCostSource)
	}
	if record.ActualCost == nil || *record.ActualCost != 0.013 || record.Currency == nil || *record.Currency != "USD" ||
		record.CostAccounting.UnpricedReason != "" {
		t.Fatalf("Replay cost = %v %v (%+v)", record.ActualCost, record.Currency, record.CostAccounting)
	}
}

// A Looper answer's usage spans its calls, so the last call's charge is not
// its cost; a response cache hit made no call and has no cost source.
func TestBilledCostStandsOnlyForTheCallItBilled(t *testing.T) {
	response := decodeBilledCostReply(t, llmprotocol.OpenAIChatV1, billedCostReplies[0].reply, false)
	router := billedCostRouter(store.NewMemoryStore(1, 0))
	looper := &RequestContext{RequestModel: "gpt", SemanticResponse: &response, LooperStreamingActive: true}
	if usage := router.takeNeutralResponseUsage(looper); usage.billedCost != nil {
		t.Fatalf("a Looper answer kept one call's charge: %v", *usage.billedCost)
	}

	usage := responseUsageFromSemanticUsage(response.Usage)
	hit := router.buildCacheHitReplayUsage(replayCostContext("gpt", "gpt"), usage)
	if hit.ActualCost == nil || *hit.ActualCost != 0 || hit.CostAccounting.CostSource != "" {
		t.Fatalf("cache hit cost = %v (%+v)", hit.ActualCost, hit.CostAccounting)
	}
}

func TestFallbackReplyReportsWhereItsCostCameFrom(t *testing.T) {
	ctx := &RequestContext{RequestCost: 0.013, RequestCostCurrency: "USD", RequestCostPriced: true, RequestCostSource: store.CostSourceBilled}
	reply := (&OpenAIRouter{}).buildFallbackImmediateResponse([]byte(`{}`), "", ctx)
	got := map[string]string{}
	for _, option := range reply.GetImmediateResponse().GetHeaders().GetSetHeaders() {
		got[option.GetHeader().GetKey()] = string(option.GetHeader().GetRawValue())
	}
	if got[headers.VSRCost] != "0.013" || got[headers.VSRCostSource] != store.CostSourceBilled {
		t.Fatalf("fallback reply cost headers = %v", got)
	}
}

// The other places that charge a call, a shadow call's budget and a Looper
// hop's, take the provider's charge as well.
func TestShadowAndLooperHopChargesUseTheBilledCost(t *testing.T) {
	billed := 0.013
	shadow := &shadowSpend{pricing: billedCostPricing, usage: responseUsageMetrics{promptTokens: 11300, completionTokens: 40, billedCost: &billed}}
	shadow.account(shadowResult{inputKnown: true, outputKnown: true})
	if shadow.accounted != billed || shadow.costSource != "billed" {
		t.Fatalf("shadow charge = %v (%s)", shadow.accounted, shadow.costSource)
	}

	response := decodeBilledCostReply(t, llmprotocol.OpenAIChatV1, billedCostReplies[0].reply, false)
	router := billedCostRouter(store.NewMemoryStore(1, 0))
	cost, currency, ok := router.hopCost(&RequestContext{RequestModel: "gpt"}, &response, nil)
	if !ok || cost != billed || currency != "USD" {
		t.Fatalf("hop charge = %v %s, %v", cost, currency, ok)
	}
}
