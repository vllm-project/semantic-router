package extproc

import (
	"context"
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

func runStreamingSettlementFixture(
	t *testing.T,
	model string,
	backend, client llmprotocol.WireFormat,
	body []byte,
) (*RequestContext, store.Record) {
	t.Helper()
	memory := store.NewMemoryStore(10, 0)
	id, err := memory.Add(context.Background(), store.Record{})
	if err != nil {
		t.Fatal(err)
	}
	router := billedCostRouter(memory)
	ctx := &RequestContext{
		SourceFormat:   client,
		TargetFormat:   backend,
		RequestModel:   model,
		RouterReplayID: id,
		TraceContext:   t.Context(),
	}
	response := router.handleSemanticStreamingResponseBody(body, true, ctx)
	if ctx.StreamingAborted || !ctx.StreamingComplete {
		t.Fatalf("stream did not complete: aborted=%v complete=%v", ctx.StreamingAborted, ctx.StreamingComplete)
	}
	if mutation := response.GetResponseBody().GetResponse().GetBodyMutation(); mutation != nil &&
		strings.Contains(string(mutation.GetBody()), "event: error") {
		t.Fatalf("client stream ended in an error event: %s", mutation.GetBody())
	}
	record, _, err := memory.Get(context.Background(), id)
	if err != nil {
		t.Fatal(err)
	}
	return ctx, record
}

func assertSettledReplayCounts(t *testing.T, record store.Record, wantPrompt, wantCompletion, wantTotal int) {
	t.Helper()
	if record.PromptTokens == nil || *record.PromptTokens != wantPrompt ||
		record.CompletionTokens == nil || *record.CompletionTokens != wantCompletion ||
		record.TotalTokens == nil || *record.TotalTokens != wantTotal {
		t.Fatalf("Replay tokens = prompt:%v completion:%v total:%v, want %d/%d/%d",
			record.PromptTokens, record.CompletionTokens, record.TotalTokens,
			wantPrompt, wantCompletion, wantTotal)
	}
}

func TestStreamingSettlementAcceptsReconciledAnthropicThinkingExceedingOutput(t *testing.T) {
	targets := []llmprotocol.WireFormat{
		llmprotocol.AnthropicMessagesV1,
		llmprotocol.OpenAIChatV1,
		llmprotocol.OpenAIResponsesV1,
	}
	for _, target := range targets {
		for _, billed := range []bool{false, true} {
			name := fmt.Sprintf("%s_billed_%t", target, billed)
			t.Run(name, func(t *testing.T) {
				costField := ""
				// billedCostPricing: PromptPer1M=2, CompletionPer1M=10 -> 10*2/1e6 + 9*10/1e6 = 0.00011
				wantCost, wantSource := 0.00011, store.CostSourcePriced
				if billed {
					costField = `,"total_cost":0.00042`
					wantCost, wantSource = 0.00042, store.CostSourceBilled
				}
				body := []byte(fmt.Sprintf(
					"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":10,\"output_tokens\":1}}}\n\n"+
						"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n"+
						"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"ok\"}}\n\n"+
						"event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n"+
						"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":5,\"output_tokens_details\":{\"thinking_tokens\":9}%s}}\n\n"+
						"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
					costField,
				))
				ctx, record := runStreamingSettlementFixture(t, "claude", llmprotocol.AnthropicMessagesV1, target, body)
				if ctx.SemanticResponse == nil {
					t.Fatal("missing SemanticResponse after stream completion")
				}
				usage := responseUsageFromSemanticUsage(ctx.SemanticResponse.Usage)
				if usage.invalid || usage.promptTokens != 10 || usage.completionTokens != 9 ||
					usage.totalTokens != 19 || usage.reasoningTokens != 9 {
					t.Fatalf("settled usage = %+v, want valid 10/9/19 reasoning=9", usage)
				}
				if !ctx.RequestCostPriced || math.Abs(ctx.RequestCost-wantCost) > 1e-12 ||
					ctx.RequestCostSource != wantSource || ctx.RequestCostCurrency != "USD" {
					t.Fatalf("request cost = %v %s (%s, priced=%v), want %v USD (%s)",
						ctx.RequestCost, ctx.RequestCostCurrency, ctx.RequestCostSource, ctx.RequestCostPriced, wantCost, wantSource)
				}
				assertSettledReplayCounts(t, record, 10, 9, 19)
				if record.ActualCost == nil || math.Abs(*record.ActualCost-wantCost) > 1e-12 ||
					record.CostAccounting == nil || record.CostAccounting.CostSource != wantSource {
					t.Fatalf("Replay cost = %v (%+v), want %v (%s)", record.ActualCost, record.CostAccounting, wantCost, wantSource)
				}
			})
		}
	}
}

func TestStreamingSettlementReconcilesInconsistentChatTotalAndTotalsOnlyGrowth(t *testing.T) {
	t.Run("inconsistent chat total settles reconciled total", func(t *testing.T) {
		body := []byte(
			"data: {\"id\":\"chatcmpl_1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"ok\"},\"finish_reason\":null}]}\n\n" +
				"data: {\"id\":\"chatcmpl_1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n" +
				"data: {\"id\":\"chatcmpl_1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2,\"total_tokens\":50,\"completion_tokens_details\":{\"reasoning_tokens\":30}}}\n\n" +
				"data: [DONE]\n\n",
		)
		ctx, record := runStreamingSettlementFixture(t, "gpt", llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, body)
		// billedCostPricing: 10*2/1e6 + 2*10/1e6 = 0.00004
		wantCost := 0.00004
		if !ctx.RequestCostPriced || math.Abs(ctx.RequestCost-wantCost) > 1e-12 || ctx.RequestCostSource != store.CostSourcePriced {
			t.Fatalf("request cost = %v (%s, priced=%v), want %v (priced)", ctx.RequestCost, ctx.RequestCostSource, ctx.RequestCostPriced, wantCost)
		}
		assertSettledReplayCounts(t, record, 10, 2, 12)
		if record.ActualCost == nil || math.Abs(*record.ActualCost-wantCost) > 1e-12 {
			t.Fatalf("Replay actual cost = %v, want %v", record.ActualCost, wantCost)
		}
	})

	t.Run("totals-only growth after breakdown settles higher output without pulling down", func(t *testing.T) {
		body := []byte(
			"data: {\"id\":\"chatcmpl_2\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"ok\"},\"finish_reason\":null}]}\n\n" +
				"data: {\"id\":\"chatcmpl_2\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt\",\"choices\":[],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":4,\"total_tokens\":24,\"completion_tokens_details\":{\"reasoning_tokens\":1}}}\n\n" +
				"data: {\"id\":\"chatcmpl_2\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n" +
				"data: {\"id\":\"chatcmpl_2\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt\",\"choices\":[],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":10,\"total_tokens\":30}}\n\n" +
				"data: [DONE]\n\n",
		)
		ctx, record := runStreamingSettlementFixture(t, "gpt", llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, body)
		// billedCostPricing: 20*2/1e6 + 10*10/1e6 = 0.00014
		wantCost := 0.00014
		if !ctx.RequestCostPriced || math.Abs(ctx.RequestCost-wantCost) > 1e-12 {
			t.Fatalf("request cost = %v (priced=%v), want %v", ctx.RequestCost, ctx.RequestCostPriced, wantCost)
		}
		assertSettledReplayCounts(t, record, 20, 10, 30)
		usage := responseUsageFromSemanticUsage(ctx.SemanticResponse.Usage)
		if usage.invalid || usage.reasoningTokens != 0 {
			t.Fatalf("settled usage = %+v, want valid with reasoningTokens=0", usage)
		}
	})
}

func TestSettlementOutputTokenCountGuardrails(t *testing.T) {
	auth := func(v int64) llmprotocol.TokenCount {
		return llmprotocol.TokenCount{Value: llmprotocol.Int64(v), Provenance: llmprotocol.UsageAuthoritative}
	}
	derived := func(v int64) llmprotocol.TokenCount {
		return llmprotocol.TokenCount{Value: llmprotocol.Int64(v), Provenance: llmprotocol.UsageDerived}
	}
	estimated := func(v int64) llmprotocol.TokenCount {
		return llmprotocol.TokenCount{Value: llmprotocol.Int64(v), Provenance: llmprotocol.UsageEstimated}
	}

	cases := []struct {
		name      string
		usage     llmprotocol.Usage
		wantValid bool
		wantOut   int
	}{
		{
			name: "accepts derived output backed by authoritative reasoning and other",
			usage: llmprotocol.Usage{
				State:           llmprotocol.UsageAvailable,
				InputTotal:      auth(10),
				OutputReasoning: auth(600),
				OutputOther:     auth(400),
				OutputTotal:     derived(1000),
				Total:           derived(1010),
			},
			wantValid: true,
			wantOut:   1000,
		},
		{
			name: "accepts derived output backed by authoritative reasoning alone",
			usage: llmprotocol.Usage{
				State:           llmprotocol.UsageAvailable,
				InputTotal:      auth(10),
				OutputReasoning: auth(50),
				OutputTotal:     derived(50),
				Total:           derived(60),
			},
			wantValid: true,
			wantOut:   50,
		},
		{
			name: "rejects unbacked derived output",
			usage: llmprotocol.Usage{
				State:       llmprotocol.UsageAvailable,
				InputTotal:  auth(10),
				OutputTotal: derived(9),
				Total:       derived(19),
			},
			wantValid: false,
		},
		{
			name: "rejects derived output backed by estimated reasoning",
			usage: llmprotocol.Usage{
				State:           llmprotocol.UsageAvailable,
				InputTotal:      auth(10),
				OutputReasoning: estimated(9),
				OutputOther:     auth(0),
				OutputTotal:     derived(9),
				Total:           derived(19),
			},
			wantValid: false,
		},
		{
			name: "rejects derived output backed by derived other",
			usage: llmprotocol.Usage{
				State:           llmprotocol.UsageAvailable,
				InputTotal:      auth(10),
				OutputReasoning: auth(5),
				OutputOther:     derived(4),
				OutputTotal:     derived(9),
				Total:           derived(19),
			},
			wantValid: false,
		},
		{
			name: "rejects derived output mismatched with authoritative parts",
			usage: llmprotocol.Usage{
				State:           llmprotocol.UsageAvailable,
				InputTotal:      auth(10),
				OutputReasoning: auth(9),
				OutputOther:     auth(0),
				OutputTotal:     derived(10),
				Total:           derived(20),
			},
			wantValid: false,
		},
		{
			name: "rejects estimated output total",
			usage: llmprotocol.Usage{
				State:           llmprotocol.UsageAvailable,
				InputTotal:      auth(10),
				OutputReasoning: auth(9),
				OutputOther:     auth(0),
				OutputTotal:     estimated(9),
				Total:           derived(19),
			},
			wantValid: false,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := responseUsageFromSemanticUsage(tc.usage)
			if tc.wantValid {
				if got.invalid || got.completionTokens != tc.wantOut {
					t.Fatalf("responseUsageFromSemanticUsage = %+v, want valid completionTokens=%d", got, tc.wantOut)
				}
				return
			}
			if !got.invalid || got.invalidReason != "response_terminal_invalid" {
				t.Fatalf("responseUsageFromSemanticUsage = %+v, want invalid response_terminal_invalid", got)
			}
		})
	}
}
