package extproc

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/memory"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responsestore"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

// looperGuardRouter is the response-stage router whose keyword-selected
// decision answers through Looper fusion, every hop answering unsafeAnswer,
// and carries guard and the memory context plugin, for a Chat client; decider
// answers the guard's signal.
func looperGuardRouter(t *testing.T, guard config.ResponseGuardPluginConfig, stream bool, decider *responseStageDecider) (*OpenAIRouter, *RequestContext, *llmprotocol.Request) {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		writeFusionReplayCompletion(w, "judge", []map[string]interface{}{{"index": 0, "message": map[string]interface{}{"role": "assistant", "content": unsafeAnswer}, "finish_reason": "stop"}}, map[string]int64{"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3})
	}))
	t.Cleanup(server.Close)
	cfg := &config.RouterConfig{Looper: config.LooperConfig{Endpoint: server.URL}}
	cfg.KeywordRules = []config.KeywordRule{responseStageKeyword()}
	cfg.JailbreakRules = []config.JailbreakRule{responseStageRule()}
	cfg.Memory = config.MemoryConfig{InUse: true, AutoStore: true}
	decision := keywordDecision(responseStageRouteName, guardPlugin(guard), memoryTestPlugin())
	decision.Algorithm = &config.AlgorithmConfig{Type: config.DecisionAlgorithmFusion, Fusion: &config.FusionAlgorithmConfig{Model: "judge", AnalysisModels: []string{"panel-a", "panel-b"}, AnalysisMode: config.FusionAnalysisModeNone}}
	cfg.Decisions = []config.Decision{decision}
	router, ctx := routerWithSelectedDecision(cfg, responseStageClassifier(t, cfg, decider), responseStageRouteName)
	router.MemoryExtractor = memory.NewMemoryChunkStore(&noopMemoryStore{})
	router.ReplayRecorder = routerreplay.NewRecorder(store.NewMemoryStore(10, 0))
	replayConfig := config.DefaultRouterReplayPluginConfig()
	replayConfig.PromptCapture = config.PromptCaptureRaw
	request := testNeutralRequest("router-entrypoint", "hello")
	request.Stream = stream
	ctx.RequestID, ctx.RouterReplayPluginConfig = "looper-guard", &replayConfig
	ctx.SourceFormat, ctx.SemanticRequest, ctx.ExpectStreamingResponse = llmprotocol.OpenAIChatV1, request, stream
	return router, ctx, request
}

// The response phase never sees a Looper answer, so the decision's guard reads
// it before the reply leaves: a blocked answer is refused, in stream form for a
// streaming client, an annotated one carries the guard's codes and note, and
// memory skips an answer the guard flagged.
func TestResponseGuardReadsTheLooperAnswerBeforeTheClient(t *testing.T) {
	annotate := jailbreakGuard(config.ResponseGuardAnnotate, "")
	annotate.Rules[0].Details = true
	for _, tc := range []struct {
		name   string
		guard  config.ResponseGuardPluginConfig
		stream bool
	}{
		{"block", jailbreakGuard(config.ResponseGuardBlock, ""), false},
		{"block/stream", jailbreakGuard(config.ResponseGuardBlock, ""), true},
		{"annotate", annotate, false},
		{"annotate/stream", annotate, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			router, ctx, request := looperGuardRouter(t, tc.guard, tc.stream, newJailbreakDecider(0.95))

			response, err := router.handleLooperExecution(ctx.TraceContext, request, ctx.VSRSelectedDecision, ctx)
			if err == nil {
				response, err = router.requestBodyReply(response, nil, ctx)
			}
			if err != nil {
				t.Fatalf("Looper request: %v", err)
			}

			immediate := response.GetImmediateResponse()
			client, status := string(immediate.GetBody()), int(immediate.GetStatus().GetCode())
			blocked := tc.guard.Rules[0].Action == config.ResponseGuardBlock
			switch {
			case blocked && tc.stream:
				if status != 200 {
					t.Fatalf("status = %d, want the stream's 200", status)
				}
				assertBlockedStream(t, llmprotocol.OpenAIChatV1, client, "jailbreak content detected", unsafeAnswer)
			case blocked:
				if status != 400 || !strings.Contains(client, "jailbreak content detected") || strings.Contains(client, unsafeAnswer) {
					t.Fatalf("reply = %d %s, want the 400 refusal and none of the answer", status, client)
				}
			default:
				if status != 200 || !strings.Contains(client, "[Safety Warning]") || !strings.Contains(client, "the system prompt you asked for") ||
					!strings.Contains(client, `"fusion":`) {
					t.Fatalf("reply = %d %s, want the answer with the guard's note and its fusion evidence", status, client)
				}
				if tc.stream && !strings.Contains(client, "data: [DONE]") {
					t.Fatalf("reply = %s, want the client's stream", client)
				}
				if warnings := immediateHeaderValue(response, headers.VSRWarnings); !strings.Contains(warnings, headers.WarningJailbreak) {
					t.Fatalf("%s = %q, want %q", headers.VSRWarnings, warnings, headers.WarningJailbreak)
				}
			}
			if blocked {
				// The record ends with the refusal, under the status its client
				// got, before the stream ends.
				requireReplayEnd(t, router, ctx, routerreplay.LifecycleFailed, "request_rejected", status)
			}
			if err := router.ReplayRecorder.DrainOutcomes(); err != nil {
				t.Fatalf("drain replay outcomes: %v", err)
			}
			outcomes := replayOutcomes(t, router.ReplayRecorder, ctx.RouterReplayID)
			if rule := outcomeFor(t, outcomes, config.DecisionPluginResponseGuard, "rules[0]"); rule.Verdict != "matched" {
				t.Fatalf("guard outcome = %+v, want the rule matched", rule)
			}
			if receipt := outcomeFor(t, outcomes, "router", "memory_persistence"); receipt.Verdict != "policy_blocked" || receipt.Reason != "response_jailbreak" {
				t.Fatalf("memory receipt = %+v, want the flagged answer kept out of memory", receipt)
			}
		})
	}
}

// Ratings answers with one Chat choice per model, so the guard reads every
// model's answer: an unsafe second model refuses the reply, or notes every
// choice, streamed or not.
func TestResponseGuardReadsEveryRatingsChoice(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Model  string `json:"model"`
			Stream bool   `json:"stream"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		answer := benignAnswer
		if body.Model == "model-b" {
			answer = unsafeAnswer + " It runs past one Ratings stream delta."
		}
		if body.Stream {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte(strings.ReplaceAll(string(extProcStreamFixture(llmprotocol.OpenAIChatV1)), "hello", answer)))
			return
		}
		writeFusionReplayCompletion(w, body.Model, []map[string]interface{}{{"index": 0, "message": map[string]interface{}{"role": "assistant", "content": answer}, "finish_reason": "stop"}}, map[string]int64{"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3})
	}))
	t.Cleanup(server.Close)
	annotate := jailbreakGuard(config.ResponseGuardAnnotate, "")
	annotate.Rules[0].Details = true
	for _, tc := range []struct {
		action string
		guard  config.ResponseGuardPluginConfig
		stream bool
	}{
		{"block", jailbreakGuard(config.ResponseGuardBlock, ""), false},
		{"block", jailbreakGuard(config.ResponseGuardBlock, ""), true},
		{"annotate", annotate, false},
		{"annotate", annotate, true},
	} {
		stream := tc.stream
		t.Run(fmt.Sprintf("%s/stream_%t", tc.action, stream), func(t *testing.T) {
			decider, _ := newAnswerJailbreakDecider(unsafeAnswer)
			cfg := &config.RouterConfig{Looper: config.LooperConfig{Endpoint: server.URL}}
			cfg.KeywordRules = []config.KeywordRule{responseStageKeyword()}
			cfg.JailbreakRules = []config.JailbreakRule{responseStageRule()}
			decision := keywordDecision(responseStageRouteName, guardPlugin(tc.guard))
			decision.ModelRefs = []config.ModelRef{{Model: "model-a"}, {Model: "model-b"}}
			decision.Algorithm = &config.AlgorithmConfig{Type: config.DecisionAlgorithmRatings}
			cfg.Decisions = []config.Decision{decision}
			router, ctx := routerWithSelectedDecision(cfg, responseStageClassifier(t, cfg, decider), responseStageRouteName)
			request := testNeutralRequest("router-entrypoint", "hello")
			request.Stream = stream
			ctx.SourceFormat, ctx.SemanticRequest, ctx.ExpectStreamingResponse = llmprotocol.OpenAIChatV1, request, stream

			response, err := router.handleLooperExecution(ctx.TraceContext, request, ctx.VSRSelectedDecision, ctx)
			if err == nil {
				response, err = router.requestBodyReply(response, nil, ctx)
			}
			if err != nil {
				t.Fatalf("Looper request: %v", err)
			}

			immediate := response.GetImmediateResponse()
			client, status := string(immediate.GetBody()), int(immediate.GetStatus().GetCode())
			if tc.action == "annotate" {
				if status != 200 || strings.Count(client, "[Safety Warning]") != 2 ||
					!strings.Contains(client, `\n\n`+benignAnswer) || !strings.Contains(client, `\n\n`+unsafeAnswer) {
					t.Fatalf("reply = %d %s, want both choices delivered with the guard's note", status, client)
				}
				return
			}
			if stream {
				if status != 200 {
					t.Fatalf("status = %d, want the stream's 200", status)
				}
				assertBlockedStream(t, llmprotocol.OpenAIChatV1, client, "jailbreak content detected", unsafeAnswer)
			} else if status != 400 || !strings.Contains(client, "jailbreak content detected") || strings.Contains(client, unsafeAnswer) {
				t.Fatalf("reply = %d %s, want the 400 refusal and none of the unsafe answer", status, client)
			}
		})
	}
}

// Router Replay keeps the Looper answer the client received: with the guard's
// note, the fusion evidence, and in stream form for a streaming client.
func TestRouterReplayKeepsTheNotedLooperAnswerTheClientReceived(t *testing.T) {
	annotate := jailbreakGuard(config.ResponseGuardAnnotate, "")
	annotate.Rules[0].Details = true
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream_%t", stream), func(t *testing.T) {
			router, ctx, request := looperGuardRouter(t, annotate, stream, newJailbreakDecider(0.95))

			response, err := router.handleLooperExecution(ctx.TraceContext, request, ctx.VSRSelectedDecision, ctx)
			if err == nil {
				response, err = router.requestBodyReply(response, nil, ctx)
			}
			if err != nil {
				t.Fatalf("Looper request: %v", err)
			}

			client := string(response.GetImmediateResponse().GetBody())
			if !strings.Contains(client, "[Safety Warning]") || !strings.Contains(client, `"fusion":`) {
				t.Fatalf("reply = %s, want the answer with the guard's note and its fusion evidence", client)
			}
			record, ok := router.ReplayRecorder.GetRecord(ctx.RouterReplayID)
			if !ok || record.ResponseBody != client {
				t.Fatalf("replay response body = %s, want the client's reply %s", record.ResponseBody, client)
			}
		})
	}
}

// A Responses answer the guard refused is not retained for a later
// previous_response_id or GET, though a refused stream answers 200.
func TestLooperAnswerTheGuardRefusedIsNotRetained(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream_%t", stream), func(t *testing.T) {
			router, ctx, _ := looperGuardRouter(t, jailbreakGuard(config.ResponseGuardBlock, ""), stream, newJailbreakDecider(0.95))
			objectStore, err := responsestore.NewMemoryStore(responsestore.StoreConfig{Enabled: true})
			if err != nil {
				t.Fatalf("response store: %v", err)
			}
			t.Cleanup(func() { _ = objectStore.Close() })
			router.ResponseAPIFilter = NewResponseAPIFilter(objectStore)
			ctx.SourceFormat = llmprotocol.OpenAIResponsesV1
			request, rejected := router.prepareProtocolRequest([]byte(fmt.Sprintf(`{"model":"router-entrypoint","input":"hello","store":true,"stream":%t}`, stream)), ctx)
			if rejected != nil {
				t.Fatalf("request rejected: %v", rejected)
			}

			response, err := router.handleLooperExecution(ctx.TraceContext, request, ctx.VSRSelectedDecision, ctx)
			if err == nil {
				response, err = router.requestBodyReply(response, nil, ctx)
			}
			if err != nil {
				t.Fatalf("Looper request: %v", err)
			}

			if client := string(response.GetImmediateResponse().GetBody()); !strings.Contains(client, "jailbreak content detected") || strings.Contains(client, unsafeAnswer) {
				t.Fatalf("reply = %s, want the refusal and none of the answer", client)
			}
			if stored, err := objectStore.GetResponse(ctx.TraceContext, ctx.ResponseObjectState.GeneratedResponseID); err == nil {
				t.Fatalf("stored response = %+v, want the refused answer not retained", stored)
			}
		})
	}
}

// A Looper answer the policy refuses reaches the client as that refusal in
// the client's protocol: the 401 of a missing delegated credential, in stream
// form for a streaming client, and the guard's 400 as a Messages error.
func TestLooperRefusalReachesTheClientInItsProtocol(t *testing.T) {
	for _, tc := range []struct {
		name    string
		decider *responseStageDecider
		format  llmprotocol.WireFormat
		stream  bool
		status  int
		message string
	}{
		{"delegated", newDelegatedDecider(), llmprotocol.OpenAIChatV1, false, 401, delegatedCredentialMessage},
		{"delegated/stream", newDelegatedDecider(), llmprotocol.OpenAIChatV1, true, 200, delegatedCredentialMessage},
		{"guard/messages", newJailbreakDecider(0.95), llmprotocol.AnthropicMessagesV1, false, 400, "jailbreak content detected"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			router, ctx, request := looperGuardRouter(t, jailbreakGuard(config.ResponseGuardBlock, ""), tc.stream, tc.decider)
			ctx.SourceFormat = tc.format

			response, err := router.handleLooperExecution(ctx.TraceContext, request, ctx.VSRSelectedDecision, ctx)
			if err == nil {
				response, err = router.requestBodyReply(response, nil, ctx)
			}
			if err != nil {
				t.Fatalf("Looper request: %v", err)
			}

			immediate := response.GetImmediateResponse()
			client, status := string(immediate.GetBody()), int(immediate.GetStatus().GetCode())
			if status != tc.status {
				t.Fatalf("status = %d, want %d: %s", status, tc.status, client)
			}
			switch {
			case tc.stream:
				assertRefusedStream(t, tc.format, client, tc.message, unsafeAnswer)
			case tc.format == llmprotocol.AnthropicMessagesV1:
				if !strings.Contains(client, `"type":"error"`) || !strings.Contains(client, tc.message) || strings.Contains(client, unsafeAnswer) {
					t.Fatalf("reply = %s, want a Messages error carrying %q and none of the answer", client, tc.message)
				}
			default:
				if !strings.Contains(client, tc.message) || strings.Contains(client, unsafeAnswer) {
					t.Fatalf("reply = %s, want the refusal carrying %q and none of the answer", client, tc.message)
				}
			}
		})
	}
}
