package testcases

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strings"
	"time"

	"k8s.io/client-go/kubernetes"

	"github.com/vllm-project/semantic-router/e2e/pkg/fixtures"
	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

const (
	looperStreamPacedMarker           = "__LOOPER_STREAM_PACED__"
	looperOutputContractProbeKeyword  = "__LOOPER_OUTPUT_CONTRACT_PROBE__"
	looperFusionNoneProbeKeyword      = "__LOOPER_FUSION_NONE_PROBE__"
	looperFusionOneCallProbeKeyword   = "__LOOPER_FUSION_ONE_CALL_PROBE__"
	looperFusionSeparateProbeKeyword  = "__LOOPER_FUSION_SEPARATE_PROBE__"
	looperStreamPublicEntrypointModel = "vllm-sr/auto"
)

func init() {
	pkgtestcases.Register("looper-fusion-streaming-paced-ttft", pkgtestcases.TestCase{
		Description: "Stream Fusion synthesis incrementally through Envoy STREAMED mode with first content delta arriving well before [DONE]",
		Tags:        []string{"kubernetes", "routing", "looper", "fusion", "streaming"},
		Fn:          testLooperFusionStreamingPacedTTFT,
	})
	pkgtestcases.Register("looper-fusion-streaming-public-contract", pkgtestcases.TestCase{
		Description: "Rewrite Fusion SSE chunk model names to the public entrypoint, enforce include_usage stripping/opt-in, and stream tool-call deltas",
		Tags:        []string{"kubernetes", "routing", "looper", "fusion", "streaming"},
		Fn:          testLooperFusionStreamingPublicContract,
	})
	pkgtestcases.Register("looper-fusion-streaming-replay-accounting", pkgtestcases.TestCase{
		Description: "Settle multi-stage Fusion panel and streamed synthesis usage with restored fusion trace in Router Replay",
		Tags:        []string{"kubernetes", "routing", "looper", "fusion", "streaming", "observability"},
		Fn:          testLooperFusionStreamingReplayAccounting,
	})
	pkgtestcases.Register("looper-streaming-buffered-fallbacks", pkgtestcases.TestCase{
		Description: "Fall back deterministically to buffered SSE for ratings, escalate, and OutputContract-transformed Fusion",
		Tags:        []string{"kubernetes", "routing", "looper", "streaming"},
		Fn:          testLooperStreamingBufferedFallbacks,
	})
	pkgtestcases.Register("looper-fusion-streaming-cancellation", pkgtestcases.TestCase{
		Description: "Propagate downstream client disconnect on an active Fusion synthesis stream to upstream and settle aborted Replay usage cleanly",
		Tags:        []string{"kubernetes", "routing", "looper", "fusion", "streaming"},
		Fn:          testLooperFusionStreamingCancellation,
	})
}

// ---------------------------------------------------------------------------
// 1. Paced SSE & True Incremental TTFT
// ---------------------------------------------------------------------------

func testLooperFusionStreamingPacedTTFT(
	ctx context.Context,
	client *kubernetes.Clientset,
	opts pkgtestcases.TestCaseOptions,
) error {
	gateway, err := fixtures.OpenServiceSession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer gateway.Close()

	backend, err := openLooperMockerSession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer backend.Close()

	sessionID := fmt.Sprintf("looper-paced-ttft-%d", time.Now().UnixNano())
	capture, err := captureLooperChatStream(ctx, gateway, looperFusionNoneProbeKeyword+" "+looperStreamPacedMarker, nil, sessionID)
	if err != nil {
		return fmt.Errorf("paced fusion stream request failed: %w", err)
	}
	if err = assertLooperSSEHeaders(capture, "looper_fusion_none_decision", looperFusionJudgeModel); err != nil {
		return err
	}

	omitUsage := false
	summary, err := decodeLooperChatSSE(capture, looperFusionJudgeModel, &omitUsage)
	if err != nil {
		return fmt.Errorf("paced fusion stream invalid: %w", err)
	}
	if summary.Content != "fusion-none-answer" {
		return fmt.Errorf("paced fusion stream content = %q, want %q", summary.Content, "fusion-none-answer")
	}
	if summary.ContentFrames < 4 {
		return fmt.Errorf("paced fusion stream emitted %d content frame(s), want >= 4 incremental chunks", summary.ContentFrames)
	}
	if capture.FirstContentAt.IsZero() || capture.DoneAt.IsZero() {
		return fmt.Errorf("paced fusion stream missing timing anchors: firstContent=%v done=%v", capture.FirstContentAt, capture.DoneAt)
	}

	// provider-mocker sleeps 3 * 250ms = 750ms across chunks 2..4 after emitting
	// chunk 1 immediately. A buffered-then-resliced path would emit all frames
	// within a few milliseconds of [DONE].
	streamTail := capture.DoneAt.Sub(capture.FirstContentAt)
	if streamTail < 450*time.Millisecond {
		return fmt.Errorf("first content delta arrived only %s before [DONE] (want >= 450ms); response appears buffered instead of Envoy STREAMED", streamTail)
	}

	dispatched, err := lookupStreamingUsageDispatch(ctx, backend, sessionID)
	if err != nil {
		return fmt.Errorf("observe upstream synthesis dispatch: %w", err)
	}
	if gotModel, _ := dispatched["model"].(string); gotModel != looperFusionJudgeModel {
		return fmt.Errorf("upstream synthesis model = %q, want %q", gotModel, looperFusionJudgeModel)
	}
	if gotStream, _ := dispatched["stream"].(bool); !gotStream {
		return fmt.Errorf("upstream synthesis dispatch did not set stream=true: %v", dispatched["stream"])
	}

	if opts.SetDetails != nil {
		opts.SetDetails(map[string]any{
			"ttft_ms":         capture.FirstContentAt.Sub(capture.StartedAt).Milliseconds(),
			"stream_tail_ms":  streamTail.Milliseconds(),
			"content_chunks":  summary.ContentFrames,
			"total_sse_items": len(capture.Frames),
		})
	}
	return nil
}

// ---------------------------------------------------------------------------
// 2. Public Contract: Model Rewrite, include_usage Strip/Keep, Tool-Call Deltas
// ---------------------------------------------------------------------------

func testLooperFusionStreamingPublicContract(
	ctx context.Context,
	client *kubernetes.Clientset,
	opts pkgtestcases.TestCaseOptions,
) error {
	gateway, err := fixtures.OpenServiceSession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer gateway.Close()

	backend, err := openLooperMockerSession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer backend.Close()

	runID := fmt.Sprintf("%d", time.Now().UnixNano())

	// Sub-case A: stream_options omitted -> upstream gets include_usage:true, client sees zero usage keys.
	omitSession := "looper-usage-omit-" + runID
	omitCapture, err := captureLooperChatStream(ctx, gateway, looperFusionNoneProbeKeyword, nil, omitSession)
	if err != nil {
		return fmt.Errorf("usage-omitted stream failed: %w", err)
	}
	if err = assertLooperSSEHeaders(omitCapture, "looper_fusion_none_decision", looperFusionJudgeModel); err != nil {
		return err
	}
	omitUsage := false
	omitSummary, err := decodeLooperChatSSE(omitCapture, looperFusionJudgeModel, &omitUsage)
	if err != nil {
		return fmt.Errorf("usage-omitted SSE contract: %w", err)
	}
	if omitSummary.Content != "fusion-none-answer" {
		return fmt.Errorf("usage-omitted content = %q, want fusion-none-answer", omitSummary.Content)
	}
	if len(omitSummary.UsageFrames) != 0 {
		return fmt.Errorf("client omitted stream_options.include_usage, yet received %d usage frame(s)", len(omitSummary.UsageFrames))
	}
	omitDispatched, err := lookupStreamingUsageDispatch(ctx, backend, omitSession)
	if err != nil {
		return fmt.Errorf("usage-omitted upstream observation: %w", err)
	}
	streamOpts, _ := omitDispatched["stream_options"].(map[string]any)
	if includeUsage, _ := streamOpts["include_usage"].(bool); !includeUsage {
		return fmt.Errorf("upstream synthesis dispatch missing forced stream_options.include_usage=true: %v", omitDispatched["stream_options"])
	}

	// Sub-case B: stream_options.include_usage=true -> client receives null usage on deltas and final usage chunk.
	optInCapture, err := captureLooperChatStream(ctx, gateway, looperFusionOneCallProbeKeyword, map[string]any{
		"stream_options": map[string]any{"include_usage": true},
	}, "")
	if err != nil {
		return fmt.Errorf("usage-opt-in stream failed: %w", err)
	}
	if err = assertLooperSSEHeaders(optInCapture, "looper_fusion_one_call_decision", looperFusionJudgeModel); err != nil {
		return err
	}
	wantUsage := true
	optInSummary, err := decodeLooperChatSSE(optInCapture, looperFusionJudgeModel, &wantUsage)
	if err != nil {
		return fmt.Errorf("usage-opt-in SSE contract: %w", err)
	}
	if optInSummary.Content != "fusion-one-call-answer" {
		return fmt.Errorf("usage-opt-in content = %q, want fusion-one-call-answer", optInSummary.Content)
	}
	if len(optInSummary.UsageFrames) != 1 || optInSummary.UsageFrames[0].PromptTokens <= 0 || optInSummary.UsageFrames[0].CompletionTokens <= 0 {
		return fmt.Errorf("usage-opt-in expected 1 positive usage frame, got %+v", optInSummary.UsageFrames)
	}

	// Sub-case C: tool-call argument incremental streaming + model rewrite.
	toolCapture, err := captureLooperChatStream(
		ctx,
		gateway,
		looperFusionNoneProbeKeyword+" __mock_tool_call__ __mock_tool_name:lookup_weather:__",
		map[string]any{
			"tools": []map[string]any{
				{
					"type": "function",
					"function": map[string]any{
						"name":        "lookup_weather",
						"description": "Look up current weather",
						"parameters": map[string]any{
							"type":       "object",
							"properties": map[string]any{"query": map[string]any{"type": "string"}},
						},
					},
				},
			},
		},
		"",
	)
	if err != nil {
		return fmt.Errorf("tool-call stream failed: %w", err)
	}
	if err = assertLooperSSEHeaders(toolCapture, "looper_fusion_none_decision", looperFusionJudgeModel); err != nil {
		return err
	}
	toolSummary, err := decodeLooperChatSSE(toolCapture, looperFusionJudgeModel, &omitUsage)
	if err != nil {
		return fmt.Errorf("tool-call SSE contract: %w", err)
	}
	var callID, callName, finishReason string
	var argsBuf strings.Builder
	argChunks := 0
	for _, chunk := range toolSummary.Chunks {
		for _, choice := range chunk.Choices {
			if choice.FinishReason != nil {
				finishReason = *choice.FinishReason
			}
			for _, tc := range choice.Delta.ToolCalls {
				if tc.ID != "" {
					callID = tc.ID
				}
				if tc.Function.Name != "" {
					callName = tc.Function.Name
				}
				if tc.Function.Arguments != "" {
					argsBuf.WriteString(tc.Function.Arguments)
					argChunks++
				}
			}
		}
	}
	if callID == "" || callName != "lookup_weather" {
		return fmt.Errorf("tool-call identity id=%q name=%q, want non-empty id and lookup_weather", callID, callName)
	}
	if argChunks < 2 {
		return fmt.Errorf("expected incremental tool-call argument chunks >= 2, got %d", argChunks)
	}
	if finishReason != "tool_calls" {
		return fmt.Errorf("tool-call finish_reason = %q, want tool_calls", finishReason)
	}
	var parsedArgs map[string]any
	if unmarshalErr := json.Unmarshal([]byte(argsBuf.String()), &parsedArgs); unmarshalErr != nil || parsedArgs["query"] != "weather" {
		return fmt.Errorf("tool-call reassembled arguments = %q, want {\"query\":\"weather\"}", argsBuf.String())
	}
	return nil
}

// ---------------------------------------------------------------------------
// 3. Multi-Stage Aggregate Accounting & Router Replay Trace Restoration
// ---------------------------------------------------------------------------

func testLooperFusionStreamingReplayAccounting(
	ctx context.Context,
	client *kubernetes.Clientset,
	opts pkgtestcases.TestCaseOptions,
) error {
	gateway, err := fixtures.OpenServiceSession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer gateway.Close()

	management, err := fixtures.OpenRouterAPISession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer management.Close()

	// Case A: Partial-panel failure + enabled Fusion trace (panel-valid: 11+3=14, panel-fail: 502, judge: 17+5=22 => 28+8=36).
	traceCapture, err := captureLooperChatStream(ctx, gateway, looperFusionSynthesisProbeKeyword, nil, "")
	if err != nil {
		return fmt.Errorf("traced fusion stream failed: %w", err)
	}
	if err = assertLooperSSEHeaders(traceCapture, "looper_fusion_synthesis_trace_decision", looperFusionJudgeModel); err != nil {
		return err
	}
	if costHeader := traceCapture.Headers.Get("x-vsr-cost"); costHeader != "" {
		return fmt.Errorf("unpriced multi-model cascade must not emit x-vsr-cost header, got %q", costHeader)
	}
	looperTraceMember := routerTrace(traceCapture.Headers)["looper"]
	if looperTraceMember.Params["algorithm"] != "fusion" || looperTraceMember.Params["model"] != looperFusionJudgeModel {
		return fmt.Errorf("unexpected x-vsr-trace looper member: %+v", looperTraceMember)
	}

	omitUsage := false
	traceSummary, err := decodeLooperChatSSE(traceCapture, looperFusionJudgeModel, &omitUsage)
	if err != nil {
		return fmt.Errorf("traced fusion SSE parse: %w", err)
	}
	if traceSummary.Content != "fusion-none-answer" {
		return fmt.Errorf("traced fusion SSE content = %q, want fusion-none-answer", traceSummary.Content)
	}
	if strings.Contains(string(traceCapture.RawBody), `"fusion"`) {
		return fmt.Errorf("public Chat SSE leaked top-level fusion trace extension: %s", truncateString(string(traceCapture.RawBody), 400))
	}

	replayID := traceCapture.Headers.Get("x-vsr-replay-id")
	record, err := awaitLooperReplayRecord(ctx, management, replayID, 15*time.Second, "completed")
	if err != nil {
		return err
	}
	if !record.Streaming || record.ResponseStatus != http.StatusOK {
		return fmt.Errorf("replay %s streaming=%v status=%d, want true and 200", replayID, record.Streaming, record.ResponseStatus)
	}
	if record.OriginalModel != looperStreamPublicEntrypointModel || record.SelectedModel != looperFusionJudgeModel || record.SelectionMethod != "fusion" {
		return fmt.Errorf("replay %s model metadata mismatch: original=%q selected=%q method=%q",
			replayID, record.OriginalModel, record.SelectedModel, record.SelectionMethod)
	}
	if err = assertReplayTokenTotals(record, 28, 8, 36); err != nil {
		return fmt.Errorf("traced fusion replay usage: %w", err)
	}
	if record.ActualCost != nil {
		return fmt.Errorf("unpriced cascade replay actual_cost = %v, want nil", *record.ActualCost)
	}
	if err = validateLooperSynthesisTrace([]byte(record.ResponseBody)); err != nil {
		return fmt.Errorf("replay snapshot did not restore fusion execution trace: %w (body: %s)",
			err, truncateString(record.ResponseBody, 500))
	}
	var replayResponse struct {
		Model string `json:"model"`
	}
	if err = json.Unmarshal([]byte(record.ResponseBody), &replayResponse); err != nil {
		return fmt.Errorf("decode replay response model: %w", err)
	}
	if replayResponse.Model != looperFusionJudgeModel {
		return fmt.Errorf("replay response model = %q, want %q", replayResponse.Model, looperFusionJudgeModel)
	}

	// Case B: Separate analysis mode (panel-valid: 11+3=14 + judge analysis: 17+5=22 + judge synthesis: 17+5=22 => 45+13=58, iterations=3).
	separateCapture, err := captureLooperChatStream(ctx, gateway, looperFusionSeparateProbeKeyword, nil, "")
	if err != nil {
		return fmt.Errorf("separate-mode fusion stream failed: %w", err)
	}
	if err = assertLooperSSEHeaders(separateCapture, "looper_fusion_separate_decision", looperFusionJudgeModel); err != nil {
		return err
	}
	if gotIter := traceParam(separateCapture.Headers, "looper", "iterations"); gotIter != "3" {
		return fmt.Errorf("separate-mode x-vsr-trace iterations = %q, want 3", gotIter)
	}
	sepSummary, err := decodeLooperChatSSE(separateCapture, looperFusionJudgeModel, &omitUsage)
	if err != nil {
		return fmt.Errorf("separate-mode SSE parse: %w", err)
	}
	if sepSummary.Content != "fusion-separate-answer" {
		return fmt.Errorf("separate-mode SSE content = %q, want fusion-separate-answer", sepSummary.Content)
	}
	sepRecord, err := awaitLooperReplayRecord(ctx, management, separateCapture.Headers.Get("x-vsr-replay-id"), 15*time.Second, "completed")
	if err != nil {
		return err
	}
	if err = assertReplayTokenTotals(sepRecord, 45, 13, 58); err != nil {
		return fmt.Errorf("separate-mode replay usage: %w", err)
	}
	return nil
}

// ---------------------------------------------------------------------------
// 4. Deterministic Buffered Fallbacks (ratings, escalate, OutputContractSpec)
// ---------------------------------------------------------------------------

func testLooperStreamingBufferedFallbacks(
	ctx context.Context,
	client *kubernetes.Clientset,
	opts pkgtestcases.TestCaseOptions,
) error {
	gateway, err := fixtures.OpenServiceSession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer gateway.Close()

	backend, err := openLooperMockerSession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer backend.Close()

	runID := fmt.Sprintf("%d", time.Now().UnixNano())
	cases := []struct {
		name               string
		prompt             string
		wantDecision       string
		wantModel          string
		mustContain        []string
		mustNotContain     []string
		checkNoEnvoyBypass bool
	}{
		{
			name:         "ratings",
			prompt:       looperRatingsProbeKeyword,
			wantDecision: "looper_ratings_decision",
			wantModel:    "ratings-model-b",
			mustContain:  []string{"answer-from-ratings-model-a", "answer-from-ratings-model-b"},
		},
		{
			name:           "escalate",
			prompt:         looperEscalateTraceProbe,
			wantDecision:   "looper_escalate_trace_decision",
			wantModel:      "confidence-model-high",
			mustContain:    []string{"selected-high-confidence-answer"},
			mustNotContain: []string{"private-low-confidence-candidate"},
		},
		{
			name:               "output_contract",
			prompt:             looperOutputContractProbeKeyword,
			wantDecision:       "looper_fusion_output_contract_decision",
			wantModel:          looperFusionJudgeModel,
			mustContain:        []string{"The answer is B."},
			checkNoEnvoyBypass: true,
		},
	}

	for _, tc := range cases {
		sessionID := ""
		if tc.checkNoEnvoyBypass {
			sessionID = fmt.Sprintf("looper-%s-fallback-%s", tc.name, runID)
		}
		capture, reqErr := captureLooperChatStream(ctx, gateway, tc.prompt, nil, sessionID)
		if reqErr != nil {
			return fmt.Errorf("%s streaming fallback failed: %w", tc.name, reqErr)
		}
		if hdrErr := assertLooperSSEHeaders(capture, tc.wantDecision, tc.wantModel); hdrErr != nil {
			return fmt.Errorf("%s: %w", tc.name, hdrErr)
		}
		summary, parseErr := decodeLooperChatSSE(capture, tc.wantModel, nil)
		if parseErr != nil {
			return fmt.Errorf("%s buffered SSE fallback: %w", tc.name, parseErr)
		}
		var assembled strings.Builder
		for _, text := range summary.ByChoice {
			assembled.WriteString(text)
			assembled.WriteByte('\n')
		}
		for _, needle := range tc.mustContain {
			if !strings.Contains(assembled.String(), needle) {
				return fmt.Errorf("%s assembled SSE text %q missing %q", tc.name, assembled.String(), needle)
			}
		}
		for _, forbidden := range tc.mustNotContain {
			if strings.Contains(assembled.String(), forbidden) || strings.Contains(string(capture.RawBody), forbidden) {
				return fmt.Errorf("%s SSE fallback leaked forbidden content %q", tc.name, forbidden)
			}
		}
		if tc.checkNoEnvoyBypass {
			observed, upstreamModel, lookupErr := lookupShortCircuitDispatch(ctx, backend, sessionID)
			if lookupErr != nil {
				return fmt.Errorf("%s fallback observation: %w", tc.name, lookupErr)
			}
			if observed {
				return fmt.Errorf("%s fallback unexpectedly dispatched directly through Envoy (model=%q)", tc.name, upstreamModel)
			}
		}
	}
	return nil
}

// ---------------------------------------------------------------------------
// 5. Mid-Stream Client Cancellation
// ---------------------------------------------------------------------------

func testLooperFusionStreamingCancellation(
	ctx context.Context,
	client *kubernetes.Clientset,
	opts pkgtestcases.TestCaseOptions,
) error {
	gateway, err := fixtures.OpenServiceSession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer gateway.Close()

	backend, err := openLooperMockerSession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer backend.Close()

	management, err := fixtures.OpenRouterAPISession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer management.Close()

	sessionID := fmt.Sprintf("looper-stream-cancel-%d", time.Now().UnixNano())
	streamCtx, cancel := context.WithCancel(ctx)
	streamCancelled := false
	defer func() {
		cancel()
		if !streamCancelled {
			releaseCtx, releaseCancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
			defer releaseCancel()
			_, _ = heldStreamState(releaseCtx, backend, sessionID, "/release")
		}
	}()

	req, err := newLooperStreamRequest(
		streamCtx,
		gateway,
		localChatCompletionsPath,
		looperChatStreamBody(looperFusionNoneProbeKeyword+" __mock_held_stream__", nil),
		map[string]string{shortCircuitSessionHeader: sessionID},
	)
	if err != nil {
		return err
	}

	resp, err := gateway.HTTPClient(90 * time.Second).Do(req)
	if err != nil {
		return fmt.Errorf("open held fusion synthesis stream: %w", err)
	}
	defer func() {
		cancel()
		_ = resp.Body.Close()
	}()

	if resp.StatusCode != http.StatusOK || !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") {
		return fmt.Errorf("held fusion stream status=%d content-type=%q", resp.StatusCode, resp.Header.Get("Content-Type"))
	}
	replayID := resp.Header.Get("x-vsr-replay-id")
	if replayID == "" {
		return fmt.Errorf("held fusion stream missing x-vsr-replay-id header")
	}

	firstLine, err := readFirstEvent(bufio.NewReader(resp.Body), 15*time.Second)
	if err != nil {
		return fmt.Errorf("read first held synthesis chunk: %w", err)
	}
	firstData := strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(firstLine), "data:"))
	var firstChunk looperChatStreamChunk
	if unmarshalErr := json.Unmarshal([]byte(firstData), &firstChunk); unmarshalErr != nil {
		return fmt.Errorf("decode first held synthesis chunk: %w (%s)", unmarshalErr, firstData)
	}
	if firstChunk.Model != looperFusionJudgeModel {
		return fmt.Errorf("first held synthesis chunk model = %q, want %q", firstChunk.Model, looperFusionJudgeModel)
	}

	state, err := heldStreamState(ctx, backend, sessionID, "")
	if err != nil {
		return fmt.Errorf("query backend held-stream state: %w", err)
	}
	if state != "holding" {
		return fmt.Errorf("backend held-stream state = %q, want holding", state)
	}

	// Disconnect downstream client mid-synthesis.
	cancel()
	_ = resp.Body.Close()

	deadline := time.Now().Add(15 * time.Second)
	pollTicker := time.NewTicker(150 * time.Millisecond)
	defer pollTicker.Stop()
	for {
		state, err = heldStreamState(ctx, backend, sessionID, "")
		if err == nil && state == "cancelled" {
			streamCancelled = true
			break
		}
		if time.Now().After(deadline) {
			if err != nil {
				return fmt.Errorf("query backend synthesis stream state after client disconnect: %w", err)
			}
			return fmt.Errorf("backend synthesis stream state = %q after client disconnect, want cancelled", state)
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-pollTicker.C:
		}
	}

	// Verify Router Replay converged cleanly to aborted and settled intermediate + partial output tokens.
	abortedRecord, err := awaitLooperReplayRecord(ctx, management, replayID, 15*time.Second, "aborted")
	if err != nil {
		return err
	}
	if abortedRecord.PromptTokens == nil || *abortedRecord.PromptTokens != 11 {
		return fmt.Errorf("aborted replay prompt_tokens = %v, want 11 (intermediate panel prompt tokens)", abortedRecord.PromptTokens)
	}
	if abortedRecord.CompletionTokens == nil || *abortedRecord.CompletionTokens <= 3 {
		return fmt.Errorf("aborted replay completion_tokens = %v, want > 3 (panel completion + estimated partial synthesis)", abortedRecord.CompletionTokens)
	}
	if abortedRecord.TotalTokens == nil || *abortedRecord.TotalTokens != *abortedRecord.PromptTokens+*abortedRecord.CompletionTokens {
		return fmt.Errorf("aborted replay total_tokens = %v, want prompt+completion", abortedRecord.TotalTokens)
	}

	// Follow-up streaming request must succeed cleanly, proving zero panic or leaked concurrency state.
	followUp, err := captureLooperChatStream(ctx, gateway, looperFusionNoneProbeKeyword, nil, "")
	if err != nil {
		return fmt.Errorf("follow-up fusion stream after cancellation failed: %w", err)
	}
	omitUsage := false
	followSummary, err := decodeLooperChatSSE(followUp, looperFusionJudgeModel, &omitUsage)
	if err != nil {
		return fmt.Errorf("follow-up fusion stream parse: %w", err)
	}
	if followSummary.Content != "fusion-none-answer" {
		return fmt.Errorf("follow-up fusion stream content = %q, want fusion-none-answer", followSummary.Content)
	}
	return nil
}

// ---------------------------------------------------------------------------
// Transport Capture & Shared Helpers
// ---------------------------------------------------------------------------

// looperSSEFrame retains both SSE event and data fields; Phase 1 timing
// anchors (FirstContentAt, DoneAt) track OpenAI Chat deltas and [DONE].
type looperSSEFrame struct {
	Event string
	Data  string
}

type looperSSECapture struct {
	StatusCode     int
	Headers        http.Header
	StartedAt      time.Time
	FirstContentAt time.Time
	DoneAt         time.Time
	Frames         []looperSSEFrame
	RawBody        []byte
}

type looperChatStreamChunk struct {
	Object  string `json:"object"`
	Model   string `json:"model"`
	Choices []struct {
		Index        int     `json:"index"`
		FinishReason *string `json:"finish_reason"`
		Delta        struct {
			Content   string `json:"content"`
			ToolCalls []struct {
				ID       string `json:"id"`
				Function struct {
					Name      string `json:"name"`
					Arguments string `json:"arguments"`
				} `json:"function"`
			} `json:"tool_calls"`
		} `json:"delta"`
	} `json:"choices"`
	Usage *streamingUsageFrameUsage `json:"usage"`
}

type looperChatSSESummary struct {
	Content       string
	ContentFrames int
	ByChoice      map[int]string
	UsageFrames   []streamingUsageFrameUsage
	Chunks        []looperChatStreamChunk
}

type looperReplaySnapshot struct {
	ID               string   `json:"id"`
	OriginalModel    string   `json:"original_model"`
	SelectedModel    string   `json:"selected_model"`
	SelectionMethod  string   `json:"selection_method"`
	ResponseBody     string   `json:"response_body"`
	ResponseStatus   int      `json:"response_status"`
	LifecycleState   string   `json:"lifecycle_state"`
	Streaming        bool     `json:"streaming"`
	PromptTokens     *int     `json:"prompt_tokens"`
	CompletionTokens *int     `json:"completion_tokens"`
	TotalTokens      *int     `json:"total_tokens"`
	ActualCost       *float64 `json:"actual_cost"`
}

func openLooperMockerSession(
	ctx context.Context,
	client *kubernetes.Clientset,
	opts pkgtestcases.TestCaseOptions,
) (*fixtures.ServiceSession, error) {
	return fixtures.OpenServiceEndpointSession(ctx, client, opts, "default", "looper-provider-mocker", "8000")
}

func looperChatStreamBody(prompt string, extra map[string]any) map[string]any {
	body := map[string]any{
		"model":  looperStreamPublicEntrypointModel,
		"stream": true,
		"messages": []map[string]string{
			{"role": "user", "content": prompt},
		},
	}
	for k, v := range extra {
		body[k] = v
	}
	return body
}

func newLooperStreamRequest(
	ctx context.Context,
	session *fixtures.ServiceSession,
	path string,
	body map[string]any,
	headers map[string]string,
) (*http.Request, error) {
	if path == "" {
		path = localChatCompletionsPath
	}
	payload, err := json.Marshal(body)
	if err != nil {
		return nil, fmt.Errorf("marshal looper streaming request: %w", err)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(session.BaseURL(), "/")+path, bytes.NewReader(payload))
	if err != nil {
		return nil, fmt.Errorf("create looper streaming request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")
	req.Header.Set("x-vsr-debug", "true")
	for key, value := range headers {
		req.Header.Set(key, value)
	}
	return req, nil
}

func captureLooperChatStream(
	ctx context.Context,
	session *fixtures.ServiceSession,
	prompt string,
	extra map[string]any,
	sessionID string,
) (*looperSSECapture, error) {
	var headers map[string]string
	if sessionID != "" {
		headers = map[string]string{shortCircuitSessionHeader: sessionID}
	}
	return captureLooperSSEStream(ctx, session, localChatCompletionsPath, looperChatStreamBody(prompt, extra), headers)
}

// captureLooperSSEStream streams an SSE response through Envoy and records
// per-frame arrival anchors (FirstContentAt, DoneAt) without buffering via io.ReadAll.
func captureLooperSSEStream(
	ctx context.Context,
	session *fixtures.ServiceSession,
	path string,
	body map[string]any,
	headers map[string]string,
) (*looperSSECapture, error) {
	req, err := newLooperStreamRequest(ctx, session, path, body, headers)
	if err != nil {
		return nil, err
	}
	startedAt := time.Now()
	resp, err := session.HTTPClient(60 * time.Second).Do(req)
	if err != nil {
		return nil, err
	}
	defer func() { _ = resp.Body.Close() }()

	capture := &looperSSECapture{
		StatusCode: resp.StatusCode,
		Headers:    resp.Header.Clone(),
		StartedAt:  startedAt,
	}
	if resp.StatusCode != http.StatusOK || !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") {
		raw, readErr := io.ReadAll(resp.Body)
		if readErr != nil {
			return nil, fmt.Errorf("read non-SSE looper response (status %d): %w", resp.StatusCode, readErr)
		}
		capture.RawBody = raw
		return capture, nil
	}

	reader := bufio.NewReader(resp.Body)
	var rawBuf bytes.Buffer
	var currentEvent string
	var dataLines []string

	flushEvent := func(now time.Time) {
		if len(dataLines) == 0 && currentEvent == "" {
			return
		}
		data := strings.Join(dataLines, "\n")
		capture.Frames = append(capture.Frames, looperSSEFrame{Event: currentEvent, Data: data})
		if data == "[DONE]" {
			capture.DoneAt = now
		} else if capture.FirstContentAt.IsZero() && chatFrameHasDelta(data) {
			capture.FirstContentAt = now
		}
		currentEvent = ""
		dataLines = dataLines[:0]
	}

	for {
		line, readErr := reader.ReadString('\n')
		now := time.Now()
		if len(line) > 0 {
			rawBuf.WriteString(line)
			trimmed := strings.TrimRight(line, "\r\n")
			switch {
			case trimmed == "":
				flushEvent(now)
			case strings.HasPrefix(trimmed, "event:"):
				currentEvent = strings.TrimSpace(strings.TrimPrefix(trimmed, "event:"))
			case strings.HasPrefix(trimmed, "data:"):
				dataLines = append(dataLines, strings.TrimSpace(strings.TrimPrefix(trimmed, "data:")))
			}
		}
		if readErr != nil {
			if errors.Is(readErr, io.EOF) {
				if len(dataLines) > 0 || currentEvent != "" {
					capture.RawBody = rawBuf.Bytes()
					return capture, fmt.Errorf("unterminated trailing SSE event: %w", io.ErrUnexpectedEOF)
				}
				break
			}
			capture.RawBody = rawBuf.Bytes()
			return capture, readErr
		}
	}

	capture.RawBody = rawBuf.Bytes()
	return capture, nil
}

func chatFrameHasDelta(data string) bool {
	var chunk looperChatStreamChunk
	if err := json.Unmarshal([]byte(data), &chunk); err != nil {
		return false
	}
	for _, choice := range chunk.Choices {
		if choice.Delta.Content != "" || len(choice.Delta.ToolCalls) > 0 {
			return true
		}
	}
	return false
}

func assertLooperSSEHeaders(capture *looperSSECapture, wantDecision, wantSelectedModel string) error {
	if capture.StatusCode != http.StatusOK {
		return fmt.Errorf("status = %d, want 200: %s", capture.StatusCode, truncateString(string(capture.RawBody), 400))
	}
	if ct := capture.Headers.Get("Content-Type"); !strings.HasPrefix(ct, "text/event-stream") {
		return fmt.Errorf("Content-Type = %q, want text/event-stream", ct)
	}
	if got := capture.Headers.Get(responsePathHeader); got != "looper" {
		return fmt.Errorf("%s = %q, want looper", responsePathHeader, got)
	}
	if wantDecision != "" {
		if got := capture.Headers.Get("x-vsr-selected-decision"); got != wantDecision {
			return fmt.Errorf("x-vsr-selected-decision = %q, want %q", got, wantDecision)
		}
	}
	if wantSelectedModel != "" {
		if got := capture.Headers.Get("x-vsr-selected-model"); got != wantSelectedModel {
			return fmt.Errorf("x-vsr-selected-model = %q, want %q", got, wantSelectedModel)
		}
	}
	return nil
}

func decodeLooperChatSSE(
	capture *looperSSECapture,
	wantPublicModel string,
	usageOptIn *bool,
) (looperChatSSESummary, error) {
	if len(capture.Frames) < 2 || capture.Frames[len(capture.Frames)-1].Data != "[DONE]" {
		return looperChatSSESummary{}, fmt.Errorf("SSE stream incomplete or missing [DONE] (%d frames): %s",
			len(capture.Frames), truncateString(string(capture.RawBody), 400))
	}

	var content strings.Builder
	byChoice := map[int]*strings.Builder{}
	summary := looperChatSSESummary{
		ByChoice: map[int]string{},
		Chunks:   make([]looperChatStreamChunk, 0, len(capture.Frames)-1),
	}

	for idx, frame := range capture.Frames[:len(capture.Frames)-1] {
		var chunk looperChatStreamChunk
		if err := json.Unmarshal([]byte(frame.Data), &chunk); err != nil {
			return looperChatSSESummary{}, fmt.Errorf("frame %d invalid JSON: %w (%s)", idx, err, truncateString(frame.Data, 300))
		}
		if chunk.Object != "chat.completion.chunk" {
			return looperChatSSESummary{}, fmt.Errorf("frame %d object = %q, want chat.completion.chunk", idx, chunk.Object)
		}
		if wantPublicModel != "" && chunk.Model != wantPublicModel {
			return looperChatSSESummary{}, fmt.Errorf("frame %d model = %q, want public model %q", idx, chunk.Model, wantPublicModel)
		}
		if usageOptIn != nil {
			var rawObj map[string]json.RawMessage
			if err := json.Unmarshal([]byte(frame.Data), &rawObj); err != nil {
				return looperChatSSESummary{}, fmt.Errorf("frame %d raw decode: %w", idx, err)
			}
			_, hasUsageField := rawObj["usage"]
			if !*usageOptIn && hasUsageField {
				return looperChatSSESummary{}, fmt.Errorf("frame %d leaked usage field when client omitted include_usage: %s", idx, frame.Data)
			}
			if *usageOptIn && !hasUsageField {
				return looperChatSSESummary{}, fmt.Errorf("frame %d missing usage field when client opted into include_usage: %s", idx, frame.Data)
			}
		}
		if chunk.Usage != nil {
			summary.UsageFrames = append(summary.UsageFrames, *chunk.Usage)
		}
		for _, choice := range chunk.Choices {
			if choice.Delta.Content != "" {
				content.WriteString(choice.Delta.Content)
				summary.ContentFrames++
				buf := byChoice[choice.Index]
				if buf == nil {
					buf = &strings.Builder{}
					byChoice[choice.Index] = buf
				}
				buf.WriteString(choice.Delta.Content)
			}
		}
		summary.Chunks = append(summary.Chunks, chunk)
	}

	summary.Content = content.String()
	for idx, buf := range byChoice {
		summary.ByChoice[idx] = buf.String()
	}
	return summary, nil
}

func awaitLooperReplayRecord(
	ctx context.Context,
	apiSession *fixtures.ServiceSession,
	replayID string,
	timeout time.Duration,
	wantStates ...string,
) (*looperReplaySnapshot, error) {
	if strings.TrimSpace(replayID) == "" {
		return nil, fmt.Errorf("missing x-vsr-replay-id header")
	}
	deadline := time.Now().Add(timeout)
	ticker := time.NewTicker(150 * time.Millisecond)
	defer ticker.Stop()

	var lastSnapshot *looperReplaySnapshot
	var lastBody string
	for {
		resp, err := fixtures.DoGETRequest(
			ctx,
			apiSession.HTTPClient(10*time.Second),
			apiSession.URL("/api/v1/observability/replays/"+replayID),
		)
		if err == nil && resp.StatusCode == http.StatusOK {
			lastBody = string(resp.Body)
			var snapshot looperReplaySnapshot
			if decodeErr := resp.DecodeJSON(&snapshot); decodeErr != nil {
				return nil, fmt.Errorf("decode replay record %s: %w (%s)", replayID, decodeErr, truncateString(lastBody, 300))
			}
			lastSnapshot = &snapshot
			if len(wantStates) == 0 || slices.Contains(wantStates, snapshot.LifecycleState) {
				return &snapshot, nil
			}
		}
		if time.Now().After(deadline) {
			if lastSnapshot != nil {
				return nil, fmt.Errorf("replay %s stayed in lifecycle_state=%q, want %v (body: %s)",
					replayID, lastSnapshot.LifecycleState, wantStates, truncateString(lastBody, 400))
			}
			return nil, fmt.Errorf("replay %s never became readable within %s", replayID, timeout)
		}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-ticker.C:
		}
	}
}

func assertReplayTokenTotals(record *looperReplaySnapshot, wantPrompt, wantCompletion, wantTotal int) error {
	if record.PromptTokens == nil || record.CompletionTokens == nil || record.TotalTokens == nil {
		return fmt.Errorf("replay %s token fields incomplete: prompt=%v completion=%v total=%v",
			record.ID, record.PromptTokens, record.CompletionTokens, record.TotalTokens)
	}
	if *record.PromptTokens != wantPrompt || *record.CompletionTokens != wantCompletion || *record.TotalTokens != wantTotal {
		return fmt.Errorf("replay %s usage = (%d, %d, %d), want (%d, %d, %d)",
			record.ID, *record.PromptTokens, *record.CompletionTokens, *record.TotalTokens,
			wantPrompt, wantCompletion, wantTotal)
	}
	return nil
}
