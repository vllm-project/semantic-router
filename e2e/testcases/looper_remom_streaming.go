package testcases

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"time"

	"k8s.io/client-go/kubernetes"

	"github.com/vllm-project/semantic-router/e2e/pkg/fixtures"
	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

const (
	looperReMoMStreamProbeKeyword         = "__LOOPER_REMOM_STREAM_PROBE__"
	looperReMoMOutputContractProbeKeyword = "__LOOPER_REMOM_OUTPUT_CONTRACT_PROBE__"
	looperReMoMDecision                   = "looper_remom_streaming_decision"
	looperReMoMPanelModel                 = "fusion-panel-valid"
)

func init() {
	pkgtestcases.Register("looper-remom-streaming-native-final", pkgtestcases.TestCase{
		Description: "Buffer ReMoM candidate rounds, stream final synthesis through Envoy, and settle Replay usage and trace",
		Tags:        []string{"kubernetes", "routing", "looper", "remom", "streaming", "observability"},
		Fn:          testLooperReMoMStreamingNativeFinal,
	})
	pkgtestcases.Register("looper-remom-streaming-cancellation", pkgtestcases.TestCase{
		Description: "Propagate a downstream disconnect to an active ReMoM final synthesis stream and settle aborted Replay usage",
		Tags:        []string{"kubernetes", "routing", "looper", "remom", "streaming"},
		Fn:          testLooperReMoMStreamingCancellation,
	})
}

func testLooperReMoMStreamingNativeFinal(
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

	counters, err := openFusionBackendCounters(ctx, client, opts)
	if err != nil {
		return err
	}
	defer counters.close()
	if err = counters.reset(ctx); err != nil {
		return err
	}

	sessionID := fmt.Sprintf("looper-remom-native-%d", time.Now().UnixNano())
	capture, err := captureLooperChatStream(
		ctx,
		gateway,
		looperReMoMStreamProbeKeyword+" "+looperStreamPacedMarker,
		map[string]any{"stream_options": map[string]any{"include_usage": true}},
		sessionID,
	)
	if err != nil {
		return fmt.Errorf("paced ReMoM stream failed: %w", err)
	}
	if err = assertLooperSSEHeaders(capture, looperReMoMDecision, looperFusionJudgeModel); err != nil {
		return err
	}
	wantUsage := true
	summary, err := decodeLooperChatSSE(capture, looperFusionJudgeModel, &wantUsage)
	if err != nil {
		return fmt.Errorf("ReMoM SSE contract: %w", err)
	}
	if summary.Content != "remom-synthesized-answer" {
		return fmt.Errorf("ReMoM synthesis content = %q, want remom-synthesized-answer", summary.Content)
	}
	if summary.ContentFrames < 4 {
		return fmt.Errorf("ReMoM synthesis emitted %d content frames, want at least 4", summary.ContentFrames)
	}
	streamTail := capture.DoneAt.Sub(capture.FirstContentAt)
	if capture.FirstContentAt.IsZero() || capture.DoneAt.IsZero() || streamTail < 450*time.Millisecond {
		return fmt.Errorf("ReMoM final response appears buffered: first=%v done=%v tail=%s",
			capture.FirstContentAt, capture.DoneAt, streamTail)
	}
	// Match the established Fusion public contract: the SSE usage frame is the
	// final provider call, while Replay and internal accounting include every
	// buffered intermediate call.
	if len(summary.UsageFrames) != 1 || summary.UsageFrames[0].PromptTokens != 17 ||
		summary.UsageFrames[0].CompletionTokens != 5 {
		return fmt.Errorf("ReMoM client usage = %+v, want final synthesis usage 17/5/22", summary.UsageFrames)
	}

	calls, err := counters.snapshot(ctx)
	if err != nil {
		return err
	}
	if calls[looperReMoMPanelModel] != 1 || calls[looperFusionJudgeModel] != 1 || len(calls) != 2 {
		return fmt.Errorf("ReMoM upstream dispatch counts = %v, want one buffered panel and one streamed synthesis", calls)
	}

	if trace := routerTrace(capture.Headers)["looper"]; trace.Params["algorithm"] != "remom" ||
		trace.Params["model"] != looperFusionJudgeModel || trace.Params["iterations"] != "2" {
		return fmt.Errorf("unexpected ReMoM x-vsr-trace member: %+v", trace)
	}
	record, err := awaitLooperReplayRecord(ctx, management, capture.Headers.Get("x-vsr-replay-id"), 15*time.Second, "completed")
	if err != nil {
		return err
	}
	if record.SelectionMethod != "remom" || record.SelectedModel != looperFusionJudgeModel {
		return fmt.Errorf("ReMoM replay metadata selected=%q method=%q", record.SelectedModel, record.SelectionMethod)
	}
	if err = assertReplayTokenTotals(record, 28, 8, 36); err != nil {
		return err
	}
	var replayBody map[string]json.RawMessage
	if err = json.Unmarshal([]byte(record.ResponseBody), &replayBody); err != nil {
		return fmt.Errorf("decode ReMoM replay body: %w", err)
	}
	var replayModel string
	if err = json.Unmarshal(replayBody["model"], &replayModel); err != nil {
		return fmt.Errorf("decode ReMoM replay response model: %w", err)
	}
	if replayModel != looperFusionJudgeModel {
		return fmt.Errorf("ReMoM replay response model = %q, want %q", replayModel, looperFusionJudgeModel)
	}
	var rounds []json.RawMessage
	if raw := replayBody["reasoning_mom_responses"]; len(raw) == 0 || json.Unmarshal(raw, &rounds) != nil || len(rounds) != 1 {
		return fmt.Errorf("ReMoM replay body missing one reasoning_mom_responses round: %s", truncateString(record.ResponseBody, 500))
	}

	// An output contract requires the completed final answer and must stay on
	// the accepted buffered path instead of bypassing through Envoy.
	fallbackSession := fmt.Sprintf("looper-remom-output-contract-%d", time.Now().UnixNano())
	buffered, err := captureLooperChatStream(ctx, gateway, looperReMoMOutputContractProbeKeyword, nil, fallbackSession)
	if err != nil {
		return fmt.Errorf("ReMoM output-contract fallback failed: %w", err)
	}
	if err = assertLooperSSEHeaders(buffered, "looper_remom_output_contract_decision", looperFusionJudgeModel); err != nil {
		return err
	}
	bufferedSummary, err := decodeLooperChatSSE(buffered, looperFusionJudgeModel, nil)
	if err != nil {
		return err
	}
	if !strings.Contains(bufferedSummary.Content, "The answer is B.") {
		return fmt.Errorf("ReMoM buffered output-contract content = %q, want rendered choice", bufferedSummary.Content)
	}
	return nil
}

func testLooperReMoMStreamingCancellation(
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

	sessionID := fmt.Sprintf("looper-remom-cancel-%d", time.Now().UnixNano())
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
		looperChatStreamBody(looperReMoMStreamProbeKeyword+" __mock_held_stream__", nil),
		map[string]string{shortCircuitSessionHeader: sessionID},
	)
	if err != nil {
		return err
	}
	resp, err := gateway.HTTPClient(90 * time.Second).Do(req)
	if err != nil {
		return fmt.Errorf("open held ReMoM synthesis stream: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK || !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") {
		return fmt.Errorf("held ReMoM stream status=%d content-type=%q", resp.StatusCode, resp.Header.Get("Content-Type"))
	}
	replayID := resp.Header.Get("x-vsr-replay-id")
	firstLine, err := readFirstEvent(bufio.NewReader(resp.Body), 15*time.Second)
	if err != nil {
		return fmt.Errorf("read first held ReMoM chunk: %w", err)
	}
	var firstChunk looperChatStreamChunk
	firstData := strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(firstLine), "data:"))
	if err = json.Unmarshal([]byte(firstData), &firstChunk); err != nil || firstChunk.Model != looperFusionJudgeModel {
		return fmt.Errorf("invalid first held ReMoM chunk: %s", firstData)
	}
	if state, stateErr := heldStreamState(ctx, backend, sessionID, ""); stateErr != nil {
		return fmt.Errorf("read ReMoM backend held-stream state: %w", stateErr)
	} else if state != "holding" {
		return fmt.Errorf("ReMoM backend held-stream state=%q, want holding", state)
	}

	cancel()
	_ = resp.Body.Close()
	deadline := time.Now().Add(15 * time.Second)
	for time.Now().Before(deadline) {
		state, stateErr := heldStreamState(ctx, backend, sessionID, "")
		if stateErr == nil && state == "cancelled" {
			streamCancelled = true
			break
		}
		time.Sleep(150 * time.Millisecond)
	}
	if !streamCancelled {
		return fmt.Errorf("ReMoM upstream synthesis stream was not cancelled after client disconnect")
	}
	record, err := awaitLooperReplayRecord(ctx, management, replayID, 15*time.Second, "aborted")
	if err != nil {
		return err
	}
	if record.PromptTokens == nil || *record.PromptTokens != 11 || record.CompletionTokens == nil || *record.CompletionTokens <= 3 {
		return fmt.Errorf("aborted ReMoM replay usage prompt=%v completion=%v, want panel usage plus partial synthesis", record.PromptTokens, record.CompletionTokens)
	}

	followUp, err := captureLooperChatStream(ctx, gateway, looperReMoMStreamProbeKeyword, nil, "")
	if err != nil {
		return fmt.Errorf("follow-up ReMoM stream failed: %w", err)
	}
	omitUsage := false
	summary, err := decodeLooperChatSSE(followUp, looperFusionJudgeModel, &omitUsage)
	if err != nil {
		return fmt.Errorf("decode follow-up ReMoM stream: %w", err)
	}
	if summary.Content != "remom-synthesized-answer" {
		return fmt.Errorf("follow-up ReMoM stream content=%q, want remom-synthesized-answer", summary.Content)
	}
	return nil
}
