package testcases

import (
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
	looperWorkflowsStreamProbeKeyword = "__LOOPER_WORKFLOWS_STREAM_PROBE__"
	looperWorkflowsStreamDecision     = "looper_workflows_stream_decision"
	looperWorkflowsWorkerModel        = "workflows-worker"
	looperWorkflowsFinalModel         = "workflows-final"
	looperWorkflowsWorkerAnswer       = "workflows-worker-answer"
	looperWorkflowsFinalAnswer        = "workflows-streamed-final-answer"
)

func init() {
	pkgtestcases.Register("looper-workflows-streaming", pkgtestcases.TestCase{
		Description: "Run Workflows worker steps buffered, stream the final synthesis incrementally through Envoy, and restore the flow trace and aggregate usage in Router Replay",
		Tags:        []string{"kubernetes", "routing", "looper", "workflows", "streaming", "observability"},
		Fn:          testLooperWorkflowsStreaming,
	})
}

func testLooperWorkflowsStreaming(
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

	sessionID := fmt.Sprintf("looper-workflows-stream-%d", time.Now().UnixNano())
	capture, err := captureLooperChatStream(ctx, gateway, looperWorkflowsStreamProbeKeyword+" "+looperStreamPacedMarker, nil, sessionID)
	if err != nil {
		return fmt.Errorf("workflows stream request failed: %w", err)
	}
	if err = assertLooperSSEHeaders(capture, looperWorkflowsStreamDecision, looperWorkflowsFinalModel); err != nil {
		return err
	}
	looperTrace := routerTrace(capture.Headers)["looper"]
	if looperTrace.Params["algorithm"] != "workflows" || looperTrace.Params["model"] != looperWorkflowsFinalModel {
		return fmt.Errorf("unexpected x-vsr-trace looper member: %+v", looperTrace)
	}
	if gotIter := traceParam(capture.Headers, "looper", "iterations"); gotIter != "2" {
		return fmt.Errorf("workflows x-vsr-trace iterations = %q, want 2 (worker + streamed final)", gotIter)
	}

	omitUsage := false
	summary, err := decodeLooperChatSSE(capture, looperStreamPublicEntrypointModel, &omitUsage)
	if err != nil {
		return fmt.Errorf("workflows stream invalid: %w", err)
	}
	if summary.Content != looperWorkflowsFinalAnswer {
		return fmt.Errorf("workflows stream content = %q, want %q", summary.Content, looperWorkflowsFinalAnswer)
	}
	if summary.ContentFrames < 4 {
		return fmt.Errorf("workflows stream emitted %d content frame(s), want >= 4 incremental chunks", summary.ContentFrames)
	}
	if capture.FirstContentAt.IsZero() || capture.DoneAt.IsZero() {
		return fmt.Errorf("workflows stream missing timing anchors: firstContent=%v done=%v", capture.FirstContentAt, capture.DoneAt)
	}
	// provider-mocker paces the final model's chunks 250ms apart; a buffered
	// answer resliced into SSE would finish within milliseconds of its first delta.
	streamTail := capture.DoneAt.Sub(capture.FirstContentAt)
	if streamTail < 450*time.Millisecond {
		return fmt.Errorf("first content delta arrived only %s before [DONE] (want >= 450ms); final synthesis appears buffered instead of Envoy STREAMED", streamTail)
	}
	if strings.Contains(string(capture.RawBody), `"flow"`) {
		return fmt.Errorf("public Chat SSE leaked top-level flow trace extension: %s", truncateString(string(capture.RawBody), 400))
	}

	dispatched, err := lookupStreamingUsageDispatch(ctx, backend, sessionID)
	if err != nil {
		return fmt.Errorf("observe upstream final dispatch: %w", err)
	}
	if gotModel, _ := dispatched["model"].(string); gotModel != looperWorkflowsFinalModel {
		return fmt.Errorf("upstream final model = %q, want %q", gotModel, looperWorkflowsFinalModel)
	}
	if gotStream, _ := dispatched["stream"].(bool); !gotStream {
		return fmt.Errorf("upstream final dispatch did not set stream=true: %v", dispatched["stream"])
	}
	if !strings.Contains(fmt.Sprint(dispatched["messages"]), looperWorkflowsWorkerAnswer) {
		return fmt.Errorf("upstream final dispatch is missing the buffered worker answer: %s", truncateString(fmt.Sprint(dispatched["messages"]), 400))
	}

	replayID := capture.Headers.Get("x-vsr-replay-id")
	record, err := awaitLooperReplayRecord(ctx, management, replayID, 15*time.Second, "completed")
	if err != nil {
		return err
	}
	if !record.Streaming || record.ResponseStatus != http.StatusOK {
		return fmt.Errorf("replay %s streaming=%v status=%d, want true and 200", replayID, record.Streaming, record.ResponseStatus)
	}
	if record.SelectedModel != looperWorkflowsFinalModel || record.SelectionMethod != "workflows" {
		return fmt.Errorf("replay %s model metadata mismatch: selected=%q method=%q", replayID, record.SelectedModel, record.SelectionMethod)
	}
	// worker 7+2 buffered, final 9+4 streamed.
	if err = assertReplayTokenTotals(record, 16, 6, 22); err != nil {
		return fmt.Errorf("workflows replay usage: %w", err)
	}
	if err = validateLooperWorkflowFlowTrace([]byte(record.ResponseBody)); err != nil {
		return fmt.Errorf("replay snapshot did not restore the flow trace: %w (body: %s)", err, truncateString(record.ResponseBody, 500))
	}

	if opts.SetDetails != nil {
		opts.SetDetails(map[string]any{
			"ttft_ms":        capture.FirstContentAt.Sub(capture.StartedAt).Milliseconds(),
			"stream_tail_ms": streamTail.Milliseconds(),
			"content_chunks": summary.ContentFrames,
		})
	}
	return nil
}

func validateLooperWorkflowFlowTrace(body []byte) error {
	var response struct {
		Flow struct {
			Steps []struct {
				Responses []struct {
					Model   string `json:"model"`
					Content string `json:"content"`
				} `json:"responses"`
			} `json:"steps"`
		} `json:"flow"`
	}
	if err := json.Unmarshal(body, &response); err != nil {
		return fmt.Errorf("decode replay body: %w", err)
	}
	for _, step := range response.Flow.Steps {
		for _, resp := range step.Responses {
			if resp.Model == looperWorkflowsWorkerModel && resp.Content == looperWorkflowsWorkerAnswer {
				return nil
			}
		}
	}
	return fmt.Errorf("flow trace has no %s step response", looperWorkflowsWorkerModel)
}
