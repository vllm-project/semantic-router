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

const localResponsesPath = "/v1/responses"

func init() {
	pkgtestcases.Register("looper-fusion-streaming-responses", pkgtestcases.TestCase{
		Description: "Stream Fusion synthesis to an OpenAI Responses client as native response.* events with the public model, a Router response id, stored follow-up turns, tool-call deltas and Replay accounting",
		Tags:        []string{"kubernetes", "routing", "looper", "fusion", "streaming", "response-api"},
		Fn:          testLooperFusionStreamingResponses,
	})
	pkgtestcases.Register("looper-fusion-streaming-responses-cancellation", pkgtestcases.TestCase{
		Description: "Settle an OpenAI Responses Fusion synthesis stream the client abandons as aborted and never store it",
		Tags:        []string{"kubernetes", "routing", "looper", "fusion", "streaming", "response-api"},
		Fn:          testLooperFusionStreamingResponsesCancellation,
	})
}

type looperResponsesEvent struct {
	Type  string `json:"type"`
	Delta string `json:"delta"`
	Item  *struct {
		Type string `json:"type"`
		Name string `json:"name"`
	} `json:"item"`
	Response *struct {
		ID                 string `json:"id"`
		Model              string `json:"model"`
		PreviousResponseID string `json:"previous_response_id"`
	} `json:"response"`
}

type looperResponsesSummary struct {
	ResponseID     string
	Text           string
	TextDeltas     int
	Arguments      string
	ArgumentDeltas int
	FunctionNames  []string
}

func testLooperFusionStreamingResponses(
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

	// Paced synthesis: the first text delta must arrive well before response.completed.
	sessionID := fmt.Sprintf("looper-responses-paced-%d", time.Now().UnixNano())
	paced, err := captureLooperResponsesStream(ctx, gateway, looperFusionNoneProbeKeyword+" "+looperStreamPacedMarker, nil, sessionID)
	if err != nil {
		return fmt.Errorf("paced Responses stream request failed: %w", err)
	}
	if err = assertLooperSSEHeaders(paced, "looper_fusion_none_decision", looperFusionJudgeModel); err != nil {
		return err
	}
	pacedSummary, err := decodeLooperResponsesSSE(paced, "")
	if err != nil {
		return fmt.Errorf("paced Responses stream invalid: %w", err)
	}
	if pacedSummary.Text != "fusion-none-answer" || pacedSummary.TextDeltas < 4 {
		return fmt.Errorf("paced Responses stream text = %q over %d delta(s), want fusion-none-answer over >= 4", pacedSummary.Text, pacedSummary.TextDeltas)
	}
	if paced.FirstContentAt.IsZero() || paced.DoneAt.IsZero() {
		return fmt.Errorf("paced Responses stream missing timing anchors: firstContent=%v done=%v", paced.FirstContentAt, paced.DoneAt)
	}
	streamTail := paced.DoneAt.Sub(paced.FirstContentAt)
	if streamTail < 450*time.Millisecond {
		return fmt.Errorf("first text delta arrived only %s before response.completed (want >= 450ms); the stream looks buffered", streamTail)
	}
	dispatched, err := lookupStreamingUsageDispatch(ctx, backend, sessionID)
	if err != nil {
		return fmt.Errorf("observe upstream synthesis dispatch: %w", err)
	}
	if gotStream, _ := dispatched["stream"].(bool); !gotStream {
		return fmt.Errorf("upstream synthesis dispatch did not set stream=true: %v", dispatched["stream"])
	}

	// The streamed turn is stored under its public id and continues a conversation.
	if err = assertStoredLooperResponse(ctx, gateway, pacedSummary.ResponseID, "fusion-none-answer"); err != nil {
		return err
	}
	followUp, err := captureLooperResponsesStream(ctx, gateway, looperFusionNoneProbeKeyword, map[string]any{
		"previous_response_id": pacedSummary.ResponseID,
	}, "")
	if err != nil {
		return fmt.Errorf("previous_response_id follow-up failed: %w", err)
	}
	if err = assertLooperSSEHeaders(followUp, "looper_fusion_none_decision", looperFusionJudgeModel); err != nil {
		return fmt.Errorf("previous_response_id follow-up: %w", err)
	}
	followSummary, err := decodeLooperResponsesSSE(followUp, pacedSummary.ResponseID)
	if err != nil {
		return fmt.Errorf("previous_response_id follow-up invalid: %w", err)
	}
	if followSummary.ResponseID == pacedSummary.ResponseID {
		return fmt.Errorf("follow-up reused response id %q", followSummary.ResponseID)
	}

	// Tool-call arguments stream as function_call_arguments deltas.
	toolCapture, err := captureLooperResponsesStream(ctx, gateway,
		looperFusionNoneProbeKeyword+" __mock_tool_call__ __mock_tool_name:lookup_weather:__",
		map[string]any{"tools": []map[string]any{{
			"type":        "function",
			"name":        "lookup_weather",
			"description": "Look up current weather",
			"parameters": map[string]any{
				"type":       "object",
				"properties": map[string]any{"query": map[string]any{"type": "string"}},
			},
		}}}, "")
	if err != nil {
		return fmt.Errorf("tool-call Responses stream failed: %w", err)
	}
	if err = assertLooperSSEHeaders(toolCapture, "looper_fusion_none_decision", looperFusionJudgeModel); err != nil {
		return err
	}
	toolSummary, err := decodeLooperResponsesSSE(toolCapture, "")
	if err != nil {
		return fmt.Errorf("tool-call Responses stream invalid: %w", err)
	}
	if len(toolSummary.FunctionNames) == 0 || toolSummary.FunctionNames[0] != "lookup_weather" {
		return fmt.Errorf("tool-call function items = %v, want lookup_weather", toolSummary.FunctionNames)
	}
	if toolSummary.ArgumentDeltas < 2 {
		return fmt.Errorf("expected incremental function_call_arguments deltas >= 2, got %d", toolSummary.ArgumentDeltas)
	}
	var parsedArgs map[string]any
	if unmarshalErr := json.Unmarshal([]byte(toolSummary.Arguments), &parsedArgs); unmarshalErr != nil || parsedArgs["query"] != "weather" {
		return fmt.Errorf("tool-call reassembled arguments = %q, want {\"query\":\"weather\"}", toolSummary.Arguments)
	}

	// Replay settles panel plus synthesis usage and restores the Fusion trace.
	traceCapture, err := captureLooperResponsesStream(ctx, gateway, looperFusionSynthesisProbeKeyword, nil, "")
	if err != nil {
		return fmt.Errorf("traced Responses stream failed: %w", err)
	}
	if err = assertLooperSSEHeaders(traceCapture, "looper_fusion_synthesis_trace_decision", looperFusionJudgeModel); err != nil {
		return err
	}
	if _, err = decodeLooperResponsesSSE(traceCapture, ""); err != nil {
		return fmt.Errorf("traced Responses stream invalid: %w", err)
	}
	if strings.Contains(string(traceCapture.RawBody), `"fusion"`) {
		return fmt.Errorf("public Responses stream leaked the fusion trace extension")
	}
	replayID := traceCapture.Headers.Get("x-vsr-replay-id")
	record, err := awaitLooperReplayRecord(ctx, management, replayID, 15*time.Second, "completed")
	if err != nil {
		return err
	}
	if !record.Streaming || record.OriginalModel != looperStreamPublicEntrypointModel || record.SelectionMethod != "fusion" {
		return fmt.Errorf("replay %s streaming=%v original=%q method=%q", replayID, record.Streaming, record.OriginalModel, record.SelectionMethod)
	}
	if err = assertReplayTokenTotals(record, 28, 8, 36); err != nil {
		return fmt.Errorf("traced Responses replay usage: %w", err)
	}
	if err = validateLooperResponsesSynthesisTrace([]byte(record.ResponseBody)); err != nil {
		return fmt.Errorf("replay snapshot did not restore the fusion trace: %w (body: %s)", err, truncateString(record.ResponseBody, 500))
	}

	if opts.SetDetails != nil {
		opts.SetDetails(map[string]any{
			"ttft_ms":        paced.FirstContentAt.Sub(paced.StartedAt).Milliseconds(),
			"stream_tail_ms": streamTail.Milliseconds(),
			"text_deltas":    pacedSummary.TextDeltas,
		})
	}
	return nil
}

func testLooperFusionStreamingResponsesCancellation(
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

	sessionID := fmt.Sprintf("looper-responses-cancel-%d", time.Now().UnixNano())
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

	req, err := newLooperStreamRequest(streamCtx, gateway, localResponsesPath,
		looperResponsesStreamBody(looperFusionNoneProbeKeyword+" __mock_held_stream__", nil),
		map[string]string{shortCircuitSessionHeader: sessionID})
	if err != nil {
		return err
	}
	resp, err := gateway.HTTPClient(90 * time.Second).Do(req)
	if err != nil {
		return fmt.Errorf("open held Responses synthesis stream: %w", err)
	}
	defer func() {
		cancel()
		_ = resp.Body.Close()
	}()
	if resp.StatusCode != http.StatusOK || !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") {
		return fmt.Errorf("held Responses stream status=%d content-type=%q", resp.StatusCode, resp.Header.Get("Content-Type"))
	}
	replayID := resp.Header.Get("x-vsr-replay-id")
	if replayID == "" {
		return fmt.Errorf("held Responses stream missing x-vsr-replay-id header")
	}

	firstLine, err := readFirstEvent(bufio.NewReader(resp.Body), 15*time.Second)
	if err != nil {
		return fmt.Errorf("read first held Responses event: %w", err)
	}
	var created looperResponsesEvent
	firstData := strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(firstLine), "data:"))
	if unmarshalErr := json.Unmarshal([]byte(firstData), &created); unmarshalErr != nil {
		return fmt.Errorf("decode first held Responses event: %w (%s)", unmarshalErr, firstData)
	}
	if created.Response == nil {
		return fmt.Errorf("first held Responses event carries no response object: %s", firstData)
	}
	if created.Type != "response.created" || created.Response.Model != looperStreamPublicEntrypointModel {
		return fmt.Errorf("first held Responses event type=%q model=%q, want response.created and %q",
			created.Type, created.Response.Model, looperStreamPublicEntrypointModel)
	}

	state, err := heldStreamState(ctx, backend, sessionID, "")
	if err != nil {
		return fmt.Errorf("query backend held-stream state: %w", err)
	}
	if state != "holding" {
		return fmt.Errorf("backend held-stream state = %q, want holding", state)
	}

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

	if _, err = awaitLooperReplayRecord(ctx, management, replayID, 15*time.Second, "aborted"); err != nil {
		return err
	}
	stored, err := fixtures.DoGETRequest(ctx, gateway.HTTPClient(10*time.Second),
		strings.TrimRight(gateway.BaseURL(), "/")+localResponsesPath+"/"+created.Response.ID)
	if err != nil {
		return fmt.Errorf("read aborted Responses turn: %w", err)
	}
	if stored.StatusCode != http.StatusNotFound {
		return fmt.Errorf("aborted Responses turn %s lookup status = %d, want 404: %s",
			created.Response.ID, stored.StatusCode, truncateString(string(stored.Body), 300))
	}
	var notFound fixtures.APIErrorResponse
	if err = json.Unmarshal(stored.Body, &notFound); err != nil || !strings.Contains(notFound.Error.Message, created.Response.ID) {
		return fmt.Errorf("aborted Responses turn lookup did not return the Router's error: %s", truncateString(string(stored.Body), 300))
	}
	return nil
}

func looperResponsesStreamBody(prompt string, extra map[string]any) map[string]any {
	body := map[string]any{
		"model":  looperStreamPublicEntrypointModel,
		"stream": true,
		"store":  true,
		"input":  prompt,
	}
	for k, v := range extra {
		body[k] = v
	}
	return body
}

func captureLooperResponsesStream(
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
	return captureLooperSSEStream(ctx, session, localResponsesPath, looperResponsesStreamBody(prompt, extra), headers)
}

// decodeLooperResponsesSSE checks the public Responses stream contract: every
// response object carries one Router-owned id and the public model, and the
// stream ends with response.completed.
func decodeLooperResponsesSSE(capture *looperSSECapture, wantPreviousID string) (looperResponsesSummary, error) {
	summary := looperResponsesSummary{}
	if len(capture.Frames) < 3 || capture.Frames[len(capture.Frames)-1].Event != "response.completed" {
		return summary, fmt.Errorf("stream incomplete or missing response.completed (%d frames): %s",
			len(capture.Frames), truncateString(string(capture.RawBody), 400))
	}
	var text, arguments strings.Builder
	for idx, frame := range capture.Frames {
		var event looperResponsesEvent
		if err := json.Unmarshal([]byte(frame.Data), &event); err != nil {
			return summary, fmt.Errorf("frame %d invalid JSON: %w (%s)", idx, err, truncateString(frame.Data, 300))
		}
		if event.Type != frame.Event {
			return summary, fmt.Errorf("frame %d event %q carries type %q", idx, frame.Event, event.Type)
		}
		switch event.Type {
		case "response.output_text.delta":
			text.WriteString(event.Delta)
			summary.TextDeltas++
		case "response.function_call_arguments.delta":
			arguments.WriteString(event.Delta)
			summary.ArgumentDeltas++
		case "response.output_item.added":
			if event.Item != nil && event.Item.Type == "function_call" {
				summary.FunctionNames = append(summary.FunctionNames, event.Item.Name)
			}
		}
		if event.Response == nil {
			continue
		}
		if !strings.HasPrefix(event.Response.ID, "resp_") {
			return summary, fmt.Errorf("frame %d response id %q is not a Router response id", idx, event.Response.ID)
		}
		if summary.ResponseID == "" {
			summary.ResponseID = event.Response.ID
		} else if event.Response.ID != summary.ResponseID {
			return summary, fmt.Errorf("frame %d response id %q, want %q", idx, event.Response.ID, summary.ResponseID)
		}
		if event.Response.Model != looperStreamPublicEntrypointModel {
			return summary, fmt.Errorf("frame %d model = %q, want public model %q", idx, event.Response.Model, looperStreamPublicEntrypointModel)
		}
		if event.Response.PreviousResponseID != wantPreviousID {
			return summary, fmt.Errorf("frame %d previous_response_id = %q, want %q", idx, event.Response.PreviousResponseID, wantPreviousID)
		}
	}
	summary.Text = text.String()
	summary.Arguments = arguments.String()
	return summary, nil
}

func assertStoredLooperResponse(ctx context.Context, gateway *fixtures.ServiceSession, responseID, wantText string) error {
	resp, err := fixtures.DoGETRequest(ctx, gateway.HTTPClient(10*time.Second),
		strings.TrimRight(gateway.BaseURL(), "/")+localResponsesPath+"/"+responseID)
	if err != nil {
		return fmt.Errorf("read stored Responses turn %s: %w", responseID, err)
	}
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("stored Responses turn %s status = %d: %s", responseID, resp.StatusCode, truncateString(string(resp.Body), 300))
	}
	var stored struct {
		ID         string `json:"id"`
		Model      string `json:"model"`
		Status     string `json:"status"`
		OutputText string `json:"output_text"`
	}
	if err = json.Unmarshal(resp.Body, &stored); err != nil {
		return fmt.Errorf("decode stored Responses turn %s: %w", responseID, err)
	}
	if stored.ID != responseID || stored.Model != looperStreamPublicEntrypointModel || stored.Status != "completed" || stored.OutputText != wantText {
		return fmt.Errorf("stored Responses turn = %+v, want id %q, model %q, completed, text %q",
			stored, responseID, looperStreamPublicEntrypointModel, wantText)
	}
	return nil
}

func validateLooperResponsesSynthesisTrace(body []byte) error {
	var response struct {
		Object string `json:"object"`
		Fusion struct {
			Responses []struct {
				Model string `json:"model"`
			} `json:"responses"`
			FailedModels []struct {
				Model string `json:"model"`
			} `json:"failed_models"`
		} `json:"fusion"`
	}
	if err := json.Unmarshal(body, &response); err != nil {
		return fmt.Errorf("decode traced Responses synthesis: %w", err)
	}
	if response.Object != "response" {
		return fmt.Errorf("replay object = %q, want response", response.Object)
	}
	if len(response.Fusion.Responses) != 1 || response.Fusion.Responses[0].Model != "fusion-panel-valid" {
		return fmt.Errorf("traced synthesis lost the usable panel evidence")
	}
	if len(response.Fusion.FailedModels) != 1 || response.Fusion.FailedModels[0].Model != "fusion-panel-fail" {
		return fmt.Errorf("traced synthesis lost the failed panel evidence")
	}
	return nil
}
