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

const looperMessagesPath = "/v1/messages"

func init() {
	pkgtestcases.Register("looper-fusion-streaming-messages", pkgtestcases.TestCase{
		Description: "Stream Fusion synthesis to an Anthropic Messages client as native Messages events with the public model, text arriving well before message_stop, tool use and Replay accounting",
		Tags:        []string{"kubernetes", "routing", "looper", "fusion", "streaming", "anthropic"},
		Fn:          testLooperFusionStreamingMessages,
	})
	pkgtestcases.Register("looper-fusion-streaming-messages-cancellation", pkgtestcases.TestCase{
		Description: "Cancel the backend and settle Replay as aborted when an Anthropic Messages client abandons a Fusion synthesis stream",
		Tags:        []string{"kubernetes", "routing", "looper", "fusion", "streaming", "anthropic"},
		Fn:          testLooperFusionStreamingMessagesCancellation,
	})
}

// looperMessagesSessions are the connections a streamed Messages case needs:
// the gateway it calls, the backend that saw the synthesis, and the Router API
// that serves Replay.
type looperMessagesSessions struct {
	gateway    *fixtures.ServiceSession
	backend    *fixtures.ServiceSession
	management *fixtures.ServiceSession
}

func openLooperMessagesSessions(
	ctx context.Context,
	client *kubernetes.Clientset,
	opts pkgtestcases.TestCaseOptions,
) (*looperMessagesSessions, error) {
	gateway, err := fixtures.OpenServiceSession(ctx, client, opts)
	if err != nil {
		return nil, err
	}
	backend, err := openLooperMockerSession(ctx, client, opts)
	if err != nil {
		gateway.Close()
		return nil, err
	}
	management, err := fixtures.OpenRouterAPISession(ctx, client, opts)
	if err != nil {
		backend.Close()
		gateway.Close()
		return nil, err
	}
	return &looperMessagesSessions{gateway: gateway, backend: backend, management: management}, nil
}

func (s *looperMessagesSessions) close() {
	s.management.Close()
	s.backend.Close()
	s.gateway.Close()
}

func testLooperFusionStreamingMessages(
	ctx context.Context,
	client *kubernetes.Clientset,
	opts pkgtestcases.TestCaseOptions,
) error {
	sessions, err := openLooperMessagesSessions(ctx, client, opts)
	if err != nil {
		return err
	}
	defer sessions.close()

	details, err := sessions.checkPacedStream(ctx)
	if err != nil {
		return fmt.Errorf("paced Messages stream: %w", err)
	}
	if err = sessions.checkToolUse(ctx); err != nil {
		return fmt.Errorf("tool-use Messages stream: %w", err)
	}
	if err = sessions.checkReplayAccounting(ctx); err != nil {
		return fmt.Errorf("traced Messages stream: %w", err)
	}
	if opts.SetDetails != nil {
		opts.SetDetails(details)
	}
	return nil
}

// checkPacedStream proves the synthesis reaches the client while the judge is
// still writing it. The backend sends the first of four text chunks at once and
// waits 250ms before each of the others, so a buffered stream would deliver its
// first delta within a few milliseconds of message_stop.
func (s *looperMessagesSessions) checkPacedStream(ctx context.Context) (map[string]any, error) {
	sessionID := fmt.Sprintf("looper-messages-paced-%d", time.Now().UnixNano())
	capture, err := captureLooperMessagesStream(ctx, s.gateway, looperFusionNoneProbeKeyword+" "+looperStreamPacedMarker, nil, sessionID)
	if err != nil {
		return nil, err
	}
	if err = assertLooperSSEHeaders(capture, "looper_fusion_none_decision", looperFusionJudgeModel); err != nil {
		return nil, err
	}
	summary, err := decodeLooperMessagesSSE(capture)
	if err != nil {
		return nil, err
	}
	if summary.Text != "fusion-none-answer" || summary.TextDeltas < 4 || summary.StopReason != "end_turn" {
		return nil, fmt.Errorf("text = %q over %d delta(s) with stop_reason %q, want fusion-none-answer over >= 4 with end_turn",
			summary.Text, summary.TextDeltas, summary.StopReason)
	}
	// The client reads the synthesis call's usage; Replay holds the whole turn's.
	if summary.InputTokens != 17 || summary.OutputTokens != 5 {
		return nil, fmt.Errorf("message_delta usage = (%d, %d), want the synthesis call's (17, 5)", summary.InputTokens, summary.OutputTokens)
	}
	streamTail := capture.DoneAt.Sub(capture.FirstContentAt)
	if streamTail < 450*time.Millisecond {
		return nil, fmt.Errorf("first content_block_delta arrived only %s before message_stop (want >= 450ms); the stream looks buffered", streamTail)
	}
	dispatched, err := lookupStreamingUsageDispatch(ctx, s.backend, sessionID)
	if err != nil {
		return nil, fmt.Errorf("observe upstream synthesis dispatch: %w", err)
	}
	if dispatched["model"] != looperFusionJudgeModel || dispatched["stream"] != true {
		return nil, fmt.Errorf("upstream synthesis dispatch model=%v stream=%v, want %s and true",
			dispatched["model"], dispatched["stream"], looperFusionJudgeModel)
	}
	return map[string]any{
		"ttft_ms":        capture.FirstContentAt.Sub(capture.StartedAt).Milliseconds(),
		"stream_tail_ms": streamTail.Milliseconds(),
		"text_deltas":    summary.TextDeltas,
	}, nil
}

// checkToolUse streams a tool call the judge makes as one tool_use block. The
// Messages encoder sends a call's input once the call is complete, so this reads
// the input itself, not how many input_json_delta events carried it.
func (s *looperMessagesSessions) checkToolUse(ctx context.Context) error {
	capture, err := captureLooperMessagesStream(ctx, s.gateway,
		looperFusionNoneProbeKeyword+" __mock_tool_call__ __mock_tool_name:lookup_weather:__",
		map[string]any{"tools": []map[string]any{{
			"name":        "lookup_weather",
			"description": "Look up current weather",
			"input_schema": map[string]any{
				"type":       "object",
				"properties": map[string]any{"query": map[string]any{"type": "string"}},
			},
		}}}, "")
	if err != nil {
		return err
	}
	if err = assertLooperSSEHeaders(capture, "looper_fusion_none_decision", looperFusionJudgeModel); err != nil {
		return err
	}
	summary, err := decodeLooperMessagesSSE(capture)
	if err != nil {
		return err
	}
	if len(summary.ToolNames) != 1 || summary.ToolNames[0] != "lookup_weather" || summary.StopReason != "tool_use" {
		return fmt.Errorf("tool_use blocks = %v with stop_reason %q, want one lookup_weather with tool_use", summary.ToolNames, summary.StopReason)
	}
	var input map[string]any
	if err = json.Unmarshal([]byte(summary.ToolInput), &input); err != nil || input["query"] != "weather" {
		return fmt.Errorf("reassembled tool input = %q, want {\"query\":\"weather\"}", summary.ToolInput)
	}
	return nil
}

// checkReplayAccounting settles the panel's calls with the synthesis (11+3 for
// the panel that answered and 17+5 for the judge) and keeps the Fusion trace in
// Replay, which a Messages client never sees.
func (s *looperMessagesSessions) checkReplayAccounting(ctx context.Context) error {
	capture, err := captureLooperMessagesStream(ctx, s.gateway, looperFusionSynthesisProbeKeyword, nil, "")
	if err != nil {
		return err
	}
	if err = assertLooperSSEHeaders(capture, "looper_fusion_synthesis_trace_decision", looperFusionJudgeModel); err != nil {
		return err
	}
	if _, err = decodeLooperMessagesSSE(capture); err != nil {
		return err
	}
	if strings.Contains(string(capture.RawBody), `"fusion"`) {
		return fmt.Errorf("the public stream leaked the fusion trace extension")
	}
	replayID := capture.Headers.Get("x-vsr-replay-id")
	record, err := awaitLooperReplayRecord(ctx, s.management, replayID, 15*time.Second, "completed")
	if err != nil {
		return err
	}
	if !record.Streaming || record.OriginalModel != looperStreamPublicEntrypointModel || record.SelectionMethod != "fusion" {
		return fmt.Errorf("replay %s streaming=%v original=%q method=%q", replayID, record.Streaming, record.OriginalModel, record.SelectionMethod)
	}
	if err = assertReplayTokenTotals(record, 28, 8, 36); err != nil {
		return err
	}
	if err = validateLooperMessagesSynthesisTrace([]byte(record.ResponseBody)); err != nil {
		return fmt.Errorf("replay %s: %w (body: %s)", replayID, err, truncateString(record.ResponseBody, 500))
	}
	return nil
}

func testLooperFusionStreamingMessagesCancellation(
	ctx context.Context,
	client *kubernetes.Clientset,
	opts pkgtestcases.TestCaseOptions,
) error {
	sessions, err := openLooperMessagesSessions(ctx, client, opts)
	if err != nil {
		return err
	}
	defer sessions.close()
	return sessions.checkCancellation(ctx)
}

func (s *looperMessagesSessions) checkCancellation(ctx context.Context) error {
	sessionID := fmt.Sprintf("looper-messages-cancel-%d", time.Now().UnixNano())
	defer func() {
		releaseCtx, releaseCancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
		defer releaseCancel()
		_, _ = heldStreamState(releaseCtx, s.backend, sessionID, "/release")
	}()

	replayID, err := s.abandonHeldStream(ctx, sessionID)
	if err != nil {
		return err
	}
	if err = awaitHeldStreamCancelled(ctx, s.backend, sessionID, 15*time.Second); err != nil {
		return err
	}

	record, err := awaitLooperReplayRecord(ctx, s.management, replayID, 15*time.Second, "aborted")
	if err != nil {
		return err
	}
	// The panel's 11 prompt and 3 completion tokens, plus an estimate of the
	// synthesis text the judge had already sent.
	if record.CompletionTokens == nil || *record.CompletionTokens <= 3 {
		return fmt.Errorf("aborted replay %s completion_tokens = %v, want > 3", replayID, record.CompletionTokens)
	}
	return assertReplayTokenTotals(record, 11, *record.CompletionTokens, 11+*record.CompletionTokens)
}

// abandonHeldStream reads the first event of a synthesis the backend holds
// open, disconnects, and returns the turn's Replay id.
func (s *looperMessagesSessions) abandonHeldStream(ctx context.Context, sessionID string) (string, error) {
	streamCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	req, err := newLooperStreamRequest(streamCtx, s.gateway, looperMessagesPath,
		looperMessagesStreamBody(looperFusionNoneProbeKeyword+" __mock_held_stream__", nil),
		looperMessagesHeaders(sessionID))
	if err != nil {
		return "", err
	}
	resp, err := s.gateway.HTTPClient(90 * time.Second).Do(req)
	if err != nil {
		return "", fmt.Errorf("open held Messages synthesis stream: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK || !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") {
		return "", fmt.Errorf("held Messages stream status=%d content-type=%q", resp.StatusCode, resp.Header.Get("Content-Type"))
	}
	replayID := resp.Header.Get("x-vsr-replay-id")
	if replayID == "" {
		return "", fmt.Errorf("held Messages stream missing x-vsr-replay-id header")
	}
	line, err := readFirstEvent(bufio.NewReader(resp.Body), 15*time.Second)
	if err != nil {
		return "", fmt.Errorf("read first held Messages event: %w", err)
	}
	data := strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(line), "data:"))
	var start looperMessagesEvent
	if err = json.Unmarshal([]byte(data), &start); err != nil {
		return "", fmt.Errorf("decode first held Messages event: %w (%s)", err, data)
	}
	if start.Type != "message_start" || start.Message.Model != looperStreamPublicEntrypointModel {
		return "", fmt.Errorf("first held Messages event type=%q model=%q, want message_start and %q",
			start.Type, start.Message.Model, looperStreamPublicEntrypointModel)
	}
	state, err := heldStreamState(ctx, s.backend, sessionID, "")
	if err != nil {
		return "", fmt.Errorf("query backend held-stream state: %w", err)
	}
	if state != "holding" {
		return "", fmt.Errorf("backend held-stream state = %q, want holding", state)
	}
	return replayID, nil
}

func awaitHeldStreamCancelled(ctx context.Context, backend *fixtures.ServiceSession, sessionID string, timeout time.Duration) error {
	deadline := time.Now().Add(timeout)
	ticker := time.NewTicker(150 * time.Millisecond)
	defer ticker.Stop()
	for {
		state, err := heldStreamState(ctx, backend, sessionID, "")
		if err == nil && state == "cancelled" {
			return nil
		}
		if time.Now().After(deadline) {
			if err != nil {
				return fmt.Errorf("query backend synthesis stream state after the client disconnected: %w", err)
			}
			return fmt.Errorf("backend synthesis stream state = %q after the client disconnected, want cancelled", state)
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-ticker.C:
		}
	}
}

func looperMessagesStreamBody(prompt string, extra map[string]any) map[string]any {
	body := looperChatStreamBody(prompt, extra)
	body["max_tokens"] = 256
	return body
}

func looperMessagesHeaders(sessionID string) map[string]string {
	headers := map[string]string{"anthropic-version": "2023-06-01"}
	if sessionID != "" {
		headers[shortCircuitSessionHeader] = sessionID
	}
	return headers
}

func captureLooperMessagesStream(
	ctx context.Context,
	session *fixtures.ServiceSession,
	prompt string,
	extra map[string]any,
	sessionID string,
) (*looperSSECapture, error) {
	return captureLooperSSEStream(ctx, session, looperMessagesPath, looperMessagesStreamBody(prompt, extra), looperMessagesHeaders(sessionID))
}

type looperMessagesEvent struct {
	Type    string `json:"type"`
	Index   int    `json:"index"`
	Message struct {
		Model string `json:"model"`
	} `json:"message"`
	ContentBlock struct {
		Type string `json:"type"`
		ID   string `json:"id"`
		Name string `json:"name"`
	} `json:"content_block"`
	Delta struct {
		Type        string `json:"type"`
		Text        string `json:"text"`
		PartialJSON string `json:"partial_json"`
		StopReason  string `json:"stop_reason"`
	} `json:"delta"`
	Usage struct {
		InputTokens  int `json:"input_tokens"`
		OutputTokens int `json:"output_tokens"`
	} `json:"usage"`
}

type looperMessagesSummary struct {
	Text         string
	TextDeltas   int
	ToolNames    []string
	ToolInput    string
	StopReason   string
	InputTokens  int
	OutputTokens int
}

// decodeLooperMessagesSSE checks the public Messages stream contract: named
// events only, one message_start that names the public model, every delta inside
// its own open block, and message_stop last.
func decodeLooperMessagesSSE(capture *looperSSECapture) (looperMessagesSummary, error) {
	summary := looperMessagesSummary{}
	openBlock, last := -1, len(capture.Frames)-1
	for idx, frame := range capture.Frames {
		var event looperMessagesEvent
		if err := json.Unmarshal([]byte(frame.Data), &event); err != nil {
			return summary, fmt.Errorf("frame %d invalid JSON: %w (%s)", idx, err, truncateString(frame.Data, 300))
		}
		if event.Type == "" || event.Type != frame.Event {
			return summary, fmt.Errorf("frame %d event %q carries type %q", idx, frame.Event, event.Type)
		}
		if (event.Type == "message_start") != (idx == 0) || (event.Type == "message_stop") != (idx == last) {
			return summary, fmt.Errorf("frame %d of %d is %q; the stream must run from one message_start to one message_stop",
				idx+1, last+1, event.Type)
		}
		if err := summary.consume(event, &openBlock); err != nil {
			return summary, fmt.Errorf("frame %d: %w (%s)", idx, err, truncateString(frame.Data, 300))
		}
	}
	if summary.StopReason == "" {
		return summary, fmt.Errorf("stream carries no stop_reason")
	}
	return summary, nil
}

func (summary *looperMessagesSummary) consume(event looperMessagesEvent, openBlock *int) error {
	switch event.Type {
	case "message_start":
		if event.Message.Model != looperStreamPublicEntrypointModel {
			return fmt.Errorf("model = %q, want public model %q", event.Message.Model, looperStreamPublicEntrypointModel)
		}
	case "content_block_start":
		if *openBlock >= 0 {
			return fmt.Errorf("block %d starts before block %d stops", event.Index, *openBlock)
		}
		*openBlock = event.Index
		if event.ContentBlock.Type == "tool_use" {
			if event.ContentBlock.ID == "" {
				return fmt.Errorf("tool_use block has no id")
			}
			summary.ToolNames = append(summary.ToolNames, event.ContentBlock.Name)
		}
	case "content_block_delta":
		if event.Index != *openBlock {
			return fmt.Errorf("delta for block %d while block %d is open", event.Index, *openBlock)
		}
		switch event.Delta.Type {
		case "text_delta":
			summary.Text += event.Delta.Text
			summary.TextDeltas++
		case "input_json_delta":
			summary.ToolInput += event.Delta.PartialJSON
		}
	case "content_block_stop":
		if event.Index != *openBlock {
			return fmt.Errorf("stop for block %d while block %d is open", event.Index, *openBlock)
		}
		*openBlock = -1
	case "message_delta":
		if event.Delta.StopReason != "" {
			summary.StopReason = event.Delta.StopReason
		}
		summary.InputTokens, summary.OutputTokens = event.Usage.InputTokens, event.Usage.OutputTokens
	case "message_stop":
		if *openBlock >= 0 {
			return fmt.Errorf("message_stop while block %d is open", *openBlock)
		}
	case "ping":
	default:
		return fmt.Errorf("unexpected event %q", event.Type)
	}
	return nil
}

func validateLooperMessagesSynthesisTrace(body []byte) error {
	var message struct {
		Type    string `json:"type"`
		Model   string `json:"model"`
		Content []struct {
			Text string `json:"text"`
		} `json:"content"`
		Fusion struct {
			Responses []struct {
				Model string `json:"model"`
			} `json:"responses"`
			FailedModels []struct {
				Model string `json:"model"`
			} `json:"failed_models"`
		} `json:"fusion"`
	}
	if err := json.Unmarshal(body, &message); err != nil {
		return fmt.Errorf("decode the kept Messages synthesis: %w", err)
	}
	if message.Type != "message" || message.Model != looperStreamPublicEntrypointModel ||
		len(message.Content) != 1 || message.Content[0].Text != "fusion-none-answer" {
		return fmt.Errorf("the kept reply is not the Messages answer the client received")
	}
	if len(message.Fusion.Responses) != 1 || message.Fusion.Responses[0].Model != "fusion-panel-valid" {
		return fmt.Errorf("the kept reply lost the usable panel evidence")
	}
	if len(message.Fusion.FailedModels) != 1 || message.Fusion.FailedModels[0].Model != "fusion-panel-fail" {
		return fmt.Errorf("the kept reply lost the failed panel evidence")
	}
	return nil
}
