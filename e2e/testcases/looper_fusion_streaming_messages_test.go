package testcases

import (
	"encoding/json"
	"testing"
)

func looperMessagesFrames(t *testing.T, events ...string) *looperSSECapture {
	t.Helper()
	capture := &looperSSECapture{}
	for _, data := range events {
		var event struct {
			Type string `json:"type"`
		}
		if err := json.Unmarshal([]byte(data), &event); err != nil {
			t.Fatalf("fixture %s: %v", data, err)
		}
		capture.Frames = append(capture.Frames, looperSSEFrame{Event: event.Type, Data: data})
	}
	return capture
}

func TestDecodeLooperMessagesSSE(t *testing.T) {
	const (
		start      = `{"type":"message_start","message":{"model":"vllm-sr/auto"}}`
		textStart  = `{"type":"content_block_start","index":0,"content_block":{"type":"text"}}`
		textDelta  = `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}`
		toolStart  = `{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"lookup_weather"}}`
		inputDelta = `{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{}"}}`
		final      = `{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"input_tokens":17,"output_tokens":5}}`
		stop       = `{"type":"message_stop"}`
		blockStop  = `{"type":"content_block_stop","index":0}`
		toolStop   = `{"type":"content_block_stop","index":1}`
	)
	summary, err := decodeLooperMessagesSSE(looperMessagesFrames(t,
		start, textStart, textDelta, textDelta, blockStop, toolStart, inputDelta, toolStop, final, stop))
	if err != nil {
		t.Fatalf("valid stream rejected: %v", err)
	}
	if summary.Text != "hihi" || summary.TextDeltas != 2 || summary.ToolInput != "{}" ||
		len(summary.ToolNames) != 1 || summary.StopReason != "tool_use" || summary.InputTokens != 17 || summary.OutputTokens != 5 {
		t.Fatalf("summary = %+v", summary)
	}

	for name, events := range map[string][]string{
		"provider model": {`{"type":"message_start","message":{"model":"fusion-judge"}}`, textStart, textDelta, blockStop, final, stop},
		"no model":       {`{"type":"message_start","message":{}}`, textStart, textDelta, blockStop, final, stop},
		"second start":   {start, start, textStart, textDelta, blockStop, final, stop},
		"delta outside":  {start, textDelta, final, stop},
		"open block":     {start, textStart, textDelta, final, stop},
		"error event":    {start, textStart, textDelta, blockStop, `{"type":"error"}`, stop},
		"no stop reason": {start, textStart, textDelta, blockStop, stop},
		"cut":            {start, textStart, textDelta, blockStop, final},
		"after stop":     {start, textStart, textDelta, blockStop, final, stop, stop},
	} {
		t.Run(name, func(t *testing.T) {
			if _, err := decodeLooperMessagesSSE(looperMessagesFrames(t, events...)); err == nil {
				t.Fatal("broken stream accepted")
			}
		})
	}

	leaked := looperMessagesFrames(t, start, textStart, textDelta, blockStop, final, stop)
	leaked.Frames[2] = looperSSEFrame{Data: `{"object":"chat.completion.chunk"}`}
	if _, err := decodeLooperMessagesSSE(leaked); err == nil {
		t.Fatal("a leaked Chat chunk was accepted")
	}
}

func TestValidateLooperMessagesSynthesisTrace(t *testing.T) {
	for _, tc := range []struct {
		name string
		body string
		ok   bool
	}{
		{name: "kept", ok: true, body: `{"type":"message","model":"vllm-sr/auto","content":[{"type":"text","text":"fusion-none-answer"}],"fusion":{"responses":[{"model":"fusion-panel-valid"}],"failed_models":[{"model":"fusion-panel-fail"}]}}`},
		{name: "no trace", body: `{"type":"message","model":"vllm-sr/auto","content":[{"type":"text","text":"fusion-none-answer"}]}`},
		{name: "no failed panel", body: `{"type":"message","model":"vllm-sr/auto","content":[{"type":"text","text":"fusion-none-answer"}],"fusion":{"responses":[{"model":"fusion-panel-valid"}]}}`},
		{name: "judge model", body: `{"type":"message","model":"fusion-judge","content":[{"type":"text","text":"fusion-none-answer"}],"fusion":{"responses":[{"model":"fusion-panel-valid"}],"failed_models":[{"model":"fusion-panel-fail"}]}}`},
		{name: "Chat body", body: `{"object":"chat.completion","model":"vllm-sr/auto","fusion":{"responses":[{"model":"fusion-panel-valid"}],"failed_models":[{"model":"fusion-panel-fail"}]}}`},
		{name: "not JSON", body: `event: message_start`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if err := validateLooperMessagesSynthesisTrace([]byte(tc.body)); (err == nil) != tc.ok {
				t.Fatalf("error = %v, want accepted %v", err, tc.ok)
			}
		})
	}
}
