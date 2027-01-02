package testcases

import "testing"

func TestOpenRouterClaudeStreamRequiresCleanStop(t *testing.T) {
	answer := `data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}` + "\n\n" +
		`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"answer"}}` + "\n\n" +
		`data: {"type":"content_block_stop","index":0}` + "\n\n"
	stop := "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
	failure := "data: {\"type\":\"error\"}\n\n"
	for name, tail := range map[string]string{
		"truncated":         "",
		"error before stop": failure + stop,
		"error after stop":  stop + failure,
		"SSE error":         "event: error\ndata: {}\n\n" + stop,
	} {
		t.Run(name, func(t *testing.T) {
			if _, err := openRouterClaudeBlocks([]byte(answer+tail), true); err == nil {
				t.Fatal("accepted an incomplete or failed Messages stream")
			}
		})
	}
	blocks, err := openRouterClaudeBlocks([]byte(answer+stop), true)
	if err != nil || len(blocks) != 1 || blocks[0]["text"] != "answer" {
		t.Fatalf("clean stream returned %v, %v", blocks, err)
	}
}
