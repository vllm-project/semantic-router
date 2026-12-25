package protocolcodec

import (
	"encoding/json"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
)

func storedResponseObject(t *testing.T, stored *responseapi.StoredResponse) map[string]json.RawMessage {
	t.Helper()
	body, err := EncodeStoredResponse(stored)
	if err != nil {
		t.Fatal(err)
	}
	var object map[string]json.RawMessage
	if err := json.Unmarshal(body, &object); err != nil {
		t.Fatalf("stored response is not a JSON object: %v (%s)", err, body)
	}
	return object
}

// A stored response retrieved without an echo must return the same
// response-object defaults as the creation object.
func TestStoredResponseDefaultsMatchTheCreationObject(t *testing.T) {
	object := storedResponseObject(t, &responseapi.StoredResponse{
		ID: "resp_stored", Object: "response", CreatedAt: 1, Model: "m", Status: "completed",
	})
	assertResponsesMembers(t, "stored", object, responsesEchoDefaults)
	for _, key := range []string{"error", "incomplete_details", "instructions", "temperature", "top_p"} {
		if got, present := object[key]; !present || string(got) != "null" {
			t.Fatalf("%s present=%t value=%s, want null", key, present, got)
		}
	}
	if got := string(object["output"]); got != "[]" {
		t.Fatalf("output = %s, want []", got)
	}
	for _, absent := range []string{"max_output_tokens", "text", "reasoning", "truncation", "user", "prompt_cache_key"} {
		if value, present := object[absent]; present {
			t.Fatalf("%s = %s, want it absent", absent, value)
		}
	}
}

// Explicit settings echoed at creation must survive retrieval, including the
// false and zero values that an omitempty-only encoder would drop.
func TestStoredResponseRepeatsExplicitSettings(t *testing.T) {
	const rich = `{"model":"m","input":"hello","parallel_tool_calls":false,
		"tools":[{"type":"function","name":"lookup","parameters":{"type":"object"}}],
		"tool_choice":"required","max_output_tokens":50,"temperature":0,"top_p":0.9,
		"text":{"format":{"type":"text"}},"reasoning":{"effort":"low"},
		"user":"review-user","prompt_cache_key":"review-cache"}`
	render := responsesEchoRender(t, rich)
	object := storedResponseObject(t, &responseapi.StoredResponse{
		ID: "resp_stored", Object: "response", CreatedAt: 1, Model: "m", Status: "completed",
		RequestEcho: render.RequestEcho,
	})
	assertResponsesMembers(t, "stored", object, map[string]string{
		"parallel_tool_calls": "false",
		"tools":               `[{"type":"function","name":"lookup","parameters":{"type":"object"}}]`,
		"tool_choice":         `"required"`,
		"max_output_tokens":   "50",
		"temperature":         "0",
		"top_p":               "0.9",
		"text":                `{"format":{"type":"text"}}`,
		"reasoning":           `{"effort":"low"}`,
		"user":                `"review-user"`,
		"prompt_cache_key":    `"review-cache"`,
	})
}

// Records written before the echo was retained carry no echo. Retrieval must
// still return the defaults, and recover the instructions and metadata the
// previous retrieval path returned from the stored fields themselves.
func TestStoredResponseWithoutEchoKeepsLegacyFields(t *testing.T) {
	object := storedResponseObject(t, &responseapi.StoredResponse{
		ID: "resp_legacy", Model: "m", Status: "completed",
		Instructions: "be brief", Metadata: map[string]string{"session": "s-1"},
	})
	assertResponsesMembers(t, "stored", object, map[string]string{
		"instructions": `"be brief"`, "metadata": `{"session":"s-1"}`,
		"tools": "[]", "tool_choice": `"auto"`, "parallel_tool_calls": "true",
		"temperature": "null", "top_p": "null",
	})
}

// Retrieval must preserve the stored output, usage, and terminal details in
// the same wire shape the creation object used.
func TestStoredResponsePreservesOutputUsageAndTerminalDetails(t *testing.T) {
	object := storedResponseObject(t, &responseapi.StoredResponse{
		ID: "resp_stored", Object: "response", CreatedAt: 1, Model: "m", Status: "incomplete",
		Output: []responseapi.OutputItem{{
			Type: "message", ID: "msg_1", Role: "assistant", Status: "completed",
			Content: []responseapi.ContentPart{{Type: "output_text", Text: "answer"}},
		}},
		OutputText:        "answer",
		IncompleteDetails: &responseapi.IncompleteDetails{Reason: "max_output_tokens"},
		Usage: &responseapi.Usage{
			InputTokens: 2, OutputTokens: 3, TotalTokens: 5,
			InputTokensDetails:  &responseapi.InputTokensDetails{CachedTokens: 1},
			OutputTokensDetails: &responseapi.OutputTokensDetails{},
		},
	})
	assertResponsesMembers(t, "stored", object, map[string]string{
		"id":                 `"resp_stored"`,
		"object":             `"response"`,
		"created_at":         "1",
		"model":              `"m"`,
		"status":             `"incomplete"`,
		"output_text":        `"answer"`,
		"incomplete_details": `{"reason":"max_output_tokens"}`,
	})
	var output []map[string]json.RawMessage
	if err := json.Unmarshal(object["output"], &output); err != nil || len(output) != 1 {
		t.Fatalf("output = %s (%v)", object["output"], err)
	}
	var usage map[string]json.RawMessage
	if err := json.Unmarshal(object["usage"], &usage); err != nil {
		t.Fatalf("usage = %s (%v)", object["usage"], err)
	}
	if string(usage["total_tokens"]) != "5" {
		t.Fatalf("usage = %s", object["usage"])
	}
}
