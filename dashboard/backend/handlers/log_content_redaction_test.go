package handlers

import (
	"encoding/json"
	"strings"
	"testing"
)

// The Logs page never shows request text, credentials or email addresses,
// in the Router's JSON lines or in text lines, and leaves everything else as
// it was, a JSON line still JSON.
func TestLogsRedactRequestTextCredentialsAndEmails(t *testing.T) {
	for _, test := range []struct {
		name, line string
		leaks      []string
		keeps      []string
		// partial marks a line that was not whole JSON before redaction.
		partial bool
	}{
		{
			name:  "a formatted message with the cache lookup's query",
			line:  `{"level":"info","ts":1780000000.5,"caller":"extproc/req_filter_cache.go:256","msg":"handleCaching: Performing cache lookup - model=model-a, query=please summarise the patient notes, threshold=0.80"}`,
			leaks: []string{"patient notes"},
			keeps: []string{`"caller":"extproc/req_filter_cache.go:256"`, "model=model-a", "query=[REDACTED]", "threshold=0.80", `"ts":1780000000.5`},
		},
		{
			name:  "an event's request-text fields, whatever their shape",
			line:  `{"level":"info","msg":"routing_decision","component":"extproc","request_id":"r-1","query":"what is the salary of a named person","messages":[{"role":"user","content":"the launch plan"}],"state":{"turn":"keep going"},"decision":"plan","selected_model":"model-b","latency_ms":12}`,
			leaks: []string{"salary", "launch plan", "keep going"},
			keeps: []string{`"decision":"plan"`, `"selected_model":"model-b"`, `"latency_ms":12`, `"messages":"[REDACTED]"`},
		},
		{
			name:  "credentials in fields and in a message",
			line:  `{"level":"warn","msg":"retrying with Authorization: Bearer abcdefghijklmnop","hf_token":"hf_abcdefghijklmnopqrst","api_key":"sk-abcdefghijklmnopqrstuv","key_prefix":"sk-ab12","model":"model-a"}`,
			leaks: []string{"abcdefghijklmnop", "hf_abcdefghijklmnopqrst", "sk-abcdefghijklmnopqrstuv", "sk-ab12"},
			keeps: []string{`"model":"model-a"`},
		},
		{
			name:  "an upstream body inside an error message",
			line:  `{"level":"error","msg":"upstream returned 400: {\"error\":{\"type\":\"invalid_request\"},\"messages\":[{\"role\":\"user\",\"content\":\"the merger terms\"}]}"}`,
			leaks: []string{"merger terms"},
			keeps: []string{"upstream returned 400", "invalid_request"},
		},
		{
			name:  "an escaped body in a text line",
			line:  `2026/12/04 01:00:00 request body: "{\"model\":\"model-a\",\"prompt\":\"tell me about the audit\"}"`,
			leaks: []string{"the audit"},
			keeps: []string{`\"model\":\"model-a\"`, "request body"},
		},
		{
			name:  "fields of a text line, and an email address",
			line:  `2026/12/04 01:00:00 Memory: retrieval failed for user=someone@example.com decision=plan query=find the signed contract error_class=*errors.errorString`,
			leaks: []string{"someone@example.com", "signed contract"},
			keeps: []string{"decision=plan", "query=[REDACTED] error_class=*errors.errorString"},
		},
		{
			name:  "a quoted query",
			line:  `cache miss query="hello, it is me" threshold=0.8`,
			leaks: []string{"hello", "it is me"},
			keeps: []string{"query=[REDACTED] threshold=0.8"},
		},
		{
			name:  "a body with whitespace before its colons",
			line:  `upstream returned: {"query" : "SYNTHETIC_PRIVATE_TEXT", "status" : 400}`,
			leaks: []string{"SYNTHETIC_PRIVATE_TEXT"},
			keeps: []string{"upstream returned", `"status":400`},
		},
		{
			name:  "the same body inside a JSON line's message",
			line:  `{"level":"error","msg":"upstream returned: {\"query\" : \"SYNTHETIC_PRIVATE_TEXT\"}"}`,
			leaks: []string{"SYNTHETIC_PRIVATE_TEXT"},
			keeps: []string{"upstream returned"},
		},
		{
			name:    "a body cut short",
			line:    `upstream returned 400: {"model":"model-a","query":"SYNTHETIC_PRIVATE_TEXT`,
			leaks:   []string{"SYNTHETIC_PRIVATE_TEXT"},
			keeps:   []string{"upstream returned 400", `"model":"model-a"`, `"query":"[REDACTED]"`},
			partial: true,
		},
		{
			name:    "a body that does not decode",
			line:    `upstream returned 400: {"model":"model-a" "prompt":"SYNTHETIC_PRIVATE_TEXT"}`,
			leaks:   []string{"SYNTHETIC_PRIVATE_TEXT"},
			keeps:   []string{"upstream returned 400"},
			partial: true,
		},
		{
			name:    "a JSON record cut short by the reader's limit",
			line:    `{"level":"info","msg":"routing","decision":"plan","query":"SYNTHETIC_PRIVATE_TEXT` + runtimeLogTruncatedMarker,
			leaks:   []string{"SYNTHETIC_PRIVATE_TEXT"},
			keeps:   []string{`"decision":"plan"`},
			partial: true,
		},
		{
			name:  "an escaped body whose sensitive value is an object",
			line:  `request body: "{\"model\":\"model-a\",\"state\":{\"turn\":\"SYNTHETIC_PRIVATE_TEXT\"}}"`,
			leaks: []string{"SYNTHETIC_PRIVATE_TEXT"},
			keeps: []string{"request body", `\"model\":\"model-a\"`},
		},
		{
			name:  "an escaped body whose sensitive value is an array",
			line:  `request body: "{\"messages\":[\"SYNTHETIC_PRIVATE_TEXT\"],\"stream\":true}"`,
			leaks: []string{"SYNTHETIC_PRIVATE_TEXT"},
			keeps: []string{`\"stream\":true`},
		},
		{
			name:  "an escaped body with escaped quotes in its value",
			line:  `request body: "{\"prompt\":\"say \\\"SYNTHETIC_PRIVATE_TEXT\\\" twice\"}"`,
			leaks: []string{"SYNTHETIC_PRIVATE_TEXT", "twice"},
			keeps: []string{"request body"},
		},
		{
			name:    "an escaped body cut short",
			line:    `request body: "{\"model\":\"model-a\",\"query\":\"SYNTHETIC_PRIVATE_TEXT`,
			leaks:   []string{"SYNTHETIC_PRIVATE_TEXT"},
			keeps:   []string{"request body", `\"model\":\"model-a\"`},
			partial: true,
		},
		{
			name:  "an email address in a JSON value",
			line:  `{"level":"info","msg":"session started","user_id":"person@example.org","session_id":"s-9"}`,
			leaks: []string{"person@example.org"},
			keeps: []string{`"session_id":"s-9"`},
		},
	} {
		got := redactRuntimeLogLines([]string{test.line})
		if len(got) != 1 {
			t.Fatalf("%s: %d lines", test.name, len(got))
		}
		for _, leak := range test.leaks {
			if strings.Contains(got[0], leak) {
				t.Errorf("%s: %q survived in %s", test.name, leak, got[0])
			}
		}
		for _, kept := range test.keeps {
			if !strings.Contains(got[0], kept) {
				t.Errorf("%s: %q lost in %s", test.name, kept, got[0])
			}
		}
		if strings.HasPrefix(test.line, "{") && !test.partial && !json.Valid([]byte(got[0])) {
			t.Errorf("%s: the redacted line is no longer JSON: %s", test.name, got[0])
		}
	}
}

func TestLogsLeaveLinesWithoutSensitiveContentAsTheyWere(t *testing.T) {
	for _, line := range []string{
		`{"level":"info","ts":1780000000,"caller":"cmd/main.go:42","msg":"Starting router","port":15051,"enabled":true,"models":["model-a","model-b"],"usage":null}`,
		`2026/12/04 01:00:00 Warning: Grafana URL not configured`,
		`{not json at all`,
	} {
		if got := redactRuntimeLogLines([]string{line}); len(got) != 1 || got[0] != line {
			t.Errorf("changed %q to %q", line, got)
		}
	}
}
