//go:build !windows

package main

import (
	"encoding/json"
	"net/http"
	"reflect"
	"strings"
	"testing"
)

// A stored Response must return the same public members on retrieval as the
// creation response: the response-object defaults for omitted settings and the
// values echoed at creation for explicit settings, including false and zero.
//
// Regression test for issue #8777.
func TestStoredResponseRetainsPublicFields(t *testing.T) {
	backend := namedBackend("responses")
	t.Cleanup(backend.Close)
	base, _, _ := startDrainTestGateway(t, backend.URL,
		"global:\n  services:\n    response_api:\n      enabled: true\n      store_backend: memory\n")

	matchesJSON := func(got json.RawMessage, want string) bool {
		var actual, expected any
		return json.Unmarshal(got, &actual) == nil &&
			json.Unmarshal([]byte(want), &expected) == nil &&
			reflect.DeepEqual(actual, expected)
	}

	const tool = `[{"type":"function","name":"lookup","parameters":{"type":"object"}}]`
	const rich = `{
		"model":"m","input":"hello","parallel_tool_calls":false,
		"tools":` + tool + `,"tool_choice":"required","max_output_tokens":50,
		"temperature":0,"top_p":0.9,"text":{"format":{"type":"text"}},
		"reasoning":{"effort":"low"},"user":"review-user","prompt_cache_key":"review-cache"
	}`
	for _, tc := range []struct {
		name, body string
		want       map[string]string
	}{
		{"defaults", `{"model":"m","input":"hello"}`, nil},
		{"explicit settings", rich, map[string]string{
			"parallel_tool_calls": "false", "tools": tool, "tool_choice": `"required"`,
			"max_output_tokens": "50", "temperature": "0", "top_p": "0.9",
			"text": `{"format":{"type":"text"}}`, "reasoning": `{"effort":"low"}`,
			"user": `"review-user"`, "prompt_cache_key": `"review-cache"`,
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req, err := http.NewRequestWithContext(t.Context(), http.MethodPost,
				base+"/v1/responses", strings.NewReader(tc.body))
			if err != nil {
				t.Fatal(err)
			}
			req.Header.Set("Content-Type", "application/json")
			res, err := http.DefaultClient.Do(req)
			if err != nil {
				t.Fatal(err)
			}
			defer res.Body.Close()
			if res.StatusCode != http.StatusOK {
				t.Fatalf("create returned HTTP %d", res.StatusCode)
			}
			var live map[string]json.RawMessage
			if err := json.NewDecoder(res.Body).Decode(&live); err != nil {
				t.Fatal(err)
			}
			var id string
			if err := json.Unmarshal(live["id"], &id); err != nil || id == "" {
				t.Fatalf("invalid response id %s", live["id"])
			}
			var stored map[string]json.RawMessage
			if status := getJSON(t, base+"/v1/responses/"+id, &stored); status != http.StatusOK {
				t.Fatalf("retrieve returned HTTP %d", status)
			}
			t.Logf("POST has %d keys, GET has %d", len(live), len(stored))
			checks := map[string]string{
				"tools": "[]", "tool_choice": `"auto"`, "parallel_tool_calls": "true",
				"instructions": "null", "metadata": "{}", "temperature": "null", "top_p": "null",
				"error": "null", "incomplete_details": "null",
			}
			for key, want := range tc.want {
				checks[key] = want
			}
			for key, want := range checks {
				if got := live[key]; !matchesJSON(got, want) {
					t.Errorf("POST %s = %q, want %s", key, string(got), want)
				}
				if got, present := stored[key]; !present || !matchesJSON(got, want) {
					t.Errorf("GET %s present=%t value=%q, want %s", key, present, string(got), want)
				}
			}
		})
	}
}
