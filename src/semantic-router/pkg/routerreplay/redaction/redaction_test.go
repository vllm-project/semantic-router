package redaction

import (
	"bytes"
	"encoding/json"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

func TestRedactResponseBodyRemovesTrajectoryContentAndArguments(t *testing.T) {
	body := []byte(`{
		"object":"router_replay.trajectory",
		"messages":[
			{"role":"user","content":"private prompt"},
			{"role":"assistant","tool_calls":[{"id":"call-1","type":"function","function":{"name":"lookup","arguments":"{\"secret\":true}"}}]},
			{"role":"tool","content":"private result","tool_call_id":"call-1"},
			{"role":"assistant","content":"private answer"}
		]
	}`)

	redacted, changed, err := RedactResponseBody(body)
	if err != nil {
		t.Fatalf("RedactResponseBody() error = %v", err)
	}
	if !changed {
		t.Fatal("RedactResponseBody() changed = false, want true")
	}

	var payload map[string]any
	if err := json.Unmarshal(redacted, &payload); err != nil {
		t.Fatalf("decode redacted trajectory: %v", err)
	}
	messages, ok := payload["messages"].([]any)
	if !ok || len(messages) != 4 {
		t.Fatalf("messages = %#v, want four entries", payload["messages"])
	}
	for index, rawMessage := range messages {
		message := rawMessage.(map[string]any)
		if content, ok := message["content"]; ok && content != "" {
			t.Fatalf("message %d content = %#v, want empty", index, content)
		}
	}
	toolCall := messages[1].(map[string]any)["tool_calls"].([]any)[0].(map[string]any)
	function := toolCall["function"].(map[string]any)
	if function["arguments"] != "" {
		t.Fatalf("tool arguments = %#v, want empty", function["arguments"])
	}
	if messages[2].(map[string]any)["status"] != RedactedToolResultStatusSucceeded {
		t.Fatalf("tool result status = %#v, want %q", messages[2].(map[string]any)["status"], RedactedToolResultStatusSucceeded)
	}
}

func TestRedactResponseBodyRemovesRecordFreeTextAndPrivacySurfaces(t *testing.T) {
	const private = "private-canary"
	body := []byte(`{
		"id":"replay-1",
		"decision":"safe-decision",
		"request_body":"private-canary",
		"response_body":"private-canary",
		"prompt":"private-canary",
		"prompt_original_sha256":"private-canary",
		"tool_definitions":"private-canary",
		"pii_entities":["private-canary"],
		"hallucination_spans":["private-canary"],
		"hallucination_span_details":[{"text":"private-canary","explanation":"private-canary","severity":2}],
		"outcomes":[{"source":"user","target":"model","target_ref":"private-canary","verdict":"failed","reason":"private-canary","metadata":{"note":"private-canary"},"idempotency_key":"private-canary"}],
		"session_policy":{"user_id":"private-canary"},
		"route_diagnostics":{"selected_model":"model-a","selection_reasoning":"private-canary","annotations":{"note":"private-canary"},"signal_errors":{"signal":"private-canary"},"signal_deployments":{"systemone:needs_tools":"private-canary"}},
		"learning":{"adaptation":{"method":"routing_sampling","reason":"private-canary"}}
	}`)

	redacted := mustRedactChanged(t, body)
	if bytes.Contains(redacted, []byte(private)) {
		t.Fatalf("redacted record still contains private canary: %s", redacted)
	}

	record := decodeRedactedRecord(t, redacted)
	assertRedactedRecordStructure(t, record)
	assertRedactedHallucinationDetail(t, record)
	assertRedactedOutcome(t, record)
}

func TestRedactResponseBodyRemovesPreparedDispatchReceipt(t *testing.T) {
	body, err := json.Marshal(store.Record{
		ID: "prepared-dispatch",
		RouteDiagnostics: &store.RouteDiagnostics{
			SelectedModel: "model-a",
			PreparedDispatch: &store.PreparedDispatchReceipt{
				Version:    1,
				WireFormat: "openai.chat.v1",
				SHA256:     "private-payload-fingerprint",
				ByteLength: 137,
			},
		},
	})
	if err != nil {
		t.Fatalf("marshal prepared dispatch Replay record: %v", err)
	}

	redacted := mustRedactChanged(t, body)
	if bytes.Contains(redacted, []byte("private-payload-fingerprint")) {
		t.Fatalf("redacted record retained prepared dispatch fingerprint: %s", redacted)
	}
	record := decodeRedactedRecord(t, redacted)
	diagnostics := record["route_diagnostics"].(map[string]any)
	if diagnostics["selected_model"] != "model-a" {
		t.Fatalf("selected model changed during redaction: %#v", diagnostics)
	}
	if _, exists := diagnostics["prepared_dispatch"]; exists {
		t.Fatalf("prepared dispatch receipt was not removed: %#v", diagnostics["prepared_dispatch"])
	}
}

func mustRedactChanged(t *testing.T, body []byte) []byte {
	t.Helper()
	redacted, changed, err := RedactResponseBody(body)
	if err != nil {
		t.Fatalf("RedactResponseBody() error = %v", err)
	}
	if !changed {
		t.Fatal("RedactResponseBody() changed = false, want true")
	}
	return redacted
}

func decodeRedactedRecord(t *testing.T, body []byte) map[string]any {
	t.Helper()
	var record map[string]any
	if err := json.Unmarshal(body, &record); err != nil {
		t.Fatalf("decode redacted record: %v", err)
	}
	return record
}

func assertRedactedRecordStructure(t *testing.T, record map[string]any) {
	t.Helper()
	if record["decision"] != "safe-decision" {
		t.Fatalf("structural decision changed: %#v", record["decision"])
	}
	if len(record["pii_entities"].([]any)) != 0 || len(record["hallucination_spans"].([]any)) != 0 {
		t.Fatalf("privacy arrays not cleared: pii=%#v hallucination=%#v", record["pii_entities"], record["hallucination_spans"])
	}
}

func assertRedactedHallucinationDetail(t *testing.T, record map[string]any) {
	t.Helper()
	detail := record["hallucination_span_details"].([]any)[0].(map[string]any)
	if detail["text"] != "" || detail["explanation"] != "" || detail["severity"] != float64(2) {
		t.Fatalf("hallucination detail redaction lost structure: %#v", detail)
	}
}

func assertRedactedOutcome(t *testing.T, record map[string]any) {
	t.Helper()
	outcome := record["outcomes"].([]any)[0].(map[string]any)
	if outcome["target_ref"] != "" || outcome["reason"] != "" || outcome["idempotency_key"] != "" ||
		len(outcome["metadata"].(map[string]any)) != 0 {
		t.Fatalf("outcome content not cleared: %#v", outcome)
	}
	if outcome["source"] != "user" || outcome["target"] != "model" || outcome["verdict"] != "failed" {
		t.Fatalf("outcome structure changed: %#v", outcome)
	}
}

func TestRedactResponseBodyRetainsFusionQuorumDiagnostics(t *testing.T) {
	const private = "private-fusion-selection-reason"
	body, err := json.Marshal(store.Record{
		ID: "fusion-quorum",
		RouteDiagnostics: &store.RouteDiagnostics{
			SelectionMethod:    "fusion",
			SelectionReasoning: private,
			FusionQuorum: &store.FusionQuorumDiagnostics{
				RequiredCount: 2,
				UsableCount:   1,
				Attempts: []store.FusionPanelAttemptDiagnostics{
					{Model: "panel-a", State: "usable", PromptTokens: 10, CompletionTokens: 2, TotalTokens: 12},
					{Model: "panel-b", State: "unusable", PromptTokens: 20, CompletionTokens: 3, TotalTokens: 23},
				},
			},
		},
	})
	if err != nil {
		t.Fatalf("marshal Fusion Replay record: %v", err)
	}

	redacted := mustRedactChanged(t, body)
	if bytes.Contains(redacted, []byte(private)) {
		t.Fatalf("redacted Fusion record retained free text: %s", redacted)
	}
	record := decodeRedactedRecord(t, redacted)
	routeDiagnostics := record["route_diagnostics"].(map[string]any)
	if routeDiagnostics["selection_reasoning"] != "" {
		t.Fatalf("selection reasoning was not cleared: %#v", routeDiagnostics["selection_reasoning"])
	}
	quorum := routeDiagnostics["fusion_quorum"].(map[string]any)
	if quorum["required_count"] != float64(2) || quorum["usable_count"] != float64(1) {
		t.Fatalf("Fusion quorum counts changed during redaction: %#v", quorum)
	}
	attempts := quorum["attempts"].([]any)
	second := attempts[1].(map[string]any)
	if second["model"] != "panel-b" || second["state"] != "unusable" ||
		second["prompt_tokens"] != float64(20) || second["completion_tokens"] != float64(3) || second["total_tokens"] != float64(23) {
		t.Fatalf("Fusion attempt diagnostics changed during redaction: %#v", second)
	}
}

func TestRedactResponseBodyRemovesCapturedToolResults(t *testing.T) {
	const private = "private-tool-result"
	body := []byte(`{"object":"list","data":[{
		"id":"replay-tool-result",
		"request_body":"{\"messages\":[{\"role\":\"tool\",\"content\":\"private-tool-result\"}]}",
		"tool_trace":{"steps":[{"type":"client_tool_result","tool_call_id":"call-1","status":"failed","output":"private-tool-result","truncated":true}]}
	}]}`)

	redacted := mustRedactChanged(t, body)
	if bytes.Contains(redacted, []byte(private)) {
		t.Fatalf("redacted list still contains the captured tool result: %s", redacted)
	}
	var payload struct {
		Data []store.Record `json:"data"`
	}
	if err := json.Unmarshal(redacted, &payload); err != nil {
		t.Fatalf("decode redacted list: %v", err)
	}
	step := payload.Data[0].ToolTrace.Steps[0]
	if !step.ContentRedacted || step.Status != RedactedToolResultStatusFailed || step.Output != "" {
		t.Fatalf("captured tool result step = %+v, want redacted with its status", step)
	}
}

func TestRedactResponseBodyRemovesTrajectoryRouteReasonsAndAgent(t *testing.T) {
	body := []byte(`{"object":"router_replay.trajectory","messages":[],"routes":[{"record_id":"replay-1","selected_model":"model-a","selection_reasoning":"private-canary","session_reason":"private-canary","agent":"private-canary"}]}`)

	redacted, changed, err := RedactResponseBody(body)
	if err != nil || !changed {
		t.Fatalf("RedactResponseBody() changed = %v, err = %v", changed, err)
	}
	if bytes.Contains(redacted, []byte("private-canary")) || !bytes.Contains(redacted, []byte(`"selected_model":"model-a"`)) {
		t.Fatalf("trajectory route kept private fields or lost routing metadata: %s", redacted)
	}
}

// A viewer without replay detail access sees a review's status, verdict and
// tool, in a single record and in a list, but none of its free text.
func TestRedactResponseBodyKeepsReviewVerdictAndClearsItsText(t *testing.T) {
	const private = "private-canary"
	review := store.Review{
		SchemaVersion: 1, IdentificationSource: "entrypoint", Status: "completed", ReviewedSessionID: "session-1",
		Assessment: &store.ReviewAssessment{Outcome: "deny", RiskLevel: "high", UserAuthorization: "low", Rationale: private},
		Action:     &store.ReviewAction{Tool: "exec_command", Summary: private, Cwd: private, Arguments: private},
	}
	record, err := json.Marshal(store.Record{ID: "replay-1", RequestKind: store.RequestKindCodexApprovalReview, Review: &review})
	if err != nil {
		t.Fatal(err)
	}
	for _, body := range [][]byte{record, append(append([]byte(`{"object":"router_replay.list","data":[`), record...), "]}"...)} {
		redacted, changed, err := RedactResponseBody(body)
		if err != nil || !changed || bytes.Contains(redacted, []byte(private)) {
			t.Fatalf("redacted = %s changed=%v err=%v", redacted, changed, err)
		}
		for _, kept := range []string{`"outcome":"deny"`, `"risk_level":"high"`, `"tool":"exec_command"`, `"status":"completed"`, `"reviewed_session_id":"session-1"`, `"content_redacted":true`} {
			if !bytes.Contains(redacted, []byte(kept)) {
				t.Fatalf("redaction dropped %s: %s", kept, redacted)
			}
		}
	}
}

// A viewer without replay detail access sees a run's tool calls by name and
// result, and its subagents' places, but not what a tool or subagent was asked.
func TestRedactResponseBodyKeepsRunToolNamesAndClearsArguments(t *testing.T) {
	body := []byte(`{"object":"router_replay.run",
		"run":{"agents":[{"label":"subagent 1","task":"Explore · private-canary","returned_to_record_id":"rec-3","return_status":"succeeded"}]},
		"calls":[{"record_id":"rec-1","tool_calls":[{"name":"Bash","id":"call-1","summary":"private-canary","arguments":"{\"command\":\"private-canary\"}","status":"failed"}]}]}`)

	redacted, changed, err := RedactResponseBody(body)
	if err != nil || !changed {
		t.Fatalf("RedactResponseBody() changed = %v, err = %v", changed, err)
	}
	if bytes.Contains(redacted, []byte("private-canary")) {
		t.Fatalf("run kept tool or task text: %s", redacted)
	}
	for _, kept := range []string{`"name":"Bash"`, `"status":"failed"`, `"returned_to_record_id":"rec-3"`, `"return_status":"succeeded"`} {
		if !bytes.Contains(redacted, []byte(kept)) {
			t.Fatalf("run lost %s: %s", kept, redacted)
		}
	}
}
