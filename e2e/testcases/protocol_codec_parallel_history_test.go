package testcases

import "testing"

func TestParallelHistoryProviderAssertion(t *testing.T) {
	const callA = `{"id":"call_a","type":"function","function":{"name":"lookup","arguments":"{\"query\":\"Paris\"}"}}`
	const callB = `{"id":"call_b","type":"function","function":{"name":"lookup","arguments":"{\"query\":\"London\"}"}}`
	const prefix = `{"body":{"messages":[{"role":"user","content":"Summarize"},`
	const results = `,{"role":"tool","tool_call_id":"call_a","content":"sunny"},{"role":"tool","tool_call_id":"call_b","content":"rainy"}]}}`
	grouped := prefix + `{"role":"assistant","tool_calls":[` + callA + `,` + callB + `]}` + results
	if err := assertParallelHistoryProviderRequest([]byte(grouped)); err != nil {
		t.Fatal(err)
	}
	split := prefix + `{"role":"assistant","tool_calls":[` + callA + `]},{"role":"assistant","tool_calls":[` + callB + `]}` + results
	if err := assertParallelHistoryProviderRequest([]byte(split)); err == nil {
		t.Fatal("accepted the original split-assistant regression")
	}
}

func TestStepHistoryMessagesProviderAssertion(t *testing.T) {
	const prefix = `{"body":{"messages":[{"role":"user","content":[{"type":"text","text":"Find the lost commit"}]},{"role":"assistant","content":[`
	const thinking = `{"type":"thinking","thinking":"Check the reflog first"},`
	const step = `{"type":"text","text":"Let me read the reflog."},{"type":"tool_use","id":"call_a","name":"lookup","input":{"query":"reflog"}}]},`
	const result = `{"role":"user","content":[{"type":"tool_result","tool_use_id":"call_a","content":[{"type":"text","text":"c499730 HEAD@{1}"}]}]}]}}`
	if err := assertStepHistoryProviderRequest([]byte(prefix+step+result), "anthropic.messages.v1"); err != nil {
		t.Fatal(err)
	}
	if err := assertStepHistoryProviderRequest([]byte(prefix+thinking+step+result), "anthropic.messages.v1"); err == nil {
		t.Fatal("accepted unsigned reasoning sent back to a Messages backend")
	}
}
