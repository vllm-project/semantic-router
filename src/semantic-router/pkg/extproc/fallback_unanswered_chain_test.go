package extproc

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
)

// failAllTurn is a Messages request withDebugHeaders' allfail decision serves:
// fail-model over Chat Completions, then fail-msg over Messages, both
// answering 503.
const failAllTurn = `{"model":"vllm-sr/auto","max_tokens":50,"messages":[{"role":"user","content":"ALLFAIL question"}]}`

// chainRecord is the fallback execution record a request's Replay record
// keeps.
func chainRecord(t *testing.T, call servedCall) fallback.ExecutionRecord {
	t.Helper()
	outcomes := fallbackOutcomes(call.record)
	require.NotEmpty(t, outcomes, "the record keeps no fallback outcome")
	var execution fallback.ExecutionRecord
	require.NoError(t, json.Unmarshal([]byte(outcomes[len(outcomes)-1].Metadata["execution_record"]), &execution))
	return execution
}

// A chain that ends with no candidate answering names in x-vsr-warnings every
// model that failed and every candidate it passed over, so its error does not
// read as a request that never failed over. One session failing on every
// candidate backs off only that session: the next turn of that session shows
// the failover as skipped, while another session's turn still calls it.
func TestAnUnansweredFallbackChainNamesItsFailuresAndSkips(t *testing.T) {
	h := newServedModelHarness(t, withDebugHeaders)
	for range 3 {
		call := h.send(t, "/v1/messages", failAllTurn, claudeCodeHeaders("session-a", "main")...)
		require.Equal(t, []string{"fail-model", "fail-model"}, call.called, "both candidates are called")
		require.GreaterOrEqual(t, call.status, 500, "%s", call.body)
		warnings := call.header.Get("x-vsr-warnings")
		require.Contains(t, warnings, `fallback;model="fail-model";status=503`)
		require.Contains(t, warnings, `fallback;model="fail-msg";status=503`)
		require.NotContains(t, warnings, "skipped")
	}

	backedOff := h.send(t, "/v1/messages", failAllTurn, claudeCodeHeaders("session-a", "main")...)
	require.Equal(t, []string{"fail-model"}, backedOff.called, "the session's backoff keeps the chain from fail-msg")
	require.GreaterOrEqual(t, backedOff.status, 500, "%s", backedOff.body)
	warnings := backedOff.header.Get("x-vsr-warnings")
	require.Contains(t, warnings, `fallback;model="fail-model";status=503`)
	require.Contains(t, warnings, `fallback;model="fail-msg";skipped="circuit_open"`)
	execution := chainRecord(t, backedOff)
	require.Equal(t, "circuit_open", execution.FinalStatus)
	require.Equal(t, []fallback.SkippedCandidate{{Model: "fail-msg", Reason: "circuit_open"}}, execution.Skipped)

	other := h.send(t, "/v1/messages", failAllTurn, claudeCodeHeaders("session-b", "main")...)
	require.Equal(t, []string{"fail-model", "fail-model"}, other.called,
		"one session's failures opened the breaker every session shares")
	warnings = other.header.Get("x-vsr-warnings")
	require.Contains(t, warnings, `fallback;model="fail-msg";status=503`)
	require.NotContains(t, warnings, "skipped")
}
