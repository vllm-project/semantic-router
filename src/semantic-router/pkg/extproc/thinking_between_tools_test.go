package extproc

import (
	"net/http"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/internal/agentmatrix"
)

// Claude Sonnet 5.5 can leave out its thinking up front and still think between its tool
// calls. A Claude gets that as it came. For any other model it is adaptive thinking.
func TestThinkingBetweenToolCallsGoesWhereAdaptiveGoes(t *testing.T) {
	const between, adaptively = `"thinking":{"type":"between_tools"},"output_config":{"effort":"high"}`, `"thinking":{"type":"adaptive"},"output_config":{"effort":"high"}`
	for _, model := range []string{"{model: claude, use_reasoning: true, reasoning_effort: medium}", "{model: gpt, use_reasoning: true}", "{model: open}"} {
		for _, policy := range []string{"always", "when_client_unset", "never"} {
			eachWay(t, model+", "+policy, func(t *testing.T, stream bool) {
				v := newViewer(t, model, replacing(t, "reasoning_effort_policy: always", "reasoning_effort_policy: "+policy))
				want, _, _ := v.ask(t, messagesAPI, adaptively, stream)
				got, _, _ := v.ask(t, messagesAPI, between, stream)
				body := string(want.Body)
				if policy != "always" && gjson.Get(body, "thinking").Exists() {
					body, _ = sjson.Set(body, "thinking.type", "between_tools")
				}
				require.JSONEq(t, body, string(got.Body))
			})
		}
	}
}

// So a model that isn't said to reason is no candidate for it.
func TestThinkingBetweenToolCallsAsksForAModelThatReasons(t *testing.T) {
	v := newViewer(t, "{model: claude}", replacing(t, "{name: claude, api_format: messages, reasoning: {family: claude-effort-adaptive},", "{name: claude, api_format: messages, capabilities: [chat],"), replacing(t, "  - name: agent\n", "  - name: agent\n    candidate_requirements: {capabilities: declared}\n"))
	v.session.Script(agentmatrix.Step{Text: "Done."})
	for thinking, status := range map[string]int{`"top_k":5`: http.StatusOK, `"thinking":{"type":"adaptive"}`: http.StatusServiceUnavailable, `"thinking":{"type":"between_tools"}`: http.StatusServiceUnavailable} {
		call := v.h.exchange(t, "/v1/messages", `{"model":"vllm-sr/auto","max_tokens":4096,`+thinking+`,"messages":[{"role":"user","content":"`+v.mark+` Read the notes."}]}`)
		require.Equal(t, status, call.status, "%s: %s", thinking, call.body)
	}
}
