package extproc

import (
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

// acceptingSystemMessageRole accepts sending a system message where its
// backend refuses one as user text, as AutoMix does.
func acceptingSystemMessageRole(cfg string) string {
	return strings.Replace(cfg, "global:\n  router:\n", "global:\n  router:\n    allow_lossy_translation: [\"messages[].role\"]\n", 1)
}

// claudeRefusal is Claude's refusal of a system message after an assistant
// turn.
const claudeRefusal = "messages.20: role 'system' must follow a 'user' message or an 'assistant' message ending in a server tool result"

// writeGatewayWrappedRefusal answers as AMD's gateway does when Claude refuses
// a request: its own envelope, with Claude's error in response.
func writeGatewayWrappedRefusal(w http.ResponseWriter) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusBadRequest)
	_, _ = fmt.Fprintf(w, `{"elapsed":812,"llmService":"anthropic","deploymentInfo":{"name":"eastus2-01"},"statusCode":400,`+
		`"response":{"type":"error","error":{"type":"invalid_request_error","message":%q},"request_id":"req_011"},`+
		`"message":"Request failed with status code 400"}`, claudeRefusal)
}

// withWrappedErrorModel adds wrapped-msg, a Claude model behind that gateway,
// and its rule.
func withWrappedErrorModel(cfg string) string {
	cfg = strings.Replace(cfg, "entrypoints:\n", `    - name: wrapped-msg
      provider_model_id: wrapped-error-model
      api_format: messages
      backend_refs: [{name: fake-wrapped-msg, endpoint: `+servedBackendAddress(cfg)+`, protocol: http, provider: anthropic}]
entrypoints:
`, 1)
	return strings.Replace(cfg, "    decisions:\n      - name: block\n", `        - {name: wrappederror, operator: OR, keywords: ["WRAPPEDERROR"], case_sensitive: true}
    decisions:
      - name: wrappederror
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: wrappederror}]}
        modelRefs: [{model: wrapped-msg}]
      - name: block
`, 1)
}

// sentRoles are the roles of the messages a Messages backend got.
func sentRoles(t *testing.T, body map[string]any) []string {
	t.Helper()
	messages, _ := body["messages"].([]any)
	roles := make([]string, 0, len(messages))
	for _, message := range messages {
		entry, _ := message.(map[string]any)
		roles = append(roles, fmt.Sprint(entry["role"]))
	}
	return roles
}

// sentTexts are the texts of the message at index a Messages backend got.
func sentTexts(t *testing.T, body map[string]any, index int) []string {
	t.Helper()
	messages, _ := body["messages"].([]any)
	require.Greater(t, len(messages), index)
	message, _ := messages[index].(map[string]any)
	blocks, _ := message["content"].([]any)
	texts := make([]string, 0, len(blocks))
	for _, block := range blocks {
		entry, _ := block.(map[string]any)
		texts = append(texts, fmt.Sprint(entry["text"]))
	}
	return texts
}

const permissionsUpdate = "<permissions instructions>Approval policy is now never.</permissions instructions>"

// A Codex turn whose history holds a developer item after an assistant turn,
// and a Chat turn with a system message there, reach a Claude backend with
// that instruction opening the next user turn, where Claude takes it, and
// the client is told. Without the loss accepted, the backend gets the
// instruction where the client put it.
func TestAnInstructionAfterAnAssistantTurnReachesClaudeAsUserText(t *testing.T) {
	codex := func(stream bool) string {
		return fmt.Sprintf(`{"model":"vllm-sr/auto","stream":%t,"store":false,"input":[`+
			`{"role":"user","content":"SEARCHCLAUDE Plan the cache migration."},`+
			`{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Here is the plan."}]},`+
			`{"type":"message","role":"developer","content":[{"type":"input_text","text":%q}]},`+
			`{"role":"user","content":"SEARCHCLAUDE Now write the migration."}]}`, stream, permissionsUpdate)
	}
	chat := func(stream bool) string {
		return fmt.Sprintf(`{"model":"vllm-sr/auto","stream":%t,"max_tokens":64,"messages":[`+
			`{"role":"user","content":"SEARCHCLAUDE Plan the cache migration."},{"role":"assistant","content":"Here is the plan."},`+
			`{"role":"system","content":%q},{"role":"user","content":"SEARCHCLAUDE Now write the migration."}]}`, stream, permissionsUpdate)
	}
	for _, client := range []struct {
		path string
		body func(bool) string
	}{{"/v1/responses", codex}, {"/v1/chat/completions", chat}} {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/stream=%t", client.path, stream), func(t *testing.T) {
				answer := newServedModelHarness(t, withSearchModels, acceptingSystemMessageRole).send(t, client.path, client.body(stream))
				require.Equal(t, http.StatusOK, answer.status, string(answer.body))
				require.Equal(t, []string{"search-claude"}, answer.called)
				require.Equal(t, []string{"user", "assistant", "user"}, sentRoles(t, answer.bodies[0]))
				require.Equal(t, []string{permissionsUpdate, "SEARCHCLAUDE Now write the migration."}, sentTexts(t, answer.bodies[0], 2))
				require.Contains(t, answer.header.Get("x-vsr-warnings"),
					`reason="1 system messages after an assistant turn sent as user text in place";field="messages[].role"`)

				kept := newServedModelHarness(t, withSearchModels).send(t, client.path, client.body(stream))
				require.Equal(t, []string{"user", "assistant", "system", "user"}, sentRoles(t, kept.bodies[0]))
			})
		}
	}
}

// After Codex compacts, its input holds no assistant item, and a developer item
// comes between two user messages, where Claude refuses a system message, as
// it does a Chat client's system message there. The instruction reaches a
// Claude backend opening the next user turn, and the client is told. Without
// the loss accepted, the backend gets it where the client put it.
func TestAnInstructionBetweenUserTurnsReachesClaudeAsUserText(t *testing.T) {
	const (
		environment = "<environment_context><cwd>/repo</cwd></environment_context>"
		agents      = "# AGENTS.md instructions for /repo"
		summary     = "Summary of the conversation so far: a cache migration was planned, and the plan was corrected."
	)
	codex := func(stream bool) string {
		item := func(role, text string) string {
			return fmt.Sprintf(`{"type":"message","role":%q,"content":[{"type":"input_text","text":%q}]}`, role, text)
		}
		return fmt.Sprintf(`{"model":"vllm-sr/auto","stream":%t,"store":false,"input":[%s]}`, stream, strings.Join([]string{
			item("developer", "You are Codex, a coding agent."), item("user", environment), item("user", agents),
			item("developer", permissionsUpdate), item("user", "SEARCHCLAUDE Plan the cache migration."),
			item("user", "That plan is wrong."), item("user", summary), item("user", "SEARCHCLAUDE Now write the migration."),
		}, ","))
	}
	chat := func(stream bool) string {
		message := func(role, text string) string { return fmt.Sprintf(`{"role":%q,"content":%q}`, role, text) }
		return fmt.Sprintf(`{"model":"vllm-sr/auto","stream":%t,"max_tokens":64,"messages":[%s]}`, stream, strings.Join([]string{
			message("system", "You are a coding agent."), message("user", environment), message("user", agents),
			message("system", permissionsUpdate), message("user", "SEARCHCLAUDE Plan the cache migration."),
			message("user", "That plan is wrong."), message("user", summary), message("user", "SEARCHCLAUDE Now write the migration."),
		}, ","))
	}
	for _, client := range []struct {
		path string
		body func(bool) string
	}{{"/v1/responses", codex}, {"/v1/chat/completions", chat}} {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/stream=%t", client.path, stream), func(t *testing.T) {
				answer := newServedModelHarness(t, withSearchModels, acceptingSystemMessageRole).send(t, client.path, client.body(stream))
				require.Equal(t, http.StatusOK, answer.status, string(answer.body))
				require.Equal(t, []string{"search-claude"}, answer.called)
				require.Equal(t, []string{"user", "user", "user", "user", "user", "user"}, sentRoles(t, answer.bodies[0]))
				require.Equal(t, []string{permissionsUpdate, "SEARCHCLAUDE Plan the cache migration."}, sentTexts(t, answer.bodies[0], 2))
				require.Contains(t, answer.header.Get("x-vsr-warnings"),
					`reason="1 system messages before a user turn sent as user text in place";field="messages[].role"`)

				kept := newServedModelHarness(t, withSearchModels).send(t, client.path, client.body(stream))
				require.Equal(t, []string{"user", "user", "system", "user", "user", "user", "user"}, sentRoles(t, kept.bodies[0]))
			})
		}
	}
}

// A provider's refusal that the gateway wraps in its own envelope reaches the
// client as the provider's own message, in the client's protocol, not as an
// unreadable reply.
func TestAGatewayWrappedRefusalReachesTheClientAsTheProvidersError(t *testing.T) {
	for _, client := range []struct{ path, body string }{
		{"/v1/responses", `{"model":"vllm-sr/auto","store":false,"input":"WRAPPEDERROR Plan the cache migration."}`},
		{"/v1/chat/completions", `{"model":"vllm-sr/auto","max_tokens":64,"messages":[{"role":"user","content":"WRAPPEDERROR Plan the cache migration."}]}`},
		{"/v1/messages", `{"model":"vllm-sr/auto","max_tokens":64,"messages":[{"role":"user","content":"WRAPPEDERROR Plan the cache migration."}]}`},
	} {
		t.Run(client.path, func(t *testing.T) {
			answer := newServedModelHarness(t, withWrappedErrorModel).send(t, client.path, client.body)
			require.Equal(t, http.StatusBadRequest, answer.status, string(answer.body))
			require.Equal(t, []string{"wrapped-error-model"}, answer.called)
			require.Contains(t, string(answer.body), "role 'system' must follow a 'user' message")
			require.Contains(t, string(answer.body), "invalid_request_error")
			require.NotContains(t, string(answer.body), "not a readable error")
			require.NotContains(t, string(answer.body), "eastus2-01")
		})
	}
}
