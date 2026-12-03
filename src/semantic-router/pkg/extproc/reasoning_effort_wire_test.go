package extproc

import (
	"regexp"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
)

// effortModels are models behind a gateway, each with its catalog reasoning
// family: an OpenAI-compatible gateway that reads OpenAI's reasoning_effort,
// the same family on a backend that names no transport, and the gateway's
// Anthropic Messages API.
const effortModels = `    - name: effort-gpt
      provider_model_id: effort-gpt
      api_format: openai
      reasoning: {family: gpt-6-astra}
      backend_refs: [{name: fake-effort-gpt, endpoint: "http://BACKEND/v1", provider: openai-compatible, reasoning_transport: top_level_effort}]
    - name: effort-template
      provider_model_id: effort-template
      api_format: openai
      reasoning: {family: gpt-6-astra}
      backend_refs: [{name: fake-effort-template, endpoint: "http://BACKEND/v1", provider: openai-compatible}]
    - name: effort-gemini
      provider_model_id: effort-gemini
      api_format: openai
      reasoning: {family: gemini-flash-three-level-medium}
      backend_refs: [{name: fake-effort-gemini, endpoint: "http://BACKEND/v1", provider: openai-compatible, reasoning_transport: top_level_effort}]
    - name: effort-claude
      provider_model_id: effort-claude
      api_format: messages
      reasoning: {family: claude-effort-adaptive}
      backend_refs: [{name: fake-effort-claude, endpoint: "http://BACKEND", provider: anthropic-compatible}]
`

const effortSignals = `        - {name: effortgpt, operator: OR, keywords: ["EFFORTGPT"], case_sensitive: true}
        - {name: efforttemplate, operator: OR, keywords: ["EFFORTTEMPLATE"], case_sensitive: true}
        - {name: effortgemini, operator: OR, keywords: ["EFFORTGEMINI"], case_sensitive: true}
        - {name: effortclaude, operator: OR, keywords: ["EFFORTCLAUDE"], case_sensitive: true}
        - {name: effortfailover, operator: OR, keywords: ["EFFORTFAILOVER"], case_sensitive: true}
`

const effortDecisions = `      - name: effort-gpt
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: effortgpt}]}
        modelRefs: [{model: effort-gpt, use_reasoning: true, reasoning_effort: high}]
      - name: effort-template
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: efforttemplate}]}
        modelRefs: [{model: effort-template, use_reasoning: true, reasoning_effort: high}]
      - name: effort-gemini
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: effortgemini}]}
        modelRefs: [{model: effort-gemini, use_reasoning: true, reasoning_effort: low}]
      - name: effort-claude
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: effortclaude}]}
        modelRefs: [{model: effort-claude, use_reasoning: true, reasoning_effort: high}]
      - name: effort-failover
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: effortfailover}]}
        modelRefs: [{model: fail-model}, {model: effort-gpt, use_reasoning: true, reasoning_effort: high}]
        fallback: {enabled: true, max_attempts: 2}
`

// servedBackendRef finds the fake backend's address the harness wrote into its
// config before applying edits.
var servedBackendRef = regexp.MustCompile(`endpoint: (127\.0\.0\.1:\d+)`)

func withEffortRoutes(policy string) func(string) string {
	return func(cfg string) string {
		backend := servedBackendRef.FindStringSubmatch(cfg)[1]
		cfg = strings.Replace(cfg, "entrypoints:\n", strings.ReplaceAll(effortModels, "BACKEND", backend)+"entrypoints:\n", 1)
		cfg = strings.Replace(cfg, "    decisions:\n      - name: block\n", effortSignals+"    decisions:\n"+effortDecisions+"      - name: block\n", 1)
		return withReasoningEffortPolicy(policy)(cfg)
	}
}

// withReasoningEffortPolicy sets providers.defaults.reasoning_effort_policy.
func withReasoningEffortPolicy(policy string) func(string) string {
	return func(cfg string) string {
		if policy == "" {
			return cfg
		}
		return strings.Replace(cfg, "providers:\n  defaults: {model: main-model}\n", "providers:\n  defaults: {model: main-model, reasoning_effort_policy: "+policy+"}\n", 1)
	}
}

func upstreamField(t *testing.T, body map[string]any, path ...string) any {
	t.Helper()
	var value any = body
	for _, key := range path {
		object, ok := value.(map[string]any)
		if !ok {
			return nil
		}
		value = object[key]
	}
	return value
}

func effortRequest(text, effortField string) string {
	return `{"model":"vllm-sr/auto","max_tokens":2048` + effortField + `,"messages":[{"role":"user","content":"` + text + `"}]}`
}

// A decision's effort reaches each backend in the field its API reads: a
// gateway's OpenAI-compatible Chat API that reads reasoning_effort (GPT and
// Gemini), a backend that names no transport in chat_template_kwargs, as a
// vLLM model server reads it, and Claude on the Messages API as
// output_config.effort with adaptive thinking.
func TestADecisionsEffortReachesEachBackendsAPI(t *testing.T) {
	h := newServedModelHarness(t, withEffortRoutes(""))
	for _, tc := range []struct {
		name, path, text string
		check            func(t *testing.T, body map[string]any)
	}{
		{"gpt", "/v1/chat/completions", "EFFORTGPT question", func(t *testing.T, body map[string]any) {
			require.Equal(t, "high", body["reasoning_effort"])
			require.Nil(t, body["chat_template_kwargs"])
		}},
		{"gemini", "/v1/chat/completions", "EFFORTGEMINI question", func(t *testing.T, body map[string]any) {
			require.Equal(t, "low", body["reasoning_effort"])
		}},
		{"no transport", "/v1/chat/completions", "EFFORTTEMPLATE question", func(t *testing.T, body map[string]any) {
			require.Nil(t, body["reasoning_effort"])
			require.Equal(t, "high", upstreamField(t, body, "chat_template_kwargs", "reasoning_effort"))
		}},
		{"claude", "/v1/messages", "EFFORTCLAUDE question", func(t *testing.T, body map[string]any) {
			require.Equal(t, "high", upstreamField(t, body, "output_config", "effort"))
			require.Equal(t, "adaptive", upstreamField(t, body, "thinking", "type"))
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			call := h.send(t, tc.path, effortRequest(tc.text, ""))
			require.Len(t, call.bodies, 1)
			tc.check(t, call.bodies[0])
		})
	}
}

// withEntrypointEffortPolicy sets the reasoning_effort_policy of the harness's
// entrypoint.
func withEntrypointEffortPolicy(policy string) func(string) string {
	return func(cfg string) string {
		return strings.Replace(cfg, "recipe: agent, default: true}", "recipe: agent, default: true, reasoning_effort_policy: "+policy+"}", 1)
	}
}

// A decision's effort replaces the one a client sets, through Chat and
// Messages alike, as agents that send an effort on every request would
// otherwise decide it; reasoning_effort_policy: when_client_unset keeps the
// client's, and an entrypoint's policy replaces the providers.defaults one.
func TestADecisionsEffortReplacesTheClientsUnlessThePolicyKeepsIt(t *testing.T) {
	for _, tc := range []struct {
		name  string
		edits []func(string) string
		want  string
	}{
		{"default", nil, "high"},
		{"always", []func(string) string{withReasoningEffortPolicy("always")}, "high"},
		{"when_client_unset", []func(string) string{withReasoningEffortPolicy("when_client_unset")}, "low"},
		{"entrypoint keeps", []func(string) string{withEntrypointEffortPolicy("when_client_unset")}, "low"},
		{"entrypoint replaces", []func(string) string{withReasoningEffortPolicy("when_client_unset"), withEntrypointEffortPolicy("always")}, "high"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := newServedModelHarness(t, append([]func(string) string{withEffortRoutes("")}, tc.edits...)...)
			chat := h.send(t, "/v1/chat/completions", effortRequest("EFFORTGPT question", `,"reasoning_effort":"low"`))
			require.Equal(t, tc.want, chat.bodies[0]["reasoning_effort"])
			claude := h.send(t, "/v1/messages", effortRequest("EFFORTCLAUDE question", `,"output_config":{"effort":"low"}`))
			require.Equal(t, tc.want, upstreamField(t, claude.bodies[0], "output_config", "effort"))
		})
	}
}

// A fallback candidate follows the same policy as the primary: it gets its
// own decision's effort by default and keeps the client's under
// when_client_unset.
func TestAFallbackCandidateFollowsTheEffortPolicy(t *testing.T) {
	for policy, want := range map[string]string{"": "high", "when_client_unset": "low"} {
		t.Run("policy="+policy, func(t *testing.T) {
			h := newServedModelHarness(t, withEffortRoutes(policy))
			call := h.send(t, "/v1/chat/completions", effortRequest("EFFORTFAILOVER question", `,"reasoning_effort":"low"`))
			require.Equal(t, []string{"fail-model", "effort-gpt"}, call.called)
			require.Equal(t, want, call.bodies[1]["reasoning_effort"])
		})
	}
}

// A client's effort that a request keeps reaches its model as the model's
// family accepts it: an xhigh a three-level Gemini does not list goes as high,
// as a model that rejects an effort outside its levels still answers.
func TestAClientsEffortFitsTheModelsLevels(t *testing.T) {
	h := newServedModelHarness(t, withEffortRoutes("when_client_unset"))
	call := h.send(t, "/v1/chat/completions", effortRequest("EFFORTGEMINI question", `,"reasoning_effort":"xhigh"`))
	require.Equal(t, "high", call.bodies[0]["reasoning_effort"])

	family := &config.ReasoningFamilyConfig{Levels: []string{"low", "medium"}}
	for effort, want := range map[string]string{
		"high": "medium", "max": "medium", "medium": "medium", "minimal": "low", "none": "none", "budget": "budget", "": "",
	} {
		require.Equal(t, want, effortTheModelAccepts(family, effort), effort)
	}
	require.Equal(t, "high", effortTheModelAccepts(&config.ReasoningFamilyConfig{}, "high"), "a family without levels takes any effort")
}

// The trace names the effort a request was sent with and where it came from.
func TestTheTraceNamesTheEffortAndItsSource(t *testing.T) {
	for _, tc := range []struct {
		client, sent, want string
	}{{"", "high", `on;effort=high;source=route`}, {"low", "low", `on;effort=low;source=client`}, {"low", "high", `on;effort=high;source=route`}} {
		ctx := &RequestContext{
			Headers: map[string]string{headers.VSRDebug: "true"}, VSRReasoningMode: "on",
			dispatchReasoningEffort: tc.sent, clientReasoningEffort: tc.client,
		}
		require.Equal(t, tc.want, traceMembersOf(t, responseTrace(ctx))[headers.TraceReasoning], "client %q, sent %q", tc.client, tc.sent)
	}
}
