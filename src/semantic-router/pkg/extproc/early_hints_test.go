package extproc

import (
	"context"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// A client that asks for early hints gets, once the Router has routed its
// request, the recipe, decision and model its response will name, and the
// trace when it may read it; a client that does not ask gets none.
func TestEarlyHintsNameTheRouteBeforeTheUpstreamCall(t *testing.T) {
	h := newServedModelHarness(t, withDebugHeaders)
	hintsFor := func(extra ...routing.HeaderField) routing.Header {
		request := append(routing.Header{
			{Name: ":method", Value: "POST"},
			{Name: ":path", Value: "/v1/chat/completions"},
			{Name: ":authority", Value: "router"},
			{Name: ":scheme", Value: "http"},
			{Name: "content-type", Value: "application/json"},
		}, extra...)
		plan, err := h.engine.Plan(context.Background(), &routing.Request{Header: request, Body: []byte(chatBody("STEADY question", ""))})
		require.NoError(t, err)
		require.NotNil(t, plan.Call)
		plan.Finish(nil)
		return plan.EarlyHints
	}
	require.Empty(t, hintsFor())

	asked := routing.HeaderField{Name: headers.VSREarlyHints, Value: "1"}
	hints := hintsFor(asked)
	require.Equal(t, "agent", hints.Get(headers.VSRSelectedRecipe))
	require.Equal(t, "steady", hints.Get(headers.VSRSelectedDecision))
	require.Equal(t, "cheap-model", hints.Get(headers.VSRSelectedModel))
	require.Empty(t, hints.Get(headers.VSRTrace), "the trace is for a caller that asks for it")

	trace := traceMembersOf(t, hintsFor(asked, routing.HeaderField{Name: headers.VSRDebug, Value: "true"}).Get(headers.VSRTrace))
	require.Equal(t, "openai", trace[headers.TraceClientProtocol])
}

// withDebugHeaders lets every caller ask for x-vsr-trace, and adds a decision
// whose models all fail.
func withDebugHeaders(cfg string) string {
	cfg = strings.Replace(cfg, "    decisions:\n      - name: block\n", `        - {name: allfail, operator: OR, keywords: ["ALLFAIL"], case_sensitive: true}
    decisions:
      - name: allfail
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: allfail}]}
        modelRefs: [{model: fail-model}, {model: fail-msg}]
        fallback: {enabled: true, max_attempts: 2}
      - name: block
`, 1)
	return strings.Replace(cfg, "global:\n  router:\n", "global:\n  router:\n    headers: {debug: any}\n", 1)
}
