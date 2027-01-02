package extproc

import (
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

// moveControls lets a request bypass compression or set its target.
const moveControls = "{enabled: true, allowed: [bypass, target]}"

// moveCompression is a context plugin that shrinks long tool outputs, ranked
// without a model, with the given request controls.
func moveCompression(enabled bool, controls string) string {
	return fmt.Sprintf("{type: context, configuration: {enabled: %t, budget: {max_tokens: 1000}, compress: {match: {recall: {method: bm25}}, targets: {tool_outputs: "+
		"{mode: extractive, min_tokens: 1000, target_tokens: 500}}, request_controls: %s}}}", enabled, controls)
}

// moveGlobalPlugin adds plugin to global.plugins of a learning or handoff
// recipe, whose decisions inherit it.
func moveGlobalPlugin(recipe, plugin string) string {
	return strings.NewReplacer("global: {", "global: {plugins: ["+plugin+"], ", "global:\n", "global:\n  plugins: ["+plugin+"]\n").Replace(recipe)
}

func moveControl(directives string) map[string]string {
	return map[string]string{headers.VSRCompressionControl: directives}
}

// A narrow model with moveShortWindow holds moveShrunkLimit beside a
// moveLongOutput that compression shrank, but not beside the whole of it.
const (
	moveShortWindow = 8_192
	moveShrunkLimit = 6_000
)

// moveLongOutput is a tool output of about 2,600 tokens.
func moveLongOutput() step {
	var output strings.Builder
	for line := range 200 {
		fmt.Fprintf(&output, "inventory record %d: shelf %d holds unrelated billing values\n", line, line%37)
	}
	return step{tool: "Bash", command: "go test ./...", output: output.String()}
}

// A request that bypasses its decision's compression is dispatched as it was
// sent, so compression will not make room for its limit: adaptation leaves the
// model out as it does without compression.
func TestLearningNeverMovesATurnThatBypassesCompressionToAModelItsOutputLimitOverruns(t *testing.T) {
	for _, tt := range []struct {
		set, protection, session, refs string
		format                         llmprotocol.WireFormat
	}{
		{"tier", moveUnprotected, "", "[{model: wide}]", llmprotocol.OpenAIChatV1},
		{"tier", moveUnprotected, "", "[{model: wide}]", llmprotocol.OpenAIResponsesV1},
		{"tier", moveProtected, "", "[{model: wide}]", llmprotocol.AnthropicMessagesV1},
		{"tier", moveProtected, "s1", "[{model: wide}]", llmprotocol.OpenAIChatV1},
		{"tier", moveHeld, "s1", "[{model: wide}]", llmprotocol.AnthropicMessagesV1},
		{"global", moveUnprotected, "", "[{model: wide}]", llmprotocol.OpenAIChatV1},
		{"decision", moveUnprotected, "", "[{model: wide}, {model: narrow}]", llmprotocol.OpenAIChatV1},
	} {
		t.Run(fmt.Sprintf("%s/%s/%s/%s", tt.set, tt.protection, tt.session, tt.format), func(t *testing.T) {
			g := newMoveGateway(t, moveNarrowWindow, moveGlobalPlugin(moveLearningRecipe(tt.set, tt.protection, tt.refs, ""), moveCompression(true, moveControls)))
			for turn := 0; turn <= 6; turn++ {
				require.Equal(t, moveOnWide, g.send(moveRequest{
					format: tt.format, session: tt.session, limit: moveLargeLimit, prompt: moveInstruction + movePadding, steps: moveSteps(turn), headers: moveControl("bypass"),
				}), "turn %d", turn)
			}
			require.True(t, g.cold("narrow"), "a model that was never called has no experience")
			require.False(t, g.cold("wide"))
		})
	}
}

// So does a planned handoff: the loop stays where it is served, nothing is
// noted, and it is handed over on the first turn whose limit fits.
func TestAHandoffThatBypassesCompressionWaitsUntilItsModelHoldsTheOutputLimit(t *testing.T) {
	steps := append([]step{edit(), edit(), bash("go test ./...")}, moveSteps(5)...)
	for _, format := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, llmprotocol.AnthropicMessagesV1} {
		t.Run(string(format), func(t *testing.T) {
			g := newMoveGateway(t, moveNarrowWindow, moveGlobalPlugin(moveHandoffRecipe("wide", "narrow"), moveCompression(true, moveControls)), "plan")
			q := moveRequest{format: format, session: "s1", limit: moveLargeLimit, prompt: "Plan and make the cache migration." + movePadding, headers: moveControl("bypass")}
			for turn := 0; turn <= 6; turn++ {
				q.steps = steps[:turn]
				require.Equal(t, moveOnWide, g.send(q), "turn %d", turn)
			}
			q.limit, q.steps = moveSmallLimit, steps[:7]
			require.Equal(t, "narrow 8192", g.send(q), "the handoff goes ahead")
			q.steps = steps[:8]
			require.Equal(t, "narrow 8192", g.send(q), "and the loop stays there")
			require.Equal(t, 1, g.decider.calls(), "no turn is decided anew")
		})
	}
}

// And the way back, once the handoff's model keeps failing.
func TestAStuckHandoffThatBypassesCompressionReturnsOnlyToAModelThatHoldsTheOutputLimit(t *testing.T) {
	failed := step{tool: "Bash", command: "pytest", output: "==== 2 failed, 10 passed in 0.12s ===="}
	steps := []step{edit(), edit(), bash("make"), failed, failed, failed}
	g := newMoveGateway(t, moveNarrowWindow, moveGlobalPlugin(moveHandoffRecipe("narrow", "wide"), moveCompression(true, moveControls)), "plan")
	q := moveRequest{format: llmprotocol.AnthropicMessagesV1, session: "s1", prompt: "Plan it." + movePadding, headers: moveControl("bypass")}
	for turn, want := range []struct {
		limit  int
		served string
	}{
		{moveSmallLimit, "narrow 8192"},
		{moveSmallLimit, "narrow 8192"},
		{moveSmallLimit, "narrow 8192"},
		{moveSmallLimit, "wide 8192"}, // handed over
		{moveLargeLimit, moveOnWide},
		{moveLargeLimit, moveOnWide},    // stuck, but narrow holds no such turn
		{moveSmallLimit, "narrow 8192"}, // returned
	} {
		q.limit, q.steps = want.limit, steps[:turn]
		require.Equal(t, want.served, g.send(q), "turn %d", turn)
	}
}

// Compression spares a model the check exactly when it runs: a move goes ahead
// where compression makes room for the limit, and waits where the plugin is
// absent or off, or the request bypasses it. A bypass counts only where the
// decision's effective controls allow it, under the header they name.
func TestAMoveCountsOnCompressionOnlyWhenItRuns(t *testing.T) {
	const stays, moved, custom = "wide 6000", "narrow 6000", "{enabled: true, header: x-shrink, allowed: [bypass]}"
	for name, tt := range map[string]struct {
		global, decision string
		headers          map[string]string
		want             string
	}{
		"absent":                      {"", "", nil, stays},
		"absent, bypass sent":         {"", "", moveControl("bypass"), stays},
		"off":                         {moveCompression(false, moveControls), "", nil, stays},
		"on":                          {moveCompression(true, moveControls), "", nil, moved},
		"on in the decision":          {"", moveCompression(true, moveControls), nil, moved},
		"target":                      {moveCompression(true, moveControls), "", moveControl("target=400"), moved},
		"unknown directive":           {moveCompression(true, moveControls), "", moveControl("skip"), moved},
		"bypassed":                    {moveCompression(true, moveControls), "", moveControl("bypass"), stays},
		"bypassed in the decision":    {"", moveCompression(true, moveControls), moveControl("bypass"), stays},
		"bypassed before a target":    {moveCompression(true, moveControls), "", moveControl(" Bypass , target=400"), stays},
		"bypassed after a target":     {moveCompression(true, moveControls), "", moveControl("target=400,bypass"), stays},
		"bypass not allowed":          {moveCompression(true, "{enabled: true, allowed: [target]}"), "", moveControl("bypass"), moved},
		"controls off":                {moveCompression(true, "{enabled: false, allowed: [bypass]}"), "", moveControl("bypass"), moved},
		"custom header":               {moveCompression(true, custom), "", map[string]string{"X-Shrink": "bypass"}, stays},
		"not the custom header":       {moveCompression(true, custom), "", moveControl("bypass"), moved},
		"decision takes the controls": {moveCompression(true, moveControls), "{type: context, configuration: {compress: {request_controls: {enabled: false}}}}", moveControl("bypass"), moved},
		"decision gives the controls": {moveCompression(true, "{enabled: false}"), "{type: context, configuration: {compress: {request_controls: " + moveControls + "}}}", moveControl("bypass"), stays},
		"decision turns it off":       {moveCompression(true, moveControls), "{type: context, configuration: {enabled: false}}", nil, stays},
	} {
		plugins := ""
		if tt.decision != "" {
			plugins = "\n        plugins: [" + tt.decision + "]"
		}
		layer := func(recipe string) string {
			if tt.global != "" {
				recipe = moveGlobalPlugin(recipe, tt.global)
			}
			return recipe
		}
		t.Run("adaptation/"+name, func(t *testing.T) {
			g := newMoveGateway(t, moveShortWindow, layer(moveLearningRecipe("tier", moveUnprotected, "[{model: wide}]", plugins)))
			g.learn("work", "wide", routerLearningOutcomeUnderpowered) // so narrow is the cold one
			require.Equal(t, tt.want, g.send(moveRequest{limit: moveShrunkLimit, prompt: moveInstruction, steps: []step{moveLongOutput()}, headers: tt.headers}))
			require.Equal(t, tt.want == stays, g.cold("narrow"), "a model gains experience by serving")
		})
		t.Run("handoff/"+name, func(t *testing.T) {
			recipe := strings.Replace(moveHandoffRecipe("wide", "narrow"), "        handoff: ", strings.TrimPrefix(plugins+"\n        handoff: ", "\n"), 1)
			g := newMoveGateway(t, moveShortWindow, layer(recipe), "plan")
			steps := []step{edit(), edit(), moveLongOutput()}
			for turn, want := range []string{stays, stays, stays, tt.want} {
				require.Equal(t, want, g.send(moveRequest{session: "s1", limit: moveShrunkLimit, prompt: "Plan the change.", steps: steps[:turn], headers: tt.headers}), "turn %d", turn)
			}
			require.Equal(t, 1, g.decider.calls())
		})
	}
}

// A bypass takes nothing else away: a model that holds the limit, or no limit,
// or whose window is unknown, or for which final admission would lower the limit
// (#9197), or whose Responses backend shortens the input itself, is explored as
// before.
func TestLearningStillExploresAModelThatHoldsATurnThatBypassesCompression(t *testing.T) {
	for name, tt := range map[string]struct {
		window, limit int
		format        llmprotocol.WireFormat
		truncation    string
		want          string
	}{
		"small limit":          {window: moveNarrowWindow, limit: moveSmallLimit, want: "narrow 8192"},
		"no limit":             {window: moveNarrowWindow, want: "narrow 0"},
		"unknown window":       {limit: moveLargeLimit, want: "narrow 128000"},
		"limit in the band":    {window: moveNarrowWindow, limit: 117_000, want: "narrow 113"},
		"automatic truncation": {window: moveNarrowWindow, limit: moveLargeLimit, format: llmprotocol.OpenAIResponsesV1, truncation: "auto", want: "narrow 128000"},
		"no truncation":        {window: moveNarrowWindow, limit: moveLargeLimit, format: llmprotocol.OpenAIResponsesV1, truncation: "disabled", want: moveOnWide},
	} {
		t.Run(name, func(t *testing.T) {
			backend := llmprotocol.OpenAIChatV1
			if tt.format != "" {
				backend = tt.format
			}
			g := newMoveGatewayOn(t, backend, tt.window, moveGlobalPlugin(moveLearningRecipe("tier", moveUnprotected, "[{model: wide}]", ""), moveCompression(true, moveControls)))
			g.learn("work", "wide", routerLearningOutcomeUnderpowered) // so narrow is the cold one
			served := g.send(moveRequest{format: tt.format, limit: tt.limit, prompt: moveInstruction + movePadding, steps: moveSteps(1), truncation: tt.truncation, headers: moveControl("bypass")})
			require.True(t, strings.HasPrefix(served, tt.want), served)
			require.Equal(t, tt.want == moveOnWide, g.cold("narrow"))
		})
	}
}

// A loop protection binds to narrow keeps it when its requests bypass
// compression, with the limit the window holds beside the whole prompt. A turn
// that bypasses nothing is compressed, and gets the whole limit there.
func TestABoundLoopThatBypassesCompressionKeepsItsModel(t *testing.T) {
	const lowered = `^narrow 5\d{3}$`
	for _, protection := range []string{moveProtected, moveHeld} {
		t.Run(protection, func(t *testing.T) {
			g := newMoveGateway(t, moveShortWindow, moveGlobalPlugin(moveLearningRecipe("tier", protection, "[{model: wide}]", ""), moveCompression(true, moveControls)))
			g.learn("quick", "wide", routerLearningOutcomeUnderpowered)
			g.learn("quick", "narrow", routerLearningOutcomeGoodFit)
			q := moveRequest{session: "s1", limit: 1_024, prompt: "Review this quickly.", headers: moveControl("bypass")}
			require.Equal(t, "narrow 1024", g.send(q))
			q.limit = moveShrunkLimit
			for turn := 1; turn <= 3; turn++ {
				q.steps = append(moveSteps(turn-1), moveLongOutput())
				require.Regexp(t, lowered, g.send(q), "turn %d", turn)
			}
			q.headers = nil
			require.Equal(t, "narrow 6000", g.send(q), "compressed")
			q.headers = moveControl("bypass")
			require.Regexp(t, lowered, g.send(q), "and not")
			q.limit = 1_024
			require.Equal(t, "narrow 1024", g.send(q))
		})
	}
}

// outputLimitOverruns reads the controls as compression itself does, and leaves
// no trace of them on the request: the decision it judges need not be the one
// that dispatches it, whose own controls may not allow the bypass.
func TestOutputLimitOverrunsReadsTheControlsCompressionDoes(t *testing.T) {
	const window = 32_768
	text, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.OpenAIChatV1,
		[]byte(`{"model":"auto","messages":[{"role":"user","content":"Review this.`+strings.Repeat(" a", 6_000)+`"}]}`))
	require.NoError(t, err)
	router := &OpenAIRouter{Config: &config.RouterConfig{BackendModels: config.BackendModels{ModelConfig: map[string]config.ModelParams{
		"exact": {ContextWindowSize: window, Tokenizer: "o200k_base"},
	}}}}
	for _, controls := range []map[string]any{
		nil,
		{"enabled": true, "allowed": []string{"bypass", "target"}},
		{"enabled": true, "allowed": []string{"target"}},
		{"enabled": false, "allowed": []string{"bypass"}},
		{"enabled": true, "header": "X-Shrink", "allowed": []string{" Bypass "}},
	} {
		compress := map[string]any{"targets": map[string]any{"tool_outputs": map[string]any{"mode": "extractive"}}}
		if controls != nil {
			compress["request_controls"] = controls
		}
		decision := &config.Decision{Name: "work", Plugins: []config.DecisionPlugin{{
			Type: config.DecisionPluginContext, Configuration: config.MustStructuredPayload(map[string]any{"enabled": true, "compress": compress}),
		}}}
		for _, sent := range []map[string]string{
			nil, moveControl(""), moveControl("bypass"), moveControl("BYPASS,target=9"), moveControl("target=9, bypass"), moveControl("target=9"),
			{"x-shrink": "bypass"},
			{http.CanonicalHeaderKey(headers.VSRCompressionControl): "bypass"},
		} {
			dispatched := text
			ran := &RequestContext{SemanticRequest: &dispatched, Headers: sent, VSRSelectedDecision: decision}
			require.NoError(t, router.applySemanticContextCompression(ran, &dispatched))
			bypassed := ran.ContextCompressionSkipReason == "bypassed"

			limited := text
			limited.Sampling.MaxOutputTokens = llmprotocol.Int64(window - 1_000)
			ctx := &RequestContext{SemanticRequest: &limited, Headers: sent}
			require.Equal(t, bypassed, router.outputLimitOverruns(ctx, decision, "exact", window-1_000), "%v %v", controls, sent)
			require.Empty(t, ctx.ContextCompressionSkipReason)
			require.Nil(t, ctx.ContextCompressionTargetTokens)
		}
	}
}
