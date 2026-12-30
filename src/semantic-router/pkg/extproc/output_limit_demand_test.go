package extproc

import (
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// withRouteLimit has the work decision set an output limit for a request that
// names none.
func withRouteLimit(t *testing.T, limit int) func(string) string {
	return replacing(t, "        modelRefs: [", fmt.Sprintf(
		"        plugins: [{type: request_params, configuration: {default_max_tokens: %d}}]\n        modelRefs: [", limit))
}

// A limit that only the route sets, as large as its model's window, takes the
// request from nobody: the decision's model serves it, though the next one has a
// wider window, and holds the loop. The client lost nothing, so it is told
// nothing. The log and Replay have the limit that was sent. An image, which
// nobody can count, changes nothing of that.
func TestALimitOnlyTheRouteSetsIsNoDemand(t *testing.T) {
	window := 131_072
	ceiling := int64(float64(window) * 0.97)
	image := "data:image/png;base64,iVBORw0KGgo="
	for client, content := range map[llmprotocol.WireFormat]map[string]any{
		llmprotocol.OpenAIChatV1: {
			"text": "WORK on a title",
			"image": []any{
				map[string]any{"type": "text", "text": "WORK on this picture"},
				map[string]any{"type": "image_url", "image_url": map[string]any{"url": image}},
			},
		},
		llmprotocol.OpenAIResponsesV1: {
			"text": "WORK on a title",
			"image": []any{
				map[string]any{"type": "input_text", "text": "WORK on this picture"},
				map[string]any{"type": "input_image", "image_url": image},
			},
		},
	} {
		for name, prompt := range content {
			t.Run(string(client)+"/"+name, func(t *testing.T) {
				core, logs := observer.New(zapcore.InfoLevel)
				t.Cleanup(zap.ReplaceGlobals(zap.New(core)))
				agent := newLoopAgent(t, client, withLoopModels("chat-a", "chat-b"),
					withWindows(t, map[string]int{"chat-a": window, "chat-b": 1_000_000}), withRouteLimit(t, window))
				agent.maxTokens = 0
				agent.history = []any{map[string]any{"role": "user", "content": prompt}}
				for step := range 2 {
					served := agent.send(t)
					require.Equal(t, http.StatusOK, served.status, string(served.body))
					require.Equal(t, []string{"chat-a"}, served.called)
					sent := sentOutputLimit(t, served.bodies[0])
					require.Less(t, sent, ceiling)
					require.Greater(t, sent, ceiling-llmprotocol.InputImageTokens-200)
					require.EqualValues(t, sent, *served.record.RouteDiagnostics.FinalAdmission.ReservedOutputTokens)
					require.NotContains(t, served.header.Get("x-vsr-warnings"), fittedOutputLimitReason)
					fitted := logs.FilterMessage("output_limit_fitted").All()
					require.Len(t, fitted, step+1)
					require.EqualValues(t, sent, fitted[step].ContextMap()["fitted"])
					agent.answer("package a")
				}
			})
		}
	}
}

// The last call of a run that several models work on streams to the client. It
// carries the limit of the request that started the run, and tells the client
// that it came down only when the client set it.
func TestARunLowersTheLimitOfItsStreamedAnswer(t *testing.T) {
	const window = 2_000
	h := newLooperHarness(t, looperFixture{name: "remom", decision: fmt.Sprintf(`
      modelRefs: [{model: model-a}, {model: model-b}]
      algorithm: {type: remom, remom: {breadth_schedule: [1], synthesis_model: model-b}}
      plugins: [{type: request_params, configuration: {default_max_tokens: %d}}]`, window)})
	h.setWindows(map[string]int{"model-a": 32_000, "model-b": window})
	streamed := true
	h.router.Config.Looper.Streaming.Enabled = &streamed
	for name, limit := range map[string]int64{"the route's": 0, "the client's": window} {
		t.Run(name, func(t *testing.T) {
			record := h.serve(t, looperAdapters["sessions"](h.router), escalationRequest("Compare them.", limit, true))
			require.Equal(t, http.StatusOK, record.Response.Status, "body: %s", record.Response.Body)
			last := record.Calls[len(record.Calls)-1]
			require.Equal(t, "model-b", last.Model)
			sent := sentOutputLimit(t, unmarshalReasoningRequest(t, last.Body))
			require.Less(t, sent, int64(window*0.97))
			require.Greater(t, sent, int64(window/2))
			warnings := record.Response.Header["x-vsr-warnings"]
			require.Equal(t, limit > 0, strings.Contains(warnings, fittedOutputLimitReason), warnings)
		})
	}
}

// The client's own limit goes to the decision's first model that holds it
// beside the prompt. When none does, the decision's choice serves the request
// with what it holds, since a move would write the prompt to another cache. Only
// a model without room for an answer gives way then, to the one with the most.
func TestWhoServesAClientsOutputLimit(t *testing.T) {
	for name, tc := range map[string]struct {
		tokens, limit int
		windows       map[string]int
		served        string
		least, most   int64
	}{
		"the choice holds it":                    {1_000, 100_000, map[string]int{"chat-a": 131_072, "claude-a": 200_000, "chat-b": 1_000_000}, "chat-a", 100_000, 100_000},
		"another model holds it":                 {60_000, 100_000, map[string]int{"chat-a": 131_072, "claude-a": 135_000, "chat-b": 1_000_000}, "chat-b", 100_000, 100_000},
		"no model holds it":                      {60_000, 100_000, map[string]int{"chat-a": 131_072, "claude-a": 135_000, "chat-b": 140_000}, "chat-a", 52_000, 53_100},
		"no model holds it, nor the choice much": {170_000, 190_000, map[string]int{"chat-a": 131_072, "claude-a": 200_000, "chat-b": 240_000}, "chat-b", ampleOutputTokens, ampleOutputTokens},
	} {
		t.Run(name, func(t *testing.T) {
			core, logs := observer.New(zapcore.InfoLevel)
			t.Cleanup(zap.ReplaceGlobals(zap.New(core)))
			agent := newLoopAgent(t, llmprotocol.OpenAIChatV1, withLoopModels("chat-a", "claude-a", "chat-b"), withWindows(t, tc.windows))
			agent.maxTokens = tc.limit
			served := agent.instruct(t, "WORK through this. "+promptOfTokens(t, tc.tokens))
			require.Equal(t, http.StatusOK, served.status, string(served.body))
			require.Equal(t, []string{tc.served}, served.called)
			sent := sentOutputLimit(t, served.bodies[0])
			require.GreaterOrEqual(t, sent, tc.least)
			require.LessOrEqual(t, sent, tc.most)
			fitted := logs.FilterMessage("output_limit_fitted").All()
			if sent == int64(tc.limit) {
				require.NotContains(t, served.header.Get("x-vsr-warnings"), fittedOutputLimitReason)
				require.Empty(t, fitted)
			} else {
				require.Contains(t, served.header.Get("x-vsr-warnings"), fittedWarning("max_completion_tokens"))
				require.Len(t, fitted, 1, "only the request that was sent")
				require.Equal(t, tc.served, fitted[0].ContextMap()["model"])
			}
			require.Equal(t, []string{tc.served}, agent.toolTurn(t, "package a").called, "and its loop stays there")
		})
	}
}

// A fallback asks a candidate that holds the client's whole limit first, and one
// that has to lower it rather than none.
func TestAFallbackPrefersAModelThatHoldsTheLimit(t *testing.T) {
	for name, tc := range map[string]struct {
		models []string
		called []string
		whole  bool
	}{
		"one holds it": {[]string{"claude-a", "chat-a", "chat-b"}, []string{"claude-a", "chat-b"}, true},
		"none does":    {[]string{"claude-a", "chat-a"}, []string{"claude-a", "chat-a"}, false},
	} {
		t.Run(name, func(t *testing.T) {
			agent := newLoopAgent(t, llmprotocol.OpenAIChatV1, withLoopModels(tc.models...), withFallback(t),
				withWindows(t, map[string]int{"claude-a": 1_000_000, "chat-a": 131_072, "chat-b": 1_000_000}))
			agent.maxTokens = 100_000
			agent.fails("claude-a", nil, "", http.StatusInternalServerError)
			served := agent.instruct(t, "WORK through this. "+promptOfTokens(t, 60_000))
			require.Equal(t, http.StatusOK, served.status, string(served.body))
			require.Equal(t, tc.called, served.called)
			require.Equal(t, tc.whole, sentOutputLimit(t, served.bodies[1]) == 100_000)
		})
	}
}

// A count with the proxy tokenizer may be low by its band, and so may the
// estimate of a picture. A lowered limit leaves room for that while it is still
// ample. Where the count leaves less than the room for an answer, a limit comes
// down to that room if even the lowest true count leaves it none, and stays if
// not: the backend decides.
func TestALoweredLimitLeavesRoomForWhatACountMissed(t *testing.T) {
	const window = 500_000
	router := &OpenAIRouter{Config: &config.RouterConfig{}}
	for _, tc := range []struct {
		kind         contextCountKind
		count, media int
		limit, sent  int64
	}{
		{contextCountExact, 200_000, 0, window, 285_000},
		{contextCountProxy, 200_000, 0, window, 240_000},
		{contextCountExact, 150_000, 50_000, window, 240_000},
		{contextCountProxy, 370_000, 0, window, ampleOutputTokens},
		{contextCountProxy, 460_000, 0, window, 25_000},
		{contextCountProxy, 200_000, 0, 285_000, 285_000},
		{contextCountProxy, 482_000, 0, window, minAnswerTokens},
		{contextCountExact, 482_000, 0, 64_000, minAnswerTokens},
		{contextCountProxy, 482_000, 0, 64_000, 64_000},
		{contextCountExact, 100_000, 400_000, 64_000, 64_000},
	} {
		request := &llmprotocol.Request{Sampling: llmprotocol.Sampling{MaxOutputTokens: &tc.limit}}
		lowered := router.fitCountedOutputLimit(request, llmprotocol.OpenAIChatV1, window, tc.count, tc.media, tc.kind)
		require.Equal(t, tc.sent, *request.Sampling.MaxOutputTokens, "%s count of %d and %d of media, limit %d", tc.kind, tc.count, tc.media, tc.limit)
		require.Equal(t, tc.sent != tc.limit, lowered)
	}
}

// The room for an answer is no more than the limit, and an eighth of a small
// window. A request without a limit leaves it to the backend.
func TestAnswerRoom(t *testing.T) {
	require.Equal(t, minAnswerTokens, answerRoom(128_000, 1_000_000))
	require.Equal(t, 16, answerRoom(16, 1_000_000))
	require.Equal(t, 1_024, answerRoom(128_000, 8_192))
	require.Zero(t, answerRoom(0, 1_000_000))
}
