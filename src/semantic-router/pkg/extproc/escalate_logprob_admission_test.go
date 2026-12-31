package extproc

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math/rand"
	"net/http"
	"sort"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/tokencount"
)

// escalationMethods are the answer checks of a Chat escalation, and the
// top_logprobs each asks a candidate for: none for self_verify, the control,
// which reads no logprobs. The scripted backend has no rating to give it, so
// its runs fail once they have made their calls.
var escalationMethods = map[string]int{
	config.ConfidenceMethodAverageLogprob: 1,
	config.ConfidenceMethodMargin:         2,
	config.ConfidenceMethodHybrid:         2,
	config.ConfidenceMethodSelfVerify:     0,
}

// narrowWindow holds escalationPrompt beside an output limit of up to about
// 1,500 tokens.
const narrowWindow = 2000

// crampedWindow holds a prompt of count tokens, and too little beside it for an
// answer.
func crampedWindow(count int) int { return count + count/15 }

// escalationPrompt is a prompt of about 400 tokens, and its exact count. The
// routing estimate takes its short words for fewer.
func escalationPrompt(t *testing.T) (string, int) {
	t.Helper()
	encoding, err := tokencount.Builtin(tokencount.O200kBase)
	require.NoError(t, err)
	prompt := "Review" + strings.Repeat(" a", 400)
	return prompt, countPromptTokens(encoding, testNeutralRequest("model", prompt))
}

// newEscalationHarness serves models, in order, by algorithm.
func newEscalationHarness(t *testing.T, algorithm string, models ...string) *looperHarness {
	t.Helper()
	return newLooperHarness(t, looperFixture{name: "escalation", decision: fmt.Sprintf(`
      modelRefs: [{model: %s}]
      algorithm: %s`, strings.Join(models, "}, {model: "), algorithm)})
}

// escalateBy accepts an answer whose confidence by method is at least 0.6. The
// scripted model-a is below it by every method, and model-b above it by
// avg_logprob and hybrid.
func escalateBy(method string) string {
	return fmt.Sprintf("{type: escalate, escalate: {accept: {confidence: {method: %s, gte: 0.6}}}}", method)
}

// setWindows gives each model its context window, 0 for an unknown one, and a
// tokenizer whose count is exact.
func (h *looperHarness) setWindows(windows map[string]int) {
	for model, window := range windows {
		params := h.router.Config.ModelConfig[model]
		params.ContextWindowSize, params.Tokenizer = window, tokencount.O200kBase
		h.router.Config.ModelConfig[model] = params
	}
}

// escalationCall is a backend call that carries the client's prompt.
type escalationCall struct {
	Model       string
	Limit       int64 // 0 when the call has none
	Logprobs    bool
	TopLogprobs int
}

// escalationCalls are the record's candidate calls, by model, without the
// prompts self_verify writes.
func escalationCalls(t *testing.T, record looperRecord, prompt string) []escalationCall {
	t.Helper()
	calls := []escalationCall{}
	for _, call := range record.Calls {
		var body struct {
			MaxTokens           int64 `json:"max_tokens"`
			MaxCompletionTokens int64 `json:"max_completion_tokens"`
			Logprobs            bool  `json:"logprobs"`
			TopLogprobs         int   `json:"top_logprobs"`
			Messages            []struct {
				Content string `json:"content"`
			} `json:"messages"`
		}
		require.NoError(t, json.Unmarshal(call.Body, &body))
		if len(body.Messages) == 1 && body.Messages[0].Content == prompt {
			calls = append(calls, escalationCall{call.Model, max(body.MaxTokens, body.MaxCompletionTokens), body.Logprobs, body.TopLogprobs})
		}
	}
	sort.Slice(calls, func(i, j int) bool { return calls[i].Model < calls[j].Model })
	return calls
}

func escalationRequest(prompt string, limit int64, stream bool) string {
	limited := ""
	if limit > 0 {
		limited = fmt.Sprintf(`,"max_tokens":%d`, limit)
	}
	return fmt.Sprintf(`{"model":"vllm-sr/auto","stream":%t%s,"messages":[{"role":"user","content":%q}]}`, stream, limited, prompt)
}

func requireContextOverflow(t *testing.T, record looperRecord) {
	t.Helper()
	require.Equal(t, http.StatusBadRequest, record.Response.Status, "body: %s", record.Response.Body)
	require.Empty(t, record.Calls, "a refused request must not reach a backend")
	var body struct {
		Error struct {
			Code string `json:"code"`
			Type string `json:"type"`
		} `json:"error"`
	}
	require.NoError(t, json.Unmarshal(record.Response.Body, &body))
	require.Equal(t, "context_length_exceeded", body.Error.Code)
	require.Equal(t, "invalid_request_error", body.Error.Type)
}

// A candidate of an escalation is held to its window as the model of a static
// decision is, whether or not the answer check reads its logprobs: one whose
// window has no room for an answer is not called, and an output limit the
// window cannot hold beside the input comes down (#9197). Every call that a
// confidence reads still asks for its logprobs.
func TestEscalationHoldsEachCandidateToItsWindow(t *testing.T) {
	prompt, count := escalationPrompt(t)
	const tooLarge = narrowWindow - 100
	filling := int64(narrowWindow - count) // to the token, past the window's margin
	cramped := crampedWindow(count)
	cases := []struct {
		name    string
		windows map[string]int
		limit   int64
		called  []string // none: the client's request is refused
		lowered []string
	}{
		{"every window is too small", map[string]int{"model-a": cramped, "model-b": cramped + 1}, tooLarge, nil, nil},
		{"a later window holds the request", map[string]int{"model-a": cramped, "model-b": 32000}, tooLarge, []string{"model-b"}, nil},
		{"the first window holds a much lower limit", map[string]int{"model-a": narrowWindow, "model-b": 32000}, tooLarge, []string{"model-a", "model-b"}, []string{"model-a"}},
		{"the first window holds a lower limit", map[string]int{"model-a": narrowWindow, "model-b": 32000}, filling, []string{"model-a", "model-b"}, []string{"model-a"}},
		{"both windows hold a lower limit", map[string]int{"model-a": narrowWindow, "model-b": narrowWindow + 5}, filling, []string{"model-a", "model-b"}, []string{"model-a", "model-b"}},
		{"both windows hold the request", map[string]int{"model-a": 32000, "model-b": 32000}, tooLarge, []string{"model-a", "model-b"}, nil},
		{"no output limit", map[string]int{"model-a": narrowWindow, "model-b": narrowWindow}, 0, []string{"model-a", "model-b"}, nil},
		{"unknown windows", map[string]int{"model-a": 0, "model-b": 0}, tooLarge, []string{"model-a", "model-b"}, nil},
		{"only the later window is unknown", map[string]int{"model-a": cramped, "model-b": 0}, tooLarge, []string{"model-b"}, nil},
	}
	static := map[string]*looperHarness{}
	for _, model := range []string{"model-a", "model-b"} {
		static[model] = newEscalationHarness(t, "{type: static}", model)
	}
	for method, topLogprobs := range escalationMethods {
		harness := newEscalationHarness(t, escalateBy(method), "model-a", "model-b")
		for _, tt := range cases {
			for adapter, engine := range looperAdapters {
				for _, stream := range []bool{false, true} {
					t.Run(fmt.Sprintf("%s/%s/%s/stream=%t", method, tt.name, adapter, stream), func(t *testing.T) {
						request := escalationRequest(prompt, tt.limit, stream)
						want := []escalationCall{}
						for _, model := range []string{"model-a", "model-b"} {
							static[model].setWindows(tt.windows)
							alone := static[model].serve(t, engine(static[model].router), request)
							for _, call := range escalationCalls(t, alone, prompt) {
								call.Logprobs, call.TopLogprobs = topLogprobs > 0, topLogprobs
								want = append(want, call)
							}
						}

						harness.setWindows(tt.windows)
						record := harness.serve(t, engine(harness.router), request)
						calls := escalationCalls(t, record, prompt)
						require.Equal(t, want, calls, "the calls a static decision for each model makes")
						if len(tt.called) == 0 {
							requireContextOverflow(t, record)
							return
						}
						if topLogprobs > 0 {
							require.Equal(t, http.StatusOK, record.Response.Status, "body: %s", record.Response.Body)
							require.Equal(t, "model-b", record.Response.Header["x-vsr-selected-model"])
						}
						called, lowered := []string{}, []string(nil)
						for _, call := range calls {
							called = append(called, call.Model)
							if call.Limit != tt.limit {
								lowered = append(lowered, call.Model)
								require.Positive(t, call.Limit)
								require.Less(t, call.Limit, tt.limit)
								require.LessOrEqual(t, int(call.Limit)+count, tt.windows[call.Model])
							}
						}
						require.Equal(t, tt.called, called)
						require.Equal(t, tt.lowered, lowered)
					})
				}
			}
		}
	}
}

// An answer the check accepts ends the escalation, whose later candidates are
// not called, also when its output limit came down.
func TestEscalationStopsAtAnAcceptedAnswerOfALoweredLimit(t *testing.T) {
	prompt, count := escalationPrompt(t)
	limit := int64(narrowWindow - count)
	for _, method := range []string{config.ConfidenceMethodAverageLogprob, config.ConfidenceMethodHybrid} {
		harness := newEscalationHarness(t, escalateBy(method), "model-b", "model-a")
		harness.setWindows(map[string]int{"model-a": 32000, "model-b": narrowWindow})
		for adapter, engine := range looperAdapters {
			t.Run(method+"/"+adapter, func(t *testing.T) {
				record := harness.serve(t, engine(harness.router), escalationRequest(prompt, limit, false))
				require.Equal(t, http.StatusOK, record.Response.Status, "body: %s", record.Response.Body)
				calls := escalationCalls(t, record, prompt)
				require.Len(t, calls, 1)
				require.Equal(t, "model-b", calls[0].Model)
				require.Positive(t, calls[0].Limit)
				require.Less(t, calls[0].Limit, limit)
				require.True(t, calls[0].Logprobs)
			})
		}
	}
}

// An escalation of one candidate has no answer to check: it is dispatched as a
// static decision is.
func TestEscalationOfOneCandidateIsHeldToItsWindow(t *testing.T) {
	prompt, count := escalationPrompt(t)
	limit := int64(narrowWindow - count)
	harness := newEscalationHarness(t, escalateBy(config.ConfidenceMethodAverageLogprob), "model-a")
	for adapter, engine := range looperAdapters {
		t.Run(adapter, func(t *testing.T) {
			harness.setWindows(map[string]int{"model-a": crampedWindow(count)})
			requireContextOverflow(t, harness.serve(t, engine(harness.router), escalationRequest(prompt, limit, false)))

			harness.setWindows(map[string]int{"model-a": narrowWindow})
			record := harness.serve(t, engine(harness.router), escalationRequest(prompt, limit, false))
			require.Equal(t, http.StatusOK, record.Response.Status, "body: %s", record.Response.Body)
			require.Contains(t, record.Response.Header["x-vsr-warnings"], fittedWarning("max_tokens"))
			calls := escalationCalls(t, record, prompt)
			require.Len(t, calls, 1)
			require.Positive(t, calls[0].Limit)
			require.Less(t, calls[0].Limit, limit)
			require.False(t, calls[0].Logprobs)
		})
	}
}

// The refusal of every candidate reaches a client in its own protocol.
func TestEscalationOverflowAnswersEachClientProtocol(t *testing.T) {
	prompt, count := escalationPrompt(t)
	window := crampedWindow(count)
	harness := newEscalationHarness(t, escalateBy(config.ConfidenceMethodAverageLogprob), "model-a", "model-b")
	harness.setWindows(map[string]int{"model-a": window, "model-b": window})
	for path, request := range map[string]string{
		"/v1/responses": fmt.Sprintf(`{"model":"vllm-sr/auto","max_output_tokens":1900,"input":%q}`, prompt),
		"/v1/messages":  fmt.Sprintf(`{"model":"vllm-sr/auto","max_tokens":1900,"messages":[{"role":"user","content":%q}]}`, prompt),
	} {
		for adapter, engine := range looperAdapters {
			t.Run(path+"/"+adapter, func(t *testing.T) {
				harness.path = path
				record := harness.serve(t, engine(harness.router), request)
				require.Equal(t, http.StatusBadRequest, record.Response.Status, "body: %s", record.Response.Body)
				require.Contains(t, string(record.Response.Body), "invalid_request_error")
				require.Contains(t, string(record.Response.Body), fmt.Sprintf("%d-token context window", window))
				require.Empty(t, record.Calls)
			})
		}
	}
}

// newFailingEscalation escalates from first to second. model-a answers with
// fail, and model-b's window cannot hold the request.
func newFailingEscalation(t *testing.T, method, first, second string, fail http.HandlerFunc) *looperHarness {
	t.Helper()
	harness := newLooperHarness(t, looperFixture{name: "escalation", failing: []string{"model-a"}, failWith: fail, decision: fmt.Sprintf(`
      modelRefs: [{model: %s}, {model: %s}]
      algorithm: %s`, first, second, escalateBy(method))})
	_, count := escalationPrompt(t)
	harness.setWindows(map[string]int{"model-a": 32000, "model-b": crampedWindow(count)})
	return harness
}

// requireOwnFailure asserts that a run whose model-a failed and whose model-b
// cannot hold the request answers one of statuses, and not with a refusal for
// the request's size.
func requireOwnFailure(t *testing.T, record looperRecord, statuses ...int) {
	t.Helper()
	require.Contains(t, statuses, record.Response.Status, "body: %s", record.Response.Body)
	require.NotContains(t, string(record.Response.Body), "context_length_exceeded")
	require.NotEmpty(t, record.Calls)
	for _, call := range record.Calls {
		require.Equal(t, "model-a", call.Model, "model-b's window cannot hold the request")
	}
}

// Only the refusal of every candidate is the client's to act on: a run in
// which a backend failed, in any way and before or after another candidate is
// refused, answers with that failure. The last candidate's own 429 or 5xx
// reaches the client, and any other failure is a 500. A model-a that is listed
// first is also the last one if model-b was left out before the run.
func TestEscalationOverflowDoesNotHideABackendFailure(t *testing.T) {
	prompt, _ := escalationPrompt(t)
	request := escalationRequest(prompt, narrowWindow-100, false)
	answer := func(status int, body string) http.HandlerFunc {
		return func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(status)
			_, _ = w.Write([]byte(body))
		}
	}
	const failed = `{"error":{"message":"scripted","type":"scripted"}}`
	failures := map[string]struct {
		fail     http.HandlerFunc
		whenLast int
	}{
		"500":       {answer(http.StatusInternalServerError, failed), http.StatusInternalServerError},
		"503":       {answer(http.StatusServiceUnavailable, failed), http.StatusServiceUnavailable},
		"429":       {answer(http.StatusTooManyRequests, failed), http.StatusTooManyRequests},
		"400":       {answer(http.StatusBadRequest, failed), http.StatusInternalServerError},
		"401":       {answer(http.StatusUnauthorized, failed), http.StatusInternalServerError},
		"malformed": {answer(http.StatusOK, `{"choices": [not json`), http.StatusInternalServerError},
		"empty":     {answer(http.StatusOK, ""), http.StatusInternalServerError},
		"dropped":   {func(http.ResponseWriter, *http.Request) { panic(http.ErrAbortHandler) }, http.StatusServiceUnavailable},
	}
	for method := range escalationMethods {
		for name, failure := range failures {
			last := newFailingEscalation(t, method, "model-b", "model-a", failure.fail)
			first := newFailingEscalation(t, method, "model-a", "model-b", failure.fail)
			for adapter, engine := range looperAdapters {
				t.Run(method+"/"+name+"/"+adapter, func(t *testing.T) {
					requireOwnFailure(t, last.serve(t, engine(last.router), request), failure.whenLast)
					requireOwnFailure(t, first.serve(t, engine(first.router), request), http.StatusInternalServerError, failure.whenLast)
				})
			}
		}
	}
}

// A candidate that does not answer in time is a failure of its own, too.
func TestEscalationOverflowDoesNotHideATimeout(t *testing.T) {
	prompt, _ := escalationPrompt(t)
	for _, method := range []string{config.ConfidenceMethodAverageLogprob, config.ConfidenceMethodSelfVerify} {
		for first, statuses := range map[string][]int{
			"model-a": {http.StatusInternalServerError, http.StatusGatewayTimeout}, "model-b": {http.StatusGatewayTimeout},
		} {
			t.Run(method+"/"+first+" first", func(t *testing.T) {
				t.Parallel()
				second := map[string]string{"model-a": "model-b", "model-b": "model-a"}[first]
				harness := newFailingEscalation(t, method, first, second, func(_ http.ResponseWriter, r *http.Request) { <-r.Context().Done() })
				harness.router.Config.Looper.TimeoutSeconds = 1
				record := harness.serve(t, looperAdapters["sessions"](harness.router), escalationRequest(prompt, narrowWindow-100, false))
				requireOwnFailure(t, record, statuses...)
			})
		}
	}
}

// An answer below the threshold is an answer: beside a refused candidate it is
// served, or fails the run as on_error says, and never reads as a refusal.
func TestEscalationOverflowDoesNotHideAnUnsureAnswer(t *testing.T) {
	prompt, count := escalationPrompt(t)
	for onError, status := range map[string]int{
		config.EscalateOnErrorLastAttempt: http.StatusOK, config.EscalateOnErrorFail: http.StatusInternalServerError,
	} {
		for _, method := range []string{config.ConfidenceMethodAverageLogprob, config.ConfidenceMethodMargin, config.ConfidenceMethodHybrid} {
			for _, order := range [][]string{{"model-a", "model-b"}, {"model-b", "model-a"}} {
				harness := newEscalationHarness(t, strings.Replace(escalateBy(method), "{", "{on_error: "+onError+", ", 1), order...)
				harness.setWindows(map[string]int{"model-a": 32000, "model-b": crampedWindow(count)})
				for adapter, engine := range looperAdapters {
					t.Run(fmt.Sprintf("%s/%s/%s first/%s", onError, method, order[0], adapter), func(t *testing.T) {
						record := harness.serve(t, engine(harness.router), escalationRequest(prompt, narrowWindow-100, false))
						require.Equal(t, status, record.Response.Status, "body: %s", record.Response.Body)
						require.NotContains(t, string(record.Response.Body), "context_length_exceeded")
						calls := escalationCalls(t, record, prompt)
						require.Len(t, calls, 1)
						require.Equal(t, "model-a", calls[0].Model)
						require.True(t, calls[0].Logprobs)
					})
				}
			}
		}
	}
}

// Each candidate has a window of its own, so the refusals of some do not
// answer a run whose call budget ended it before it tried the others.
func TestEscalationOverflowNeedsEveryCandidateTried(t *testing.T) {
	prompt, count := escalationPrompt(t)
	for method := range escalationMethods {
		for maxCalls, every := range map[int]bool{1: false, 2: true} {
			algorithm := strings.Replace(escalateBy(method), "{", fmt.Sprintf("{budget: {deadline: 30s, max_calls: %d}, ", maxCalls), 1)
			harness := newEscalationHarness(t, algorithm, "model-a", "model-b")
			harness.setWindows(map[string]int{"model-a": crampedWindow(count), "model-b": crampedWindow(count)})
			for adapter, engine := range looperAdapters {
				t.Run(fmt.Sprintf("%s/max_calls=%d/%s", method, maxCalls, adapter), func(t *testing.T) {
					record := harness.serve(t, engine(harness.router), escalationRequest(prompt, narrowWindow-100, false))
					if every {
						requireContextOverflow(t, record)
						return
					}
					require.Equal(t, http.StatusInternalServerError, record.Response.Status, "body: %s", record.Response.Body)
					require.NotContains(t, string(record.Response.Body), "context_length_exceeded")
					require.Empty(t, record.Calls)
				})
			}
		}
	}
}

// Only the Router's own answer check asks for logprobs: a client's request for
// them is refused, for an escalation by logprobs too.
func TestEscalationRefusesTheClientsLogprobs(t *testing.T) {
	harness := newEscalationHarness(t, escalateBy(config.ConfidenceMethodAverageLogprob), "model-a", "model-b")
	for adapter, engine := range looperAdapters {
		t.Run(adapter, func(t *testing.T) {
			record := harness.serve(t, engine(harness.router),
				`{"model":"vllm-sr/auto","logprobs":true,"top_logprobs":1,"messages":[{"role":"user","content":"hi"}]}`)
			require.Equal(t, http.StatusBadRequest, record.Response.Status)
			require.Contains(t, string(record.Response.Body), "unsupported_logprobs")
			require.Empty(t, record.Calls)
		})
	}
}

// Over random windows, prompts and output limits, most of them around a
// window's edge, an escalation calls the candidates a static decision for each
// would call, with the same limits, until it accepts an answer.
func TestEscalationMatchesStaticDispatchOnRandomRequests(t *testing.T) {
	const (
		seed  = 10236
		cases = 100
	)
	models := []string{"model-a", "model-b", "model-c"}
	static, escalations := map[string]*looperHarness{}, map[string]*looperHarness{}
	for _, model := range models {
		static[model] = newEscalationHarness(t, "{type: static}", model)
	}
	for _, method := range []string{config.ConfidenceMethodAverageLogprob, config.ConfidenceMethodMargin, config.ConfidenceMethodHybrid} {
		escalations[method] = newEscalationHarness(t, escalateBy(method), models...)
	}
	engine := looperAdapters["sessions"]
	rng := rand.New(rand.NewSource(seed))
	for i := range cases {
		windows := map[string]int{}
		for _, model := range models {
			windows[model] = 1200 + rng.Intn(2000)
			if rng.Intn(8) == 0 {
				windows[model] = 0
			}
		}
		words := 1 + rng.Intn(1000)
		limit := int64(1 + rng.Intn(3000))
		if edge := windows[models[rng.Intn(3)]] - words; edge > 200 && rng.Intn(4) > 0 {
			limit = int64(edge - rng.Intn(200))
		}
		prompt := windowPrompt("Review", words)
		request := escalationRequest(prompt, limit, rng.Intn(3) == 0)
		alone := map[string][]escalationCall{}
		for _, model := range models {
			static[model].setWindows(windows)
			alone[model] = escalationCalls(t, static[model].serve(t, engine(static[model].router), request), prompt)
		}
		for method, harness := range escalations {
			at := fmt.Sprintf("seed %d, case %d: %s, windows %v, %d words, limit %d", seed, i, method, windows, words, limit)
			want := []escalationCall{}
			for _, model := range models {
				for _, call := range alone[model] {
					call.Logprobs, call.TopLogprobs = true, escalationMethods[method]
					want = append(want, call)
				}
				// The scripted margin is the same, and too low, for every model.
				if len(alone[model]) > 0 && model != "model-a" && method != config.ConfidenceMethodMargin {
					break
				}
			}
			harness.setWindows(windows)
			record := harness.serve(t, engine(harness.router), request)
			require.Equal(t, want, escalationCalls(t, record, prompt), at)
			if len(want) == 0 {
				requireContextOverflow(t, record)
				continue
			}
			require.Equal(t, http.StatusOK, record.Response.Status, at)
			require.Equal(t, want[len(want)-1].Model, record.Response.Header["x-vsr-selected-model"], at)
		}
	}
}

// admissionFixture admits Chat bodies toward a model with an exact tokenizer.
type admissionFixture struct {
	router *OpenAIRouter
	model  string
}

func newAdmissionFixture(t testing.TB) *admissionFixture {
	t.Helper()
	router, model := routingTestRouterForFormat(llmprotocol.OpenAIChatV1)
	return &admissionFixture{router: router, model: model}
}

// admit runs the final admission of body in window, on a hop whose answer
// check asked for topLogprobs, or on an ordinary request for 0.
func (f *admissionFixture) admit(body []byte, window, topLogprobs int) ([]byte, dispatchAdmission, *RequestContext, error) {
	params := f.router.Config.ModelConfig[f.model]
	params.ContextWindowSize, params.Tokenizer = window, tokencount.O200kBase
	f.router.Config.ModelConfig[f.model] = params
	ctx := routingTestContext(llmprotocol.OpenAIChatV1, testNeutralRequest(f.model, "hello"))
	if topLogprobs > 0 {
		ctx.LooperRequest, ctx.LooperLogprobs = true, &looperLogprobOptions{Logprobs: true, TopLogprobs: topLogprobs}
	}
	dispatch := &providerDispatch{logicalModel: f.model, targetFormat: llmprotocol.OpenAIChatV1}
	admitted, admission, err := f.router.admitProviderBody(body, ctx.SemanticRequest, dispatch, ctx)
	return admitted, admission, ctx, err
}

func withEvidence(t testing.TB, body []byte, topLogprobs int) []byte {
	t.Helper()
	encoded, err := encodeLooperEvidence(body, llmprotocol.OpenAIChatV1, &RequestContext{
		LooperRequest: true, SourceFormat: llmprotocol.OpenAIChatV1,
		LooperLogprobs: &looperLogprobOptions{Logprobs: true, TopLogprobs: topLogprobs},
	})
	require.NoError(t, err)
	return encoded
}

func admissionBody(prompt, field string, limit int, extra string) []byte {
	limited := ""
	if limit > 0 {
		limited = fmt.Sprintf(`,%q:%d`, field, limit)
	}
	return []byte(fmt.Sprintf(`{"model":"provider-model"%s%s,"messages":[{"role":"user","content":%q}]}`, limited, extra, prompt))
}

// The limit at which admission starts to lower one, and the window at which it
// starts to refuse the prompt, are the same to the token with the answer
// check's fields in the body.
func TestLooperEvidenceKeepsTheExactWindowBoundary(t *testing.T) {
	f := newAdmissionFixture(t)
	const window = narrowWindow
	margin := f.router.Config.ContextWindow.EffectiveMargin()
	prompt, count := escalationPrompt(t)
	ceiling := int(f.router.outputCeiling(window))
	for name, topLogprobs := range map[string]int{"without evidence": 0, "with evidence": 2} {
		t.Run(name, func(t *testing.T) {
			sent := func(window, limit int) (int, bool) {
				body := admissionBody(prompt, "max_tokens", limit, "")
				if topLogprobs > 0 {
					body = withEvidence(t, body, topLogprobs)
				}
				admitted, _, _, err := f.admit(body, window, topLogprobs)
				if err != nil {
					require.True(t, isFinalContextOverflow(err), "%v", err)
					return 0, false
				}
				var fields struct {
					MaxTokens int `json:"max_tokens"`
				}
				require.NoError(t, json.Unmarshal(admitted, &fields))
				return fields.MaxTokens, true
			}
			lowered := sort.Search(window, func(limit int) bool {
				got, ok := sent(window, max(limit, 1))
				return !ok || got != max(limit, 1)
			})
			require.Equal(t, ceiling-count+1, lowered, "the first limit admission lowers")
			for _, limit := range []int{lowered, window, 2 * window} {
				got, ok := sent(window, limit)
				require.True(t, ok)
				require.Equal(t, ceiling-count, got)
			}
			taken := sort.Search(window, func(narrower int) bool {
				_, ok := sent(max(narrower, 1), window)
				return ok
			})
			withoutAnswer := func(narrower int) float64 { return float64(narrower-narrower/8) * (1 + margin) }
			require.Less(t, float64(count), withoutAnswer(taken), "the first window admission takes")
			require.GreaterOrEqual(t, float64(count), withoutAnswer(taken-1), "the last window it refuses")
		})
	}
}

// Admission decides a hop's body, with the fields of the answer check, as it
// decides the same body without them: it refuses the same ones, lowers the
// same limits, reports the same, and changes nothing else in the body.
func TestLooperEvidenceDoesNotChangeAdmission(t *testing.T) {
	f := newAdmissionFixture(t)
	const cases = 2000
	extras := []string{
		"", `,"stream":true`, `,"temperature":0.2,"stop":["\"logprobs\":"]`,
		`,"tools":[{"type":"function","function":{"name":"logprobs","description":"top_logprobs","parameters":{"type":"object","properties":{"logprobs":{"type":"boolean"},"top_logprobs":{"type":"integer"}}}}}]`,
	}
	outcomes := map[string]int{}
	for _, seed := range []int64{9197, 10236, 20261227} {
		rng := rand.New(rand.NewSource(seed))
		for i := range cases {
			words, window := rng.Intn(600), 1100+rng.Intn(1500)
			switch rng.Intn(20) {
			case 0:
				window = 0
			case 1, 2, 3, 4: // no room for an answer
				window = max(1, words+words/20)
			}
			limit := 1 + rng.Intn(3000)
			switch pick := rng.Intn(10); {
			case pick == 0:
				limit = 0
			case pick < 8 && window > words+200: // around the window's edge and its margin
				limit = window - words - rng.Intn(200)
			}
			prompt := windowPrompt([]string{"Review", `Set "logprobs": true, "top_logprobs": 2`}[rng.Intn(2)], words)
			body := admissionBody(prompt, []string{"max_tokens", "max_completion_tokens"}[rng.Intn(2)], limit, extras[rng.Intn(len(extras))])
			topLogprobs := 1 + rng.Intn(2)
			hop := withEvidence(t, body, topLogprobs)
			original := bytes.Clone(hop)
			at := fmt.Sprintf("seed %d, case %d: window %d, %d words, limit %d", seed, i, window, words, limit)

			want, wantAdmission, plainCtx, wantErr := f.admit(body, window, 0)
			got, gotAdmission, hopCtx, gotErr := f.admit(hop, window, topLogprobs)

			require.Equal(t, original, hop, at)
			require.Equal(t, wantAdmission, gotAdmission, at)
			require.Equal(t, plainCtx.ProtocolDiagnostics, hopCtx.ProtocolDiagnostics, at)
			if wantErr != nil {
				require.EqualError(t, gotErr, wantErr.Error(), at)
				require.True(t, isFinalContextOverflow(gotErr), at)
				require.Nil(t, got, at)
				outcomes["refused"]++
				continue
			}
			require.NoError(t, gotErr, at)
			require.JSONEq(t, string(withEvidence(t, want, topLogprobs)), string(got), at)
			if len(hopCtx.ProtocolDiagnostics) > 0 {
				outcomes["lowered"]++
				continue
			}
			require.Equal(t, original, got, at)
			outcomes["unchanged"]++
		}
	}
	for _, outcome := range []string{"refused", "lowered", "unchanged"} {
		require.Greater(t, outcomes[outcome], cases/10, "the cases must cover every outcome: %v", outcomes)
	}
}

// BenchmarkFinalAdmission is the final admission of a small, a medium and a
// large body, with and without the fields of the answer check, and the cost of
// reading past those fields alone.
func BenchmarkFinalAdmission(b *testing.B) {
	f := newAdmissionFixture(b)
	for _, words := range []int{100, 5000, 100000} {
		body := admissionBody(windowPrompt("Review", words), "max_tokens", 1000, "")
		hop := withEvidence(b, body, 2)
		run := func(name string, call func() error) {
			b.Run(fmt.Sprintf("words=%d/%s", words, name), func(b *testing.B) {
				b.SetBytes(int64(len(hop)))
				b.ReportAllocs()
				for b.Loop() {
					if err := call(); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
		admit := func(body []byte, topLogprobs int) func() error {
			return func() error {
				_, _, _, err := f.admit(body, 200000, topLogprobs)
				return err
			}
		}
		run("plain", admit(body, 0))
		run("evidence", admit(hop, 2))
		ctx := &RequestContext{LooperLogprobs: &looperLogprobOptions{Logprobs: true, TopLogprobs: 2}}
		run("fields only", func() error {
			_, err := withoutLooperEvidence(hop, ctx)
			return err
		})
	}
}
