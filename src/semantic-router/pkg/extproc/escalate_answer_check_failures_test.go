package extproc

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
)

// scriptedAnswerCheck is a decision model whose answer_check reply is chosen
// per candidate answer by the test.
type scriptedAnswerCheck struct {
	reply func(ctx context.Context, answer string) (modelservice.Answer, error)
	asked atomic.Int64
}

func (d *scriptedAnswerCheck) Card(context.Context, string) (modelservice.ModelCard, error) {
	return modelservice.ModelCard{Surfaces: []string{"decisions"}, Presets: []string{"answer_check", "refusal"}}, nil
}

func (d *scriptedAnswerCheck) Decide(ctx context.Context, _ string, request modelservice.Request) (modelservice.Response, error) {
	d.asked.Add(1)
	answer := request.Parts["answer"]
	if answer == "" {
		answer = request.State
	}
	reply, err := d.reply(ctx, answer)
	if err != nil {
		return modelservice.Response{}, err
	}
	answers := map[string]modelservice.Answer{}
	for _, question := range request.Questions {
		answers[question.ID] = reply
	}
	return modelservice.Response{Answers: answers}, nil
}

// runAnswerCheckEscalation sends one request through a small-then-large
// escalation accepted by answer_check at gte 0.7, with the given on_error and
// check timeout, and reports the response status, the served model and how
// many candidates were called.
func runAnswerCheckEscalation(t *testing.T, decider *scriptedAnswerCheck, onError string, timeoutMs int) (int32, string, int64) {
	t.Helper()
	var candidateCalls atomic.Int64
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		candidateCalls.Add(1)
		var body struct {
			Model string `json:"model"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"c","object":"chat.completion","created":0,"model":"` + body.Model + `","choices":[{"index":0,` +
			`"message":{"role":"assistant","content":"` + body.Model + ` answer"},"finish_reason":"stop"}],"usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}}`))
	}))
	t.Cleanup(server.Close)
	timeout := ""
	if timeoutMs > 0 {
		timeout = ", timeout_ms: " + strconv.Itoa(timeoutMs)
	}
	cfg, err := config.ParseYAMLBytes([]byte(`version: v0.5
providers:
  defaults: {model: small}
  models:
    - name: small
      backend_refs: [{name: small, endpoint: "127.0.0.1:8000", protocol: http, weight: 1}]
    - name: large
      backend_refs: [{name: large, endpoint: "127.0.0.1:8001", protocol: http, weight: 1}]
recipes:
  - name: default
    decisions:
      - name: verified
        priority: 100
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: small}, {model: large}]
        algorithm:
          type: escalate
          budget: {deadline: 30s, max_calls: 2}
          on_error: ` + onError + `
          escalate:
            accept:
              systemone: {gte: 0.7` + timeout + `}
global:
  model_catalog:
    system:
      decision_model: {deployment: primary}
    deployments:
      primary:
        provider: model_runtime
        artifact: vllm-sr/Vela-2.0-4B
`))
	require.NoError(t, err)
	cards, err := prepareDecisionSelectionCards(cfg, decider)
	require.NoError(t, err)
	router := &OpenAIRouter{Config: cfg, decisionDecider: decider, decisionCards: cards, hopCaller: ledgerHops{inner: directLooperHops(server.URL)}}
	ctx := &RequestContext{TraceContext: context.Background(), Headers: map[string]string{}}
	request, rejected := router.prepareProtocolRequest([]byte(`{"model":"vllm-sr/auto","messages":[{"role":"user","content":"Write a function that adds two numbers."}]}`), ctx)
	require.Nil(t, rejected)

	response, err := router.handleLooperExecution(context.Background(), request, cfg.GetDecisionByName("verified"), ctx)
	require.NoError(t, err)
	immediate := response.GetImmediateResponse()
	var served struct {
		Model string `json:"model"`
	}
	_ = json.Unmarshal(immediate.GetBody(), &served)
	return int32(immediate.GetStatus().GetCode()), served.Model, candidateCalls.Load()
}

func complete(noul float64) modelservice.Answer {
	return modelservice.Answer{Type: "noul", Noul: noul, InputCoverage: "complete"}
}

// The answer_check reply is trusted only when it is a complete, error-free
// noul. Every other reply makes that answer's check fail, which the
// escalation treats as an unusable answer: it moves on to the next model,
// and when no check succeeds the request fails under either on_error:
// last_attempt serves only an answer whose check ran.
func TestEscalateAnswerCheckFailureModes(t *testing.T) {
	failures := map[string]func(ctx context.Context) (modelservice.Answer, error){
		"unavailable": func(context.Context) (modelservice.Answer, error) {
			return modelservice.Answer{}, modelservice.ErrUnavailable
		},
		"answer error": func(context.Context) (modelservice.Answer, error) {
			return modelservice.Answer{Type: "noul", Error: "unavailable"}, nil
		},
		"input coverage not reported": func(context.Context) (modelservice.Answer, error) {
			return modelservice.Answer{Type: "noul", Noul: 0.95}, nil
		},
		"input coverage partial": func(context.Context) (modelservice.Answer, error) {
			return modelservice.Answer{Type: "noul", Noul: 0.95, InputCoverage: "partial"}, nil
		},
		"timeout": func(ctx context.Context) (modelservice.Answer, error) {
			<-ctx.Done()
			return modelservice.Answer{}, ctx.Err()
		},
	}
	for name, fail := range failures {
		t.Run(name+"/then accepted", func(t *testing.T) {
			decider := &scriptedAnswerCheck{reply: func(ctx context.Context, answer string) (modelservice.Answer, error) {
				if strings.Contains(answer, "small answer") {
					return fail(ctx)
				}
				return complete(0.95), nil
			}}
			status, model, calls := runAnswerCheckEscalation(t, decider, config.EscalateOnErrorFail, 50)
			require.EqualValues(t, 200, status)
			require.Equal(t, "large", model)
			require.EqualValues(t, 2, calls)
		})
		for _, onError := range []string{config.EscalateOnErrorLastAttempt, config.EscalateOnErrorFail} {
			t.Run(name+"/every check fails/"+onError, func(t *testing.T) {
				decider := &scriptedAnswerCheck{reply: func(ctx context.Context, _ string) (modelservice.Answer, error) { return fail(ctx) }}
				status, _, calls := runAnswerCheckEscalation(t, decider, onError, 50)
				require.EqualValues(t, 500, status)
				require.EqualValues(t, 2, calls)
				require.EqualValues(t, 2, decider.asked.Load())
			})
		}
	}
}

// A complete reply at or above gte accepts the first answer: the larger
// model is never called.
func TestEscalateAnswerCheckAcceptsACompleteReply(t *testing.T) {
	decider := &scriptedAnswerCheck{reply: func(context.Context, string) (modelservice.Answer, error) { return complete(0.95), nil }}
	status, model, calls := runAnswerCheckEscalation(t, decider, config.EscalateOnErrorFail, 0)
	require.EqualValues(t, 200, status)
	require.Equal(t, "small", model)
	require.EqualValues(t, 1, calls)
}
