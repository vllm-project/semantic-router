package extproc

import (
	"context"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// taskTypeAnswers reads every instruction as a new task of the given kinds of
// work.
type taskTypeAnswers struct{ probabilities map[string]float64 }

func (a taskTypeAnswers) Decide(context.Context, string, modelservice.Request) (modelservice.Response, error) {
	best := ""
	for key, probability := range a.probabilities {
		if best == "" || probability > a.probabilities[best] {
			best = key
		}
	}
	return modelservice.Response{Answers: map[string]modelservice.Answer{
		classification.SystemOneQuestionID("continuity"): {Type: "choice", Choice: "new", Probabilities: map[string]float64{"new": 0.9}},
		classification.SystemOneQuestionID("task_type"):  {Type: "choice", Choice: best, Probabilities: a.probabilities},
	}}, nil
}

// taskTypeRouter routes observedPolicyConfig with the task-type question of
// config/fragments/signal/systemone/task-type.yaml.
func taskTypeRouter(t *testing.T, decider modelservice.Decider) *OpenAIRouter {
	t.Helper()
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
	document := strings.Replace(observedPolicyConfig(t), "      systemone:\n", "      systemone:\n"+sessionQuestion(t, "task-type.yaml", "task_type"), 1)
	cfg, err := config.ParseYAMLBytes([]byte(document))
	require.NoError(t, err)
	classifier, err := classification.NewClassifier(cfg)
	require.NoError(t, err)
	classifier.SetDecisionDecider(decider)
	return &OpenAIRouter{Config: cfg, Classifier: classifier}
}

// The policy's trace carries the task-type answer over its four options, on
// a session's first instruction, which it does not score, and on the next,
// which it does; Replay records it as labels and numbers.
func TestTheTaskTypeAnswerIsInThePolicysTrace(t *testing.T) {
	answer := map[string]float64{"code": 0.72, "knowledge": 0.2, "writing": 0.05, "other": 0.03}
	router := taskTypeRouter(t, taskTypeAnswers{probabilities: answer})
	session := t.Name()
	messages := []map[string]any{agentUserText("Add a unit test for the parser.")}
	first := answered(t, router, session, messages, 30000, 0)
	require.NotNil(t, first.ctx.routingMemory.trace)
	require.Equal(t, answer, first.ctx.routingMemory.trace.TaskType)

	messages = append(messages, agentAssistantText("Added the test."), agentUserText("Now write the release notes."))
	second := answered(t, router, session, messages, 32000, 29000)
	trace := second.ctx.routingMemory.trace
	require.NotNil(t, trace)
	require.NotEmpty(t, trace.Actions, "the second instruction is scored")
	require.Equal(t, answer, trace.TaskType)
	require.Equal(t, map[string]interface{}{"code": 0.72, "knowledge": 0.2, "writing": 0.05, "other": 0.03},
		sessionPolicyTraceForReplay(second.ctx)["task_type"])
}

// A recipe that does not ask the task-type question leaves it out of the
// trace.
func TestATraceWithoutTheTaskTypeQuestionLeavesItOut(t *testing.T) {
	router, _ := observedPolicyRouter(t, [2]string{"new", ""})
	turn := answered(t, router, t.Name(), []map[string]any{agentUserText("Add a unit test for the parser.")}, 30000, 0)
	require.NotNil(t, turn.ctx.routingMemory.trace)
	require.Empty(t, turn.ctx.routingMemory.trace.TaskType)
	require.NotContains(t, sessionPolicyTraceForReplay(turn.ctx), "task_type")
}
