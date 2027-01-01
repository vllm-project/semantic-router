package extproc

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessionpolicy"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// sessionQuestion is a question of config/fragments/signal/systemone, reading
// the session's routing memory besides its own input.
func sessionQuestion(t *testing.T, fragment, name string) string {
	t.Helper()
	_, file, _, _ := runtime.Caller(0)
	data, err := os.ReadFile(filepath.Join(filepath.Dir(file), "../../../../config/fragments/signal/systemone", fragment))
	require.NoError(t, err)
	at := strings.Index(string(data), "        - name: "+name+"\n")
	require.GreaterOrEqual(t, at, 0, "%s asks no %s question", fragment, name)
	rule := string(data)[at:]
	const input = "input: {history_turns: 1, render: text, max_state_bytes: 8000}"
	require.Contains(t, rule, input)
	return strings.Replace(rule, input, "input: {history_turns: 1, render: text, max_state_bytes: 8000, session_memory: segment}", 1)
}

// sessionMemoryConfig asks an agent session's continuity and feedback
// questions with the session's tasks as input, and keeps the memory under
// protection's session policy.
func sessionMemoryConfig(t *testing.T, policy string) string {
	t.Helper()
	return `version: v0.5
providers:
  defaults:
    model: fast
  models:
    - name: fast
      backend_refs: [{endpoint: 127.0.0.1:8000, provider: vllm}]
recipes:
  - name: default
    signals:
      systemone:
` + sessionQuestion(t, "continuity.yaml", "continuity") + sessionQuestion(t, "feedback.yaml", "feedback") + `    decisions:
      - name: work
        priority: 1
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: fast}]
global:
  router:
    learning:
      enabled: true
      adaptation: {enabled: false}
      protection:
        enabled: true
        hold_decision_on_tool_turns: true
        session_policy: ` + policy + `
`
}

// scriptedSessionAnswers is a decision model that answers each call's
// continuity and feedback questions with the next scripted pair, and records
// the states it was asked about.
type scriptedSessionAnswers struct {
	mu     sync.Mutex
	script [][2]string
	states []string
}

func (s *scriptedSessionAnswers) Decide(_ context.Context, _ string, request modelservice.Request) (modelservice.Response, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	pair := s.script[min(len(s.states), len(s.script)-1)]
	s.states = append(s.states, request.State)
	choice := func(key string) modelservice.Answer {
		return modelservice.Answer{Type: "choice", Choice: key, Probabilities: map[string]float64{key: 0.9}}
	}
	return modelservice.Response{Answers: map[string]modelservice.Answer{
		classification.SystemOneQuestionID("continuity"): choice(pair[0]),
		classification.SystemOneQuestionID("feedback"):   choice(pair[1]),
	}}, nil
}

func sessionMemoryRouter(t *testing.T, policy string, script ...[2]string) (*OpenAIRouter, *scriptedSessionAnswers) {
	t.Helper()
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
	cfg, err := config.ParseYAMLBytes([]byte(sessionMemoryConfig(t, policy)))
	require.NoError(t, err)
	classifier, err := classification.NewClassifier(cfg)
	require.NoError(t, err)
	decider := &scriptedSessionAnswers{script: script}
	classifier.SetDecisionDecider(decider)
	return &OpenAIRouter{Config: cfg, Classifier: classifier}, decider
}

// answered routes one request of the session and records its response as
// a dispatched request's usage does.
func answered(t *testing.T, router *OpenAIRouter, session string, messages []map[string]any, prompt, cached int) agentTurn {
	t.Helper()
	turn := routeAgentTurn(t, router, session, messages)
	turn.ctx.RequestModel = turn.model
	recordSessionTurn(turn.ctx, responseUsageMetrics{promptTokens: prompt, cachedPromptTokens: cached, completionTokens: 200}, sessiontelemetry.TurnPricing{})
	return turn
}

func storedRoutingMemory(t *testing.T, turn agentTurn) *sessionpolicy.Memory {
	t.Helper()
	require.NotNil(t, turn.ctx.routingMemory, "the request kept no routing memory")
	entry, ok := routerRoutingMemories.get(turn.ctx.routingMemory.key, time.Hour, time.Now())
	require.True(t, ok, "no routing memory stored")
	memory, err := sessionpolicy.Decode([]byte(entry.value))
	require.NoError(t, err)
	// Words with letters no hash or number spells.
	for _, word := range []string{"Plan", "TTL", "module", "eviction", "HTTP", "Unrelated", "tests"} {
		require.NotContains(t, entry.value, word, "the stored memory holds instruction text")
	}
	return memory
}

// A Claude Code session's memory follows its tasks: the decision model reads
// the open task and the earlier ones, with each opening instruction quoted
// from the conversation and how the last instruction went, and the memory
// puts each instruction on the task the continuity answer names. A tool turn
// asks nothing and counts its results.
func TestTheRoutingMemoryFollowsAnAgentSession(t *testing.T) {
	router, decider := sessionMemoryRouter(t, "{enabled: true}",
		[2]string{"new", "neutral"}, [2]string{"continues", "positive"},
		[2]string{"new", "neutral"}, [2]string{"returns:1", "neutral"})
	session := t.Name()
	messages := []map[string]any{agentUserText("Plan a TTL cache module.")}
	answered(t, router, session, messages, 4000, 0)
	messages = append(messages, agentToolCall("t1", "Bash"), agentToolResult("t1", "..F\n1 failed, 2 passed in 0.05s"))
	answered(t, router, session, messages, 6000, 4000)
	require.Len(t, decider.states, 1, "a tool turn asks the decision model nothing")

	messages = append(messages, agentAssistantText("One test still fails."), agentUserText("Good. Continue with the tests."))
	answered(t, router, session, messages, 8000, 6000)
	require.Contains(t, decider.states[1], "Session tasks:\nActive task (1 instruction): decision=work model=fast\n"+
		`  opened with: "Plan a TTL cache module."`+"\n  last outcome: 0 of 1 tool result failed; tests fail\n\nPrevious instruction:")

	messages = append(messages, agentAssistantText("Added the tests."), agentUserText("Unrelated quick question: what does HTTP 429 mean?"))
	answered(t, router, session, messages, 500, 0)
	messages = append(messages, agentAssistantText("Too many requests."), agentUserText("Back to the cache module: add eviction."))
	last := answered(t, router, session, messages, 9000, 0)
	require.Contains(t, decider.states[3], "Earlier tasks:\n  [1] decision=work model=fast; opened with: \"Plan a TTL cache module.\"")

	memory := storedRoutingMemory(t, last)
	var segments []string
	for _, record := range memory.Records {
		segments = append(segments, fmt.Sprint(record.Segment))
	}
	require.Equal(t, "1 1 2 1", strings.Join(segments, " "))
	require.Equal(t, 4, memory.Instructions)
	plan := memory.Records[0]
	require.Equal(t, sessionpolicy.Outcome{ToolResults: 1, Test: sessionpolicy.TestFail, Feedback: "positive", FeedbackP: 0.9, Closed: true}, plan.Outcome)
	require.Equal(t, 2, plan.Requests, "the instruction and its tool turn")
	require.Equal(t, "continues", memory.Records[1].Continuity)
	require.Equal(t, sessionpolicy.SourceSystemOne, memory.Records[1].Source)
}

// A rule that reads the session's memory needs the session policy, and the
// session policy needs protection, under whose key it keeps the memory.
func TestTheSessionMemoryInputNeedsTheSessionPolicy(t *testing.T) {
	_, err := config.ParseYAMLBytes([]byte(sessionMemoryConfig(t, "{enabled: false}")))
	require.ErrorContains(t, err, "reads input.session_memory, which needs global.router.learning.protection.session_policy.enabled")
	withoutProtection := strings.Replace(sessionMemoryConfig(t, "{enabled: true}"), "        enabled: true\n        hold_decision_on_tool_turns: true\n", "        enabled: false\n", 1)
	_, err = config.ParseYAMLBytes([]byte(withoutProtection))
	require.ErrorContains(t, err, "keeps each session's memory under its protection key")
	// The policy is global: a question no recipe asks only records nothing.
	_, err = config.ParseYAMLBytes([]byte(sessionMemoryConfig(t, "{enabled: true, questions: {continuity: missing}}")))
	require.NoError(t, err)
	_, err = config.ParseYAMLBytes([]byte(sessionMemoryConfig(t, "{enabled: true, memory: {max_bytes: 100}}")))
	require.ErrorContains(t, err, "memory.max_bytes must be within [1024, 16384]")
	_, err = config.ParseYAMLBytes([]byte(sessionMemoryConfig(t, "{enabled: true, memory_ttl: 60}")))
	require.ErrorContains(t, err, "memory_ttl")
}

// A request without a session the client repeats keeps no memory.
func TestARequestWithoutASessionKeepsNoMemory(t *testing.T) {
	router, _ := sessionMemoryRouter(t, "{enabled: true}", [2]string{"new", "neutral"})
	turn := routeAgentTurn(t, router, "", []map[string]any{agentUserText("Plan a TTL cache module.")})
	require.Nil(t, turn.ctx.routingMemory)
}

// The memory keeps the instructions and tasks its config sets, not the
// default capacities.
func TestTheMemoryKeepsTheConfiguredLimits(t *testing.T) {
	script := [][2]string{{"new", "neutral"}, {"continues", "neutral"}, {"new", "neutral"}, {"continues", "neutral"}, {"new", "neutral"}, {"continues", "neutral"}}
	router, _ := sessionMemoryRouter(t, "{enabled: true, memory: {max_instructions: 4, max_segments: 2, max_warm_models: 2}}", script...)
	session := t.Name()
	var messages []map[string]any
	var last agentTurn
	for index := range script {
		messages = append(messages, agentUserText(fmt.Sprintf("Step %d of the job.", index+1)))
		last = answered(t, router, session, messages, 30000+index*1000, 29000)
		messages = append(messages, agentAssistantText(fmt.Sprintf("Done with step %d.", index+1)))
	}
	memory := storedRoutingMemory(t, last)
	require.Equal(t, len(script), memory.Instructions)
	require.Len(t, memory.Records, 4, "the memory keeps the latest max_instructions records")
	require.LessOrEqual(t, len(memory.Segments), 2, "and at most max_segments tasks")
	require.Equal(t, len(script), memory.Records[3].I, "the latest instruction is kept")
}
