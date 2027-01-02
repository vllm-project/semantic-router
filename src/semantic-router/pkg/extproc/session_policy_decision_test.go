package extproc

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessionpolicy"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// observedPolicyConfig routes every instruction by one decision whose ladder
// is Haiku, Sonnet and Opus, with their prices, under protection's session
// policy in observe mode.
func observedPolicyConfig(t *testing.T) string {
	t.Helper()
	ladder := strings.Replace(sessionMemoryConfig(t, "{enabled: true}"), `    - name: fast
      backend_refs: [{endpoint: 127.0.0.1:8000, provider: vllm}]
`, `    - name: fast
      backend_refs: [{endpoint: 127.0.0.1:8000, provider: vllm}]
      pricing: {currency: USD, prompt_per_1m: 1, cached_input_per_1m: 0.1, cache_write_per_1m: 1.25, completion_per_1m: 5}
    - name: sonnet
      backend_refs: [{endpoint: 127.0.0.1:8001, provider: vllm}]
      pricing: {currency: USD, prompt_per_1m: 3, cached_input_per_1m: 0.3, cache_write_per_1m: 3.75, completion_per_1m: 15}
    - name: opus
      backend_refs: [{endpoint: 127.0.0.1:8002, provider: vllm}]
      pricing: {currency: USD, prompt_per_1m: 5, cached_input_per_1m: 0.5, cache_write_per_1m: 6.25, completion_per_1m: 25}
`, 1)
	// A session decision above the fresh one holds the step on its ladder.
	return strings.Replace(ladder, "    decisions:\n", `    decisions:
      - name: session
        priority: 900
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: fast, rung: 0}, {model: sonnet, rung: 1}, {model: opus, rung: 2}]
        retention: {move: keep}
`, 1)
}

func observedPolicyRouter(t *testing.T, script ...[2]string) (*OpenAIRouter, *scriptedSessionAnswers) {
	t.Helper()
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
	cfg, err := config.ParseYAMLBytes([]byte(observedPolicyConfig(t)))
	require.NoError(t, err)
	classifier, err := classification.NewClassifier(cfg)
	require.NoError(t, err)
	decider := &scriptedSessionAnswers{script: script}
	classifier.SetDecisionDecider(decider)
	return &OpenAIRouter{Config: cfg, Classifier: classifier}, decider
}

// The policy's priors file names its calibration and its weights are not
// negative. A rule it reads that no recipe declares only reads nothing.
func TestTheSessionPolicyConfigIsChecked(t *testing.T) {
	for policy, want := range map[string]string{
		"{enabled: true, priors_file: priors.json}":                                                                                 "priors_file needs the calibration_id",
		"{enabled: true, value_usd: -1}":                                                                                            "value_usd cannot be negative",
		"{enabled: true, questions: {complexity: missing}}":                                                                         "",
		"{enabled: true, cues: {another_approach: missing}}":                                                                        "",
		"{enabled: true, cues: {wrong: missing, back: missing}}":                                                                    "",
		"{enabled: true, questions: {another_approach: missing}}":                                                                   "session_policy.questions.another_approach",
		"{enabled: true, calibration_id: bench@1, margin_usd: 0}":                                                                   "",
		"{enabled: true, calibration_id: bench@1, priors: " + inlinePriors + "}":                                                    "",
		"{enabled: true, priors: " + inlinePriors + "}":                                                                             "priors needs the calibration_id",
		"{enabled: true, calibration_id: bench@1, priors_file: priors.json, priors: " + inlinePriors + "}":                          "set one",
		"{enabled: true, calibration_id: bench@1, priors: " + strings.Replace(inlinePriors, "0.984", "1", 1) + "}":                  "priors.top.hard must be within (0, 1)",
		"{enabled: true, calibration_id: bench@1, priors: " + strings.Replace(inlinePriors, "hard: 0.984", "extreme: 0.5", 1) + "}": "session_policy.priors.top.extreme",
		"{enabled: true, memory: {max_instructions: 32}}":                                                                           "max_bytes 4096 cannot hold max_instructions 32, max_segments 8 and max_warm_models 8; set it to at least 8192",
		"{enabled: true, memory: {max_instructions: 32, max_segments: 16, max_bytes: 8192}}":                                        "",
		"{enabled: true, memory: {max_warm_models: 16, max_bytes: 4096}}":                                                           "set it to at least 8192",
		"{enabled: true, memory: {max_segments: 1}}":                                                                                "memory.max_segments must be within [2, 32]",
		"{enabled: true, memory: {max_instructions: 65, max_bytes: 16384}}":                                                         "memory.max_instructions must be within [4, 64]",
		"{enabled: true, memory: {max_bytes: 2048}}":                                                                                "",
	} {
		_, err := config.ParseYAMLBytes([]byte(sessionMemoryConfig(t, policy)))
		if want == "" {
			require.NoError(t, err, policy)
			continue
		}
		require.ErrorContains(t, err, want, policy)
	}
}

// In observe mode, the session policy scores each instruction from the step the
// session holds: a confident "that's wrong" on the ladder's cheapest step
// would move it up. Replay and the memory record that choice, and the
// request still goes where protection holds it.
func TestTheObservingPolicyScoresAnInstructionWithoutRoutingIt(t *testing.T) {
	router, _ := observedPolicyRouter(t, [2]string{"new", "neutral"}, [2]string{"continues", "negative-explicit"})
	session := t.Name()
	messages := []map[string]any{agentUserText("Plan a TTL cache module.")}
	first := answered(t, router, session, messages, 30000, 0)
	require.Empty(t, first.ctx.routingMemory.trace.Chosen, "a session that holds no step yet has nothing to score")
	require.Empty(t, first.ctx.routingMemory.trace.Actions)
	require.Equal(t, 0.9, first.ctx.routingMemory.trace.Continuity[sessionpolicy.ContinuityNew], "Replay still records the answers")

	messages = append(messages, agentAssistantText("Here is the module."), agentUserText("That's wrong: the entry never expires."))
	second := answered(t, router, session, messages, 32000, 29000)
	trace := second.ctx.routingMemory.trace
	require.NotNil(t, trace)
	require.Equal(t, sessionpolicy.ActionModelUp, trace.Chosen, "actions %+v", trace.Actions)
	require.Equal(t, "fast", trace.Held.Model)
	require.Equal(t, "sonnet", trace.Steps[sessionpolicy.ActionModelUp].Model)
	require.Greater(t, trace.Actions[sessionpolicy.ActionModelUp].Cache, 0.0, "a move to a cold model pays the rewrite")
	require.Equal(t, first.model, second.model, "observe mode changes no routing")

	replay := sessionPolicyMapForReplay(second.ctx)
	utility, ok := replay["utility"].(map[string]interface{})
	require.True(t, ok, "Replay records the decision: %v", replay)
	require.Equal(t, "model_up", utility["chosen"])
	require.Equal(t, "observe", utility["mode"])
	require.Equal(t, "placeholder@0", utility["calibration_id"])

	memory := storedRoutingMemory(t, second)
	require.Equal(t, sessionpolicy.ActionModelUp, memory.Records[1].Chosen)
}

// effortLadderPolicyRouter is observedPolicyRouter on a ladder that holds
// Sonnet at low effort and then at high before Opus, with Sonnet reached
// over apiFormat from provider.
func effortLadderPolicyRouter(t *testing.T, apiFormat, provider string, script ...[2]string) *OpenAIRouter {
	t.Helper()
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
	yaml := strings.Replace(observedPolicyConfig(t), `    - name: sonnet
      backend_refs: [{endpoint: 127.0.0.1:8001, provider: vllm}]
`, `    - name: sonnet
      api_format: `+apiFormat+`
      reasoning: {family: claude-effort-adaptive}
      backend_refs: [{endpoint: 127.0.0.1:8001, provider: `+provider+`}]
`, 1)
	yaml = strings.Replace(yaml, "modelRefs: [{model: fast, rung: 0}, {model: sonnet, rung: 1}, {model: opus, rung: 2}]",
		"modelRefs: [{model: sonnet, use_reasoning: true, reasoning_effort: low, rung: 0}, "+
			"{model: sonnet, use_reasoning: true, reasoning_effort: high, rung: 1}, {model: opus, rung: 2}]", 1)
	// A new session starts on the ladder's first step.
	yaml = strings.Replace(yaml, "modelRefs: [{model: fast}]", "modelRefs: [{model: sonnet, use_reasoning: true, reasoning_effort: low}]", 1)
	cfg, err := config.ParseYAMLBytes([]byte(yaml))
	require.NoError(t, err)
	classifier, err := classification.NewClassifier(cfg)
	require.NoError(t, err)
	classifier.SetDecisionDecider(&scriptedSessionAnswers{script: script})
	return &OpenAIRouter{Config: cfg, Classifier: classifier}
}

// A model's provider decides how long the policy takes its cache to last,
// and its publisher or backend is its vendor for the switch friction.
func TestThePolicyReadsEachProvidersCacheLifetime(t *testing.T) {
	router := &OpenAIRouter{Config: &config.RouterConfig{BackendModels: config.BackendModels{ModelConfig: map[string]config.ModelParams{
		"claude":      {APIFormat: config.APIFormatMessages, Publisher: "Anthropic"},
		"claude-hour": {APIFormat: config.APIFormatMessages, PromptCache: config.ModelPromptCache{Automatic: true, TTL: "1h"}},
		"gpt":         {APIFormat: config.APIFormatResponses, Publisher: "OpenAI"},
		"local":       {},
	}}}}
	for model, want := range map[string]time.Duration{
		"claude": 5 * time.Minute, "claude-hour": time.Hour, "gpt": 30 * time.Minute, "local": 30 * time.Minute,
	} {
		require.Equal(t, want, router.policyStep(nil, config.ModelRef{Model: model}).CacheTTL, model)
	}
	require.Equal(t, "Anthropic", router.policyStep(nil, config.ModelRef{Model: "claude"}).Vendor)
	require.Equal(t, "OpenAI", router.policyStep(nil, config.ModelRef{Model: "gpt"}).Vendor)
}

// On a model reached over Anthropic Messages, the policy prices raising the
// held model's effort as writing the conversation again: Anthropic renders
// the thinking configuration and effort into the prompt. Over Chat
// Completions the same move reads the held model's cache.
func TestAnEffortChangeOnAMessagesModelIsPricedCold(t *testing.T) {
	traces := map[string]*sessionpolicy.Trace{}
	for format, provider := range map[string]string{config.APIFormatMessages: "anthropic-compatible", config.APIFormatChatCompletions: "openai-compatible"} {
		router := effortLadderPolicyRouter(t, format, provider, [2]string{"new", "neutral"}, [2]string{"continues", "negative-explicit"})
		session := t.Name() + format
		messages := []map[string]any{agentUserText("Plan a TTL cache module.")}
		first := answered(t, router, session, messages, 30000, 27000)
		require.Equal(t, "sonnet", first.model)
		messages = append(messages, agentAssistantText("Here is the module."), agentUserText("That's wrong: the entry never expires."))
		trace := answered(t, router, session, messages, 32000, 30000).ctx.routingMemory.trace
		require.NotNil(t, trace)
		require.Equal(t, "low", trace.Held.Effort, format)
		up := trace.Steps[sessionpolicy.ActionEffortUp]
		require.Equal(t, [2]string{"sonnet", "high"}, [2]string{up.Model, up.Effort}, "actions %+v", trace.Actions)
		traces[format] = trace
	}
	cold, warm := traces[config.APIFormatMessages].Actions, traces[config.APIFormatChatCompletions].Actions
	require.Greater(t, cold[sessionpolicy.ActionEffortUp].Cache, 0.0, "actions %+v", cold)
	require.Zero(t, warm[sessionpolicy.ActionEffortUp].Cache, "actions %+v", warm)
	require.Greater(t, cold[sessionpolicy.ActionEffortUp].Latency, warm[sessionpolicy.ActionEffortUp].Latency)
	require.Equal(t, warm[sessionpolicy.ActionKeep], cold[sessionpolicy.ActionKeep])
	require.Equal(t, warm[sessionpolicy.ActionModelUp].Cache, cold[sessionpolicy.ActionModelUp].Cache, "a move to Opus is priced as before")
}

// silentDecisionModel answers no question, as a decision model that gives no
// answer does.
type silentDecisionModel struct{}

func (silentDecisionModel) Decide(context.Context, string, modelservice.Request) (modelservice.Response, error) {
	return modelservice.Response{Answers: map[string]modelservice.Answer{}}, nil
}

// sessionCues are the keyword rules of the canonical session cues.
func sessionCues(t *testing.T) string {
	t.Helper()
	_, file, _, _ := runtime.Caller(0)
	data, err := os.ReadFile(filepath.Join(filepath.Dir(file), "../../../../config/fragments/signal/keyword/session-cues.yaml"))
	require.NoError(t, err)
	at := strings.Index(string(data), "      keywords:\n")
	require.GreaterOrEqual(t, at, 0, "the session cues declare no keyword rules")
	return string(data)[at:]
}

// When the decision model gives no continuity or feedback answer, the
// session cues stand in for it: "That's wrong" is a complaint about the last
// answer for the policy and the memory alike, and both say the answers were
// a fallback.
func TestTheCuesStandInWhenTheDecisionModelGivesNoAnswer(t *testing.T) {
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
	cfg, err := config.ParseYAMLBytes([]byte(strings.Replace(observedPolicyConfig(t), "    decisions:\n", sessionCues(t)+"    decisions:\n", 1)))
	require.NoError(t, err)
	classifier, err := classification.NewClassifier(cfg)
	require.NoError(t, err)
	classifier.SetDecisionDecider(silentDecisionModel{})
	router := &OpenAIRouter{Config: cfg, Classifier: classifier}

	session := t.Name()
	messages := []map[string]any{agentUserText("Plan a TTL cache module.")}
	answered(t, router, session, messages, 30000, 0)
	messages = append(messages, agentAssistantText("Here is the module."), agentUserText("That's wrong: the entry never expires."))
	second := answered(t, router, session, messages, 32000, 29000)

	trace := second.ctx.routingMemory.trace
	require.NotNil(t, trace)
	require.True(t, trace.Fallback)
	require.Equal(t, map[string]float64{sessionpolicy.FeedbackNegativeExplicit: sessionpolicy.CueConfidence}, trace.Feedback)
	require.Empty(t, trace.Continuity, "no cue says how the instruction relates to the task")
	require.Equal(t, sessionpolicy.ActionModelUp, trace.Chosen, "actions %+v", trace.Actions)

	memory := storedRoutingMemory(t, second)
	require.Equal(t, sessionpolicy.SourceFallback, memory.Records[1].Source)
	require.Equal(t, sessionpolicy.FeedbackNegativeExplicit, memory.Records[1].Feedback)
	require.Equal(t, sessionpolicy.FeedbackNegativeExplicit, memory.Records[0].Outcome.Feedback, "the complaint closes the first answer")
	require.Equal(t, 2, memory.Fallbacks)
}

// A bare re-ask is a repeat whatever the decision model answers: read as
// neutral it still retries the last answer, and with no answer it stands in
// as negative-implicit.
func TestABareReaskIsARepeat(t *testing.T) {
	for name, decider := range map[string]modelservice.Decider{
		"neutral": &scriptedSessionAnswers{script: [][2]string{{"new", "neutral"}, {"continues", "neutral"}}},
		"silent":  silentDecisionModel{},
	} {
		t.Run(name, func(t *testing.T) {
			sessiontelemetry.ResetRouterSessionMemoryForTesting()
			t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
			cfg, err := config.ParseYAMLBytes([]byte(strings.Replace(observedPolicyConfig(t), "    decisions:\n", sessionCues(t)+"    decisions:\n", 1)))
			require.NoError(t, err)
			classifier, err := classification.NewClassifier(cfg)
			require.NoError(t, err)
			classifier.SetDecisionDecider(decider)
			router := &OpenAIRouter{Config: cfg, Classifier: classifier}

			session := t.Name()
			messages := []map[string]any{agentUserText("Plan a TTL cache module.")}
			answered(t, router, session, messages, 30000, 0)
			messages = append(messages, agentAssistantText("Here is the module."),
				agentUserText("Can you go through that once more, carefully, and end with the same final lines as before?"))
			second := answered(t, router, session, messages, 32000, 29000)

			trace := second.ctx.routingMemory.trace
			require.NotNil(t, trace)
			require.True(t, trace.Evidence.Retried, "evidence %+v", trace.Evidence)
			if name == "silent" {
				require.Equal(t, map[string]float64{sessionpolicy.FeedbackNegativeImplicit: sessionpolicy.CueConfidence}, trace.Feedback)
			} else {
				require.Equal(t, 0.9, trace.Feedback["neutral"])
			}
			memory := storedRoutingMemory(t, second)
			require.True(t, memory.Records[0].Outcome.Retried, "the re-ask retries the first answer")
		})
	}
}

// A question the policy does not read has no answer to leave out: a recipe
// that asks continuity alone records its instructions as answered.
func TestAQuestionThePolicyDoesNotReadIsNoFallback(t *testing.T) {
	router, _ := sessionMemoryRouter(t, `{enabled: true, questions: {feedback: ""}}`, [2]string{"new", "neutral"})
	turn := answered(t, router, t.Name(), []map[string]any{agentUserText("Plan a TTL cache module.")}, 4000, 0)
	require.False(t, turn.ctx.routingMemory.trace.Fallback)
	memory := storedRoutingMemory(t, turn)
	require.Equal(t, sessionpolicy.SourceSystemOne, memory.Records[0].Source)
	require.Zero(t, memory.Fallbacks)
}

// inlinePriors are a bench's rates by place and complexity.
const inlinePriors = "{bottom: {easy: 0.953, medium: 0.953, hard: 0.915}, middle: {easy: 0.973, medium: 0.973, hard: 0.923}, top: {easy: 0.99, medium: 0.99, hard: 0.984}}"

// Rates in the config are the priors the policy scores with, under the
// calibration they come from.
func TestInlinePriorsAreThePolicysRates(t *testing.T) {
	cfg, err := config.ParseYAMLBytes([]byte(sessionMemoryConfig(t, "{enabled: true, calibration_id: bench@1, priors: "+inlinePriors+"}")))
	require.NoError(t, err)
	priors := loadSessionPriors(cfg.RouterLearning.Protection.EffectiveSessionPolicy())
	require.Equal(t, "bench@1", priors.CalibrationID)
	require.Equal(t, 0.915, priors.Success[sessionpolicy.PlaceBottom]["hard"])
	require.Equal(t, 0.984, priors.Success[sessionpolicy.PlaceTop]["hard"])
}

// With no answer from the decision model, "Think harder" is an ask for more
// careful reasoning: the deeper cue stands in for the pace answer, the policy
// keeps to the moves up the ladder, and the record says it fell back.
func TestAPaceCueStandsInForAMissingPace(t *testing.T) {
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
	withPace := strings.Replace(observedPolicyConfig(t), "      systemone:\n", "      systemone:\n"+sessionQuestion(t, "pace.yaml", "pace"), 1)
	cfg, err := config.ParseYAMLBytes([]byte(strings.Replace(withPace, "    decisions:\n", sessionCues(t)+"    decisions:\n", 1)))
	require.NoError(t, err)
	classifier, err := classification.NewClassifier(cfg)
	require.NoError(t, err)
	classifier.SetDecisionDecider(silentDecisionModel{})
	router := &OpenAIRouter{Config: cfg, Classifier: classifier}

	session := t.Name()
	messages := []map[string]any{agentUserText("Plan a TTL cache module.")}
	answered(t, router, session, messages, 30000, 0)
	messages = append(messages, agentAssistantText("Here is the module."), agentUserText("Think harder about the empty list case."))
	second := answered(t, router, session, messages, 32000, 29000)

	trace := second.ctx.routingMemory.trace
	require.NotNil(t, trace)
	require.True(t, trace.Fallback)
	require.Equal(t, sessionpolicy.PaceDeeper, trace.Pace)
	require.Equal(t, "explicit_deeper", trace.Rule)
	require.Equal(t, sessionpolicy.ActionModelUp, trace.Chosen, "actions %+v", trace.Actions)
	memory := storedRoutingMemory(t, second)
	require.Equal(t, sessionpolicy.PaceDeeper, memory.Records[1].Pace)
	require.Equal(t, sessionpolicy.SourceFallback, memory.Records[1].Source)
}

// failingDecisionModel is a decision model whose every call fails, as one a
// gateway reaches while it is down.
type failingDecisionModel struct{}

func (failingDecisionModel) Decide(context.Context, string, modelservice.Request) (modelservice.Response, error) {
	return modelservice.Response{}, errors.New("decision deployment unavailable")
}

// cueRouter routes observedPolicyConfig with the session cues, and with or
// without the session's questions, through the given decision model.
func cueRouter(t *testing.T, questions bool, decider modelservice.Decider) *OpenAIRouter {
	t.Helper()
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
	yaml := observedPolicyConfig(t)
	if questions {
		yaml = strings.Replace(yaml, "    decisions:\n", sessionCues(t)+"    decisions:\n", 1)
	} else {
		start, end := strings.Index(yaml, "      systemone:\n"), strings.Index(yaml, "    decisions:\n")
		yaml = yaml[:start] + sessionCues(t) + yaml[end:]
	}
	cfg, err := config.ParseYAMLBytes([]byte(yaml))
	require.NoError(t, err)
	classifier, err := classification.NewClassifier(cfg)
	require.NoError(t, err)
	classifier.SetDecisionDecider(decider)
	return &OpenAIRouter{Config: cfg, Classifier: classifier}
}

// When every decision call fails, the memory still reads the session: the
// tool loop's failed test run closes the first instruction, the wrong cue
// stands in for the complaint, and the policy scores the next move from both.
func TestTheMemoryKeepsReadingWhenTheDecisionCallFails(t *testing.T) {
	router := cueRouter(t, true, failingDecisionModel{})
	session := t.Name()
	messages := []map[string]any{agentUserText("Plan a TTL cache module.")}
	answered(t, router, session, messages, 30000, 0)
	messages = append(messages, agentToolCall("t1", "Bash"), agentToolResult("t1", "..F\n1 failed, 2 passed in 0.05s"))
	answered(t, router, session, messages, 31000, 29000)
	messages = append(messages, agentAssistantText("Here is the module."), agentUserText("That's wrong: the entry never expires."))
	second := answered(t, router, session, messages, 32000, 30000)

	memory := storedRoutingMemory(t, second)
	require.Equal(t, sessionpolicy.TestFail, memory.Records[0].Outcome.Test)
	require.Equal(t, sessionpolicy.FeedbackNegativeExplicit, memory.Records[0].Outcome.Feedback)
	require.Equal(t, sessionpolicy.SourceFallback, memory.Records[1].Source)
	trace := second.ctx.routingMemory.trace
	require.NotNil(t, trace)
	require.True(t, trace.Fallback)
	require.Equal(t, sessionpolicy.TestFail, trace.Evidence.Test)
	require.Equal(t, sessionpolicy.ActionModelUp, trace.Chosen, "actions %+v", trace.Actions)
}

// A recipe that asks none of the session's questions, such as one a gateway
// routes to while the decision model is down, still reads the cues, and a
// cue that stands in for an answer is a fallback.
func TestACueWhereNoQuestionIsAskedIsAFallback(t *testing.T) {
	router := cueRouter(t, false, failingDecisionModel{})
	session := t.Name()
	messages := []map[string]any{agentUserText("Plan a TTL cache module.")}
	answered(t, router, session, messages, 30000, 0)
	messages = append(messages, agentAssistantText("Here is the module."), agentUserText("That's wrong: the entry never expires."))
	second := answered(t, router, session, messages, 32000, 29000)

	memory := storedRoutingMemory(t, second)
	require.Equal(t, sessionpolicy.SourceSystemOne, memory.Records[0].Source, "nothing was asked, and no cue stood in")
	require.Equal(t, sessionpolicy.SourceFallback, memory.Records[1].Source)
	require.Equal(t, sessionpolicy.FeedbackNegativeExplicit, memory.Records[1].Feedback)
	require.True(t, second.ctx.routingMemory.trace.Fallback)
}
