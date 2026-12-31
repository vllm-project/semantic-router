package classification

import (
	"context"
	"fmt"
	"hash/fnv"
	"maps"
	"math/rand/v2"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/decision"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/presets"
)

// seededDecider answers a question by its name and a seed alone, so that it
// gets the same answer whatever it is asked with. Some it leaves out, some it
// answers with an error, and with some seeds its calls fail.
type seededDecider struct {
	mu    sync.Mutex
	seed  uint64
	asked map[string]bool
}

func (d *seededDecider) Decide(_ context.Context, _ string, request modelservice.Request) (modelservice.Response, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	answers := make(map[string]modelservice.Answer)
	for _, question := range request.Questions {
		d.asked[question.ID] = true
		hash := fnv.New64a()
		_, _ = hash.Write([]byte(question.ID))
		draw := rand.New(rand.NewPCG(d.seed, hash.Sum64()))
		if draw.IntN(12) == 0 {
			continue
		}
		if draw.IntN(12) == 0 {
			answers[question.ID] = modelservice.Answer{Type: question.Type, Error: "invalid_question"}
			continue
		}
		if question.Type == config.SystemOneQuestionNoul {
			answers[question.ID] = modelservice.Answer{Type: question.Type, Noul: pick(draw, 0.1, 0.55, 0.8, 0.95)}
			continue
		}
		options := []string{"easy", "medium", "hard"}
		switch question.ID {
		case presetQuestionID(presets.Domain):
			options = []string{"math", "law", "health", "other"}
		case presetQuestionID(presets.Jailbreak):
			options = []string{"benign", "jailbreak"}
		}
		chosen, share := pick(draw, options...), pick(draw, 0.6, 0.8, 0.97)
		probabilities := make(map[string]float64)
		for _, option := range options {
			probabilities[option] = (1 - share) / float64(len(options)-1)
		}
		probabilities[chosen] = share
		answers[question.ID] = modelservice.Answer{Type: "choice", Choice: chosen, Probabilities: probabilities, InputCoverage: "complete"}
	}
	if d.seed%9 == 0 {
		return modelservice.Response{}, modelservice.ErrUnavailable
	}
	return modelservice.Response{Answers: answers}, nil
}

func pick[T any](draw *rand.Rand, options ...T) T { return options[draw.IntN(len(options))] }

// randomRule is a rule tree over facts, model answers and what is derived from
// both.
func randomRule(draw *rand.Rand, depth int, onError bool) config.RuleNode {
	if depth == 0 || draw.IntN(4) == 0 {
		leaf := pick(draw,
			config.RuleNode{Type: "keyword", Name: pick(draw, "alpha", "beta", "gamma")},
			config.RuleNode{Type: "keyword", Name: pick(draw, "alpha", "beta", "gamma")},
			config.RuleNode{Type: "context", Name: "short"},
			config.RuleNode{Type: "systemone", Name: pick(draw, "sure", "urgent")},
			config.RuleNode{Type: "systemone", Name: "effort", Label: pick(draw, "easy", "hard")},
			config.RuleNode{Type: "domain", Name: pick(draw, "math", "law", "health")},
			config.RuleNode{Type: "jailbreak", Name: "attack"},
			config.RuleNode{Type: "projection", Name: pick(draw, "risky", "calm", "wordy", "both")},
		)
		if leaf.Type == "systemone" && draw.IntN(3) == 0 {
			leaf.Predicate = &config.NumericPredicate{GTE: extractFloat(pick(draw, 0.3, 0.7))}
		}
		if leaf.Type == "systemone" && onError {
			leaf.OnError = pick(draw, "", "match", "no_match")
		}
		return leaf
	}
	node := config.RuleNode{Operator: pick(draw, "AND", "AND", "OR", "OR", "NOT")}
	children := 1
	if node.Operator != "NOT" {
		children += draw.IntN(3)
	}
	for range children {
		node.Conditions = append(node.Conditions, randomRule(draw, depth-1, onError))
	}
	return node
}

func extractFloat(value float64) *float64 { return &value }

// randomDecisions have few ranks and names in random order, so that they tie.
func randomDecisions(draw *rand.Rand) []config.Decision {
	names := []string{"a", "b", "c", "d", "e", "f"}
	draw.Shuffle(len(names), func(i, j int) { names[i], names[j] = names[j], names[i] })
	decisions := make([]config.Decision, 2+draw.IntN(5))
	for i := range decisions {
		decisions[i] = config.Decision{Name: names[i], Tier: pick(draw, 0, 0, 0, 1), Priority: pick(draw, 10, 20, 30)}
		if draw.IntN(6) == 0 {
			continue // a catch-all
		}
		onUnknown := pick(draw, "", "", config.RuleOnUnknownNoMatch, config.RuleOnUnknownMatch, config.RuleOnUnknownFailRequest)
		rules := randomRule(draw, 3, onUnknown == "")
		if rules.IsLeaf() {
			rules = config.RuleNode{Operator: "AND", Conditions: []config.RuleNode{rules}}
		}
		rules.OnUnknown = onUnknown
		decisions[i].Rules = rules
	}
	return decisions
}

func choiceTestClassifier(t *testing.T, decider modelservice.Decider) *Classifier {
	t.Helper()
	cfg := &config.RouterConfig{}
	for _, word := range []string{"alpha", "beta", "gamma"} {
		cfg.KeywordRules = append(cfg.KeywordRules, config.KeywordRule{Name: word, Operator: "OR", Keywords: []string{word}})
	}
	cfg.ContextRules = []config.ContextRule{{Name: "short", MinTokens: "0", MaxTokens: "100"}}
	noul := config.SystemOneQuestion{Type: config.SystemOneQuestionNoul, Instructions: "?"}
	cfg.SystemOneRules = []config.SystemOneRule{
		{Name: "sure", Deployment: "kai", Question: noul},
		{Name: "urgent", Deployment: "kai", Question: noul, Predicate: &config.NumericPredicate{GTE: extractFloat(0.7)}},
		{Name: "effort", Deployment: "kai", Question: config.SystemOneQuestion{
			Type: config.SystemOneQuestionChoice, Instructions: "?", Choices: []config.SystemOneOption{{Key: "easy"}, {Key: "medium"}, {Key: "hard"}},
		}},
	}
	cfg.Categories = []config.Category{{Name: "math", Deployment: "kai"}, {Name: "law", Deployment: "kai"}, {Name: "health", Deployment: "kai"}}
	cfg.JailbreakRules = []config.JailbreakRule{{Name: "attack", Deployment: "kai"}}
	cfg.FactCheckRules = []config.FactCheckRule{{Name: "needs_fact_check", Deployment: "kai"}}
	cfg.TurnRelationRules = []config.TurnRelationRule{{Name: "same", Labels: []string{"continue"}, Deployment: "kai"}}
	cfg.Projections.Scores = []config.ProjectionScore{
		{Name: "risk", Method: "weighted_sum", Inputs: []config.ProjectionScoreInput{
			{Type: "systemone", Name: "urgent", Weight: 0.5, ValueSource: "raw"}, {Type: "domain", Name: "law", Weight: 0.3}, {Type: "keyword", Name: "alpha", Weight: 0.2},
		}},
		{Name: "words", Method: "weighted_sum", Inputs: []config.ProjectionScoreInput{{Type: "keyword", Name: "beta", Weight: 0.6}, {Type: "keyword", Name: "gamma", Weight: 0.4}}},
		{Name: "sum", Method: "weighted_sum", Inputs: []config.ProjectionScoreInput{{Type: "projection", Name: "risk", Weight: 0.5}, {Type: "projection", Name: "words", Weight: 0.5}}},
	}
	half := extractFloat(0.5)
	cfg.Projections.Mappings = []config.ProjectionMapping{
		{Name: "risk_band", Source: "risk", Method: "threshold_bands", Outputs: []config.ProjectionMappingOutput{{Name: "risky", GTE: half}, {Name: "calm", LT: half}}},
		{Name: "words_band", Source: "words", Method: "threshold_bands", Outputs: []config.ProjectionMappingOutput{{Name: "wordy", GTE: half}}},
		{Name: "sum_band", Source: "sum", Method: "threshold_bands", Outputs: []config.ProjectionMappingOutput{{Name: "both", GTE: half}}},
	}
	classifier, err := NewClassifier(cfg)
	require.NoError(t, err)
	t.Cleanup(func() { _ = classifier.Close() })
	classifier.SetDecisionDecider(decider)
	return classifier
}

// Whatever a recipe's decisions are, whatever the request says and whatever a
// model answers or fails to answer: leaving out the questions that nothing
// depends on changes neither the decision nor its category nor what is derived
// from the answers. It only spares a request the failure of a decision that
// had no part in it.
func TestLeavingOutSettledQuestionsChangesNoDecision(t *testing.T) {
	decider := &seededDecider{}
	classifier := choiceTestClassifier(t, decider)
	cfg := classifier.Config
	decide := func(results *SignalResults, decisions []config.Decision) (*decision.DecisionResult, error) {
		if len(decisions) == 0 {
			return nil, nil
		}
		return classifier.EvaluateDecisionWithEngineForDecisions(results, decisions)
	}
	runs, spared, fewer, unasked := 6_000, 0, 0, 0
	for seed := range uint64(runs) {
		draw := rand.New(rand.NewPCG(seed, 1))
		cfg.Decisions, cfg.Strategy = randomDecisions(draw), pick(draw, config.RoutingStrategyPriority, config.RoutingStrategyConfidence)
		cfg.Projections.Partitions = pick(draw, nil, []config.ProjectionPartition{{
			Name: "areas", Semantics: "exclusive", Members: []string{"math", "law", "health"}, Default: "health",
		}})
		var words []string
		for _, word := range []string{"alpha", "beta", "gamma"} {
			if draw.IntN(2) == 0 {
				words = append(words, word)
			}
		}
		text := strings.Join(words, " ") + pick(draw, " please", strings.Repeat(" padding", 100))
		evaluate := func(choice *DecisionChoice) (*SignalResults, int) {
			decider.seed, decider.asked = seed, make(map[string]bool)
			results, err := classifier.EvaluateAllSignalsWithHeaders(SignalEvaluationInput{Text: text, ContextText: text, CurrentUserText: text, Choice: choice})
			require.NoError(t, err)
			return results, len(decider.asked)
		}
		all, questions := evaluate(nil)
		some, left := evaluate(&DecisionChoice{Candidates: cfg.Decisions})
		open := some.Open
		if open == nil {
			open = cfg.Decisions
		}
		at := fmt.Sprintf("seed %d, %q, strategy %s, decisions %+v", seed, text, cfg.Strategy, cfg.Decisions)

		want, wantErr := decide(all, cfg.Decisions)
		if wantErr != nil {
			if want, wantErr = decide(all, open); wantErr == nil {
				spared++
			}
		}
		got, err := decide(some, open)
		require.Equal(t, wantErr, err, at)
		require.Equal(t, decisionAndCategory(want), decisionAndCategory(got), at)
		for name, value := range some.ProjectionScores {
			require.InDelta(t, all.ProjectionScores[name], value, 1e-9, "%s: score %s", at, name)
		}
		for _, name := range some.MatchedDomainRules {
			require.Contains(t, all.MatchedDomainRules, name, at)
		}
		require.LessOrEqual(t, left, questions, at)
		if left < questions {
			fewer++
		}
		if left == 0 && questions > 0 {
			unasked++
		}
	}
	t.Logf("%d runs: %d asked less, %d of them nothing, and %d were spared a failure", runs, fewer, unasked, spared)
	require.Greater(t, unasked, runs/20)
	require.Greater(t, fewer, unasked)
	require.Positive(t, spared)
}

func decisionAndCategory(result *decision.DecisionResult) string {
	if result == nil {
		return "none"
	}
	category := decision.MatchedDomainName(result.MatchedRules)
	return result.Decision.Name + " " + category
}

func rule(leaves ...config.RuleNode) config.RuleNode {
	return config.RuleNode{Operator: "AND", OnUnknown: config.RuleOnUnknownNoMatch, Conditions: leaves}
}

func guardOn(leaf config.RuleNode) []config.DecisionPlugin {
	return []config.DecisionPlugin{{Type: config.DecisionPluginResponseGuard, Configuration: config.MustStructuredPayload(config.ResponseGuardPluginConfig{
		Rules: []config.ResponseGuardRule{{When: rule(leaf), Action: config.ResponseGuardBlock}},
	})}}
}

// Three decisions, by rank: word on a keyword, sure on a model's answer, and
// the catch-all rest. A request that says the word takes word whatever a model
// says of it, so it asks nothing, unless something else reads an answer.
func TestAQuestionIsAskedForWhatReadsItsAnswer(t *testing.T) {
	alpha, sure := config.RuleNode{Type: "keyword", Name: "alpha"}, config.RuleNode{Type: "systemone", Name: "sure"}
	urgent, effort := config.RuleNode{Type: "systemone", Name: "urgent"}, "effort"
	policy := func(cfg *config.RouterConfig, input *SignalEvaluationInput) {
		enabled := true
		cfg.RouterLearning.Protection.SessionPolicy = &config.SessionPolicyConfig{Enabled: &enabled, Questions: config.SessionPolicyQuestions{Complexity: &effort}}
		input.Choice.Instruction = true
	}
	otherText := func(_ *config.RouterConfig, input *SignalEvaluationInput) { input.Text = "please" }
	word, noWord := []string{"word"}, []string{"sure", "rest"}
	type edit = func(*config.RouterConfig, *SignalEvaluationInput)
	for name, tc := range map[string]struct {
		edits []edit
		asked []string
		open  []string
	}{
		"the word settles it": {open: word},
		"without the word":    {edits: []edit{otherText}, asked: []string{"systemone:sure"}, open: noWord},
		"a question above the word": {
			edits: []edit{func(cfg *config.RouterConfig, _ *SignalEvaluationInput) { cfg.Decisions[1].Priority = 30 }},
			asked: []string{"systemone:sure"}, open: []string{"word", "sure"},
		},
		"a question of the word's rank": {
			edits: []edit{func(cfg *config.RouterConfig, _ *SignalEvaluationInput) { cfg.Decisions[1].Priority = 20 }},
			asked: []string{"systemone:sure"}, open: []string{"word", "sure", "rest"},
		},
		"how sure a match of that rank is": {
			edits: []edit{func(cfg *config.RouterConfig, _ *SignalEvaluationInput) {
				cfg.Decisions[0].Rules, cfg.Decisions[1].Priority = config.RuleNode{Operator: "OR", Conditions: []config.RuleNode{alpha, urgent}}, 20
			}},
			asked: []string{"systemone:sure", "systemone:urgent"}, open: []string{"word", "sure", "rest"},
		},
		"a question in an earlier tier": {
			edits: []edit{func(cfg *config.RouterConfig, _ *SignalEvaluationInput) { cfg.Decisions[0].Tier = 1 }},
			asked: []string{"systemone:sure"}, open: noWord,
		},
		"a question in a later tier, ranked by confidence": {
			edits: []edit{func(cfg *config.RouterConfig, _ *SignalEvaluationInput) {
				cfg.Strategy, cfg.Decisions[1].Tier, cfg.Decisions[2].Tier = config.RoutingStrategyConfidence, 1, 1
			}},
			open: word,
		},
		"ranked by confidence": {
			edits: []edit{func(cfg *config.RouterConfig, _ *SignalEvaluationInput) {
				cfg.Strategy = config.RoutingStrategyConfidence
			}},
			asked: []string{"systemone:sure"}, open: []string{"word", "sure", "rest"},
		},
		"a long text is read beside the call": {
			edits: []edit{func(_ *config.RouterConfig, input *SignalEvaluationInput) {
				input.Text += strings.Repeat(" padding", factsFirstBytes/8)
			}},
			asked: []string{"systemone:sure"}, open: []string{"word", "sure", "rest"},
		},
		"a long history that no rule reads": {
			edits: []edit{func(_ *config.RouterConfig, input *SignalEvaluationInput) {
				input.PriorUserMessages = []string{strings.Repeat("padding ", factsFirstBytes/8)}
			}},
			open: word,
		},
		"nobody asks about a first turn's relation": {
			edits: []edit{func(cfg *config.RouterConfig, _ *SignalEvaluationInput) {
				cfg.Decisions[1] = config.Decision{Name: "again", Priority: 30, Rules: rule(config.RuleNode{Type: "turn_relation", Name: "same"})}
			}},
			open: word,
		},
		"the guard of the decision reads one": {
			edits: []edit{func(cfg *config.RouterConfig, _ *SignalEvaluationInput) { cfg.Decisions[0].Plugins = guardOn(urgent) }},
			asked: []string{"systemone:urgent"}, open: word,
		},
		"the guard of a decision that lost": {
			edits: []edit{func(cfg *config.RouterConfig, _ *SignalEvaluationInput) { cfg.Decisions[1].Plugins = guardOn(urgent) }},
			open:  word,
		},
		"the default guard when no decision may match": {
			edits: []edit{otherText, func(cfg *config.RouterConfig, _ *SignalEvaluationInput) {
				cfg.Decisions, cfg.DefaultPlugins = cfg.Decisions[:1], guardOn(urgent)
			}},
			asked: []string{"systemone:urgent"}, open: []string{},
		},
		"the default guard when one matches": {
			edits: []edit{func(cfg *config.RouterConfig, _ *SignalEvaluationInput) { cfg.DefaultPlugins = guardOn(urgent) }},
			open:  word,
		},
		"memory reads whether it asks for facts": {
			edits: []edit{func(cfg *config.RouterConfig, _ *SignalEvaluationInput) {
				cfg.Decisions[0].Plugins = []config.DecisionPlugin{{Type: config.DecisionPluginContext, Configuration: config.MustStructuredPayload(
					config.ContextPluginConfig{Enabled: true, Sources: []config.ContextSource{{Type: config.ContextSourceMemory}}},
				)}}
				cfg.Decisions[1].Rules = rule(config.RuleNode{Type: "fact_check", Name: "needs_fact_check"})
			}},
			asked: []string{"preset:fact_check"}, open: word,
		},
		"a domain is the category to select by": {
			edits: []edit{func(cfg *config.RouterConfig, _ *SignalEvaluationInput) {
				cfg.Decisions[0].Rules = config.RuleNode{Operator: "OR", Conditions: []config.RuleNode{alpha, {Type: "domain", Name: "math"}}}
			}},
			asked: []string{"preset:domain"}, open: word,
		},
		"what makes a reading, when only the catch-all may match": {
			edits: []edit{otherText, func(cfg *config.RouterConfig, input *SignalEvaluationInput) {
				cfg.Decisions[0].Rules = rule(alpha, urgent)
				input.Choice.NoReading = &config.NoReadingPolicy{Action: config.NoReadingActionHold, Rules: []string{"urgent"}}
			}},
			asked: []string{"systemone:sure", "systemone:urgent"}, open: noWord,
		},
		"what makes a reading, when the policy names no question": {
			edits: []edit{otherText, func(cfg *config.RouterConfig, input *SignalEvaluationInput) {
				cfg.Decisions[0].Rules = rule(alpha, urgent)
				input.Choice.NoReading = &config.NoReadingPolicy{Action: config.NoReadingActionHold}
			}},
			asked: []string{"systemone:sure", "systemone:urgent"}, open: noWord,
		},
		"what makes a reading, when a decision matches": {
			edits: []edit{func(cfg *config.RouterConfig, input *SignalEvaluationInput) {
				input.Choice.NoReading = &config.NoReadingPolicy{Action: config.NoReadingActionHold}
			}},
			open: word,
		},
		"the session policy, of an instruction": {edits: []edit{policy}, asked: []string{"systemone:effort"}, open: word},
		"the session policy, of a tool turn": {
			edits: []edit{policy, func(_ *config.RouterConfig, input *SignalEvaluationInput) { input.Choice.Instruction = false }}, open: word,
		},
		"the session policy, of a side call": {
			edits: []edit{policy, func(_ *config.RouterConfig, input *SignalEvaluationInput) { input.Choice.SideCall = true }}, open: word,
		},
		"the session policy, of a side call it routes": {
			edits: []edit{policy, func(cfg *config.RouterConfig, input *SignalEvaluationInput) {
				input.Choice.SideCall, cfg.Decisions[0].SessionPolicy = true, &config.DecisionSessionPolicy{Mode: config.SessionPolicyModeApply}
			}},
			asked: []string{"systemone:effort"}, open: word,
		},
		"the fresh gate, of a side call it routes": {
			edits: []edit{policy, func(cfg *config.RouterConfig, input *SignalEvaluationInput) {
				input.Choice.SideCall, cfg.Decisions[0].SessionPolicy = true, &config.DecisionSessionPolicy{FreshGate: &config.DecisionFreshGate{}}
			}},
			asked: []string{"systemone:effort"}, open: word,
		},
	} {
		t.Run(name, func(t *testing.T) {
			decider := &seededDecider{seed: 1, asked: make(map[string]bool)}
			classifier := choiceTestClassifier(t, decider)
			cfg := classifier.Config
			cfg.Decisions = []config.Decision{
				{Name: "word", Priority: 20, Rules: rule(alpha)}, {Name: "sure", Priority: 10, Rules: rule(sure)}, {Name: "rest", Priority: 1},
			}
			input := SignalEvaluationInput{Text: "alpha please", Choice: &DecisionChoice{}}
			for _, edit := range tc.edits {
				edit(cfg, &input)
			}
			input.Choice.Candidates = cfg.Decisions
			results, err := classifier.EvaluateAllSignalsWithHeaders(input)
			require.NoError(t, err)

			asked := slices.Sorted(maps.Keys(decider.asked))
			require.Equal(t, tc.asked, asked)
			open := make([]string, 0, len(results.Open))
			for _, candidate := range results.Open {
				open = append(open, candidate.Name)
			}
			require.Equal(t, tc.open, open)
			for signal := range classifier.getUsedSignals() {
				if question, isQuestion := strings.CutPrefix(signal, "systemone:"); isQuestion {
					require.Equal(t, !decider.asked[signal], results.SkippedQuestions[question] == QuestionSettled, signal)
				}
			}
		})
	}
}

// A score or a partition that reads a question nobody asked has no value: it
// would be that of a request the model had answered with nothing.
func TestNothingIsDerivedFromAQuestionLeftOut(t *testing.T) {
	decider := &seededDecider{seed: 1, asked: make(map[string]bool)}
	classifier := choiceTestClassifier(t, decider)
	cfg := classifier.Config
	cfg.Projections.Partitions = []config.ProjectionPartition{{Name: "areas", Semantics: "exclusive", Members: []string{"math", "law", "health"}, Default: "health"}}
	cfg.Decisions = []config.Decision{
		{Name: "word", Priority: 20, Rules: rule(config.RuleNode{Type: "keyword", Name: "alpha"})},
		{Name: "risk", Priority: 10, Rules: rule(config.RuleNode{Type: "projection", Name: "both"}, config.RuleNode{Type: "domain", Name: "health"})},
	}
	evaluate := func(text string) *SignalResults {
		results, err := classifier.EvaluateAllSignalsWithHeaders(SignalEvaluationInput{Text: text, Choice: &DecisionChoice{Candidates: cfg.Decisions}})
		require.NoError(t, err)
		return results
	}
	settled := evaluate("alpha beta")
	require.Empty(t, decider.asked)
	require.Equal(t, map[string]float64{"words": 0.6}, settled.ProjectionScores)
	require.Equal(t, []string{"wordy"}, settled.MatchedProjectionRules)
	require.Empty(t, settled.MatchedDomainRules)

	open := evaluate("beta")
	require.Contains(t, decider.asked, "preset:domain")
	require.Contains(t, open.ProjectionScores, "sum")
}

// Who asks is known before anything is asked: a role that the request does not
// have rules its decision out, and a request without an identity asks nothing.
func TestTheRolesAreReadBeforeAModelIsAsked(t *testing.T) {
	decider := &seededDecider{seed: 1, asked: make(map[string]bool)}
	classifier := choiceTestClassifier(t, decider)
	cfg := classifier.Config
	cfg.RoleBindings = []config.RoleBinding{{Name: "staff", Role: "staff", Subjects: []config.Subject{{Kind: "User", Name: "ada"}}}}
	var err error
	classifier.authzClassifier, err = NewAuthzClassifier(cfg.RoleBindings)
	require.NoError(t, err)
	cfg.Decisions = []config.Decision{{Name: "staff", Rules: rule(config.RuleNode{Type: "systemone", Name: "sure"}, config.RuleNode{Type: "authz", Name: "staff"})}}
	for _, tc := range []struct {
		user  string
		asked int
		fails bool
	}{{user: "ada", asked: 1}, {user: "bob"}, {fails: true}} {
		decider.asked = make(map[string]bool)
		_, err := classifier.EvaluateAllSignalsWithHeaders(SignalEvaluationInput{
			Text: "please", Headers: map[string]string{classifier.authzUserIDHeader: tc.user}, Choice: &DecisionChoice{Candidates: cfg.Decisions},
		})
		require.Equal(t, tc.fails, err != nil, tc.user)
		require.Len(t, decider.asked, tc.asked, tc.user)
	}
}
