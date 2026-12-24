package recipesetup

import (
	"slices"
	"strings"
	"testing"
)

func TestSameModelToleratesSpellingButNotAnotherModel(t *testing.T) {
	same := [][2]string{
		{"Qwen/Qwen3.8-27B", "qwen/qwen3.8-27b"},
		{"gpt-4o", "gpt-4o-2024-08-06"},
		{"claude-sonnet-5-5", "claude-sonnet-5-5-20261001"},
		{"openai/gpt-4o", "gpt-4o"},
		{"models/gemini-3.5-flash", "gemini-3.5-flash"},
		{"llama3", "llama3:latest"},
	}
	for _, pair := range same {
		if !SameModel(pair[0], pair[1]) || !SameModel(pair[1], pair[0]) {
			t.Errorf("SameModel(%q, %q) = false, want true", pair[0], pair[1])
		}
	}
	different := [][2]string{
		{"google/gemma-4-26B-A4B-it", "deepseek/deepseek-v4.1-flash"},
		{"google/gemma-4-26B-A4B-it", "vllm-sr/auto"},
		{"vllm-sr/auto", "openrouter/auto"},
		{"gpt-4o", "gpt-4o-mini"},
		{"deepseek-v3", "deepseek-v2"},
		{"", "gpt-4o"},
	}
	for _, pair := range different {
		if SameModel(pair[0], pair[1]) {
			t.Errorf("SameModel(%q, %q) = true, want false", pair[0], pair[1])
		}
	}
}

// gatewayDraft is a source like a vLLM-SR gateway with unserved_models:
// route: it lists vllm-sr/auto and a decision model, and answers any name
// with a model of its own.
func gatewayDraft(tests ...TestResult) *Draft {
	return &Draft{
		Connections: []Connection{{ID: "gw", Name: "Gateway", Provider: "vllm", Models: []string{"vllm-sr/auto", "vllm-sr/d3-mini"}}},
		Tests:       tests,
	}
}

func routedTest(model string) TestResult {
	test := liveTest("gw", model, "chat_completions")
	test.ReplyModel, test.SelectedModel = "deepseek/deepseek-v4.1-flash", "deepseek/deepseek-v4.1-flash"
	return test
}

func TestAModelTheSourceDoesNotListIsNotLiveThoughItsTestCallAnswers(t *testing.T) {
	recipe := &RecipeDraft{Bindings: map[string]Binding{
		"fast.0": {Connection: "gw", Model: "vendor/fast", APIFormat: "chat_completions", Facts: agentFacts()},
	}}
	before := Evaluate(testDocument(), gatewayDraft(), recipe).Groups[0].Positions[0]
	if before.State != PositionNotOnSource || before.Listing != ListingNotListed {
		t.Fatalf("fast.0 before its test = %+v, want not_on_source", before)
	}
	readiness := Evaluate(testDocument(), gatewayDraft(routedTest("vendor/fast")), recipe)
	position := readiness.Groups[0].Positions[0]
	if position.State != PositionNotOnSource || position.AnsweredBy != "deepseek/deepseek-v4.1-flash" ||
		!strings.Contains(position.Detail, "answered by deepseek/deepseek-v4.1-flash") {
		t.Fatalf("fast.0 = %+v, want not_on_source, answered by the gateway's model", position)
	}
	if quick := decisionState(t, readiness, "quick"); quick.State != DecisionNotOnSource {
		t.Fatalf("quick = %+v, want not_on_source", quick)
	}
}

func TestAReplyFromAnotherModelFailsWhereTheSourceListsNothing(t *testing.T) {
	draft := gatewayDraft(routedTest("vendor/fast"))
	draft.Connections[0].Models = nil
	recipe := &RecipeDraft{Bindings: map[string]Binding{
		"fast.0": {Connection: "gw", Model: "vendor/fast", APIFormat: "chat_completions", Facts: agentFacts()},
	}}
	position := Evaluate(testDocument(), draft, recipe).Groups[0].Positions[0]
	if position.State != PositionFailing || position.Detail != "answered by deepseek/deepseek-v4.1-flash, not vendor/fast" {
		t.Fatalf("fast.0 = %+v, want failing: answered by another model", position)
	}
	silent := liveTest("gw", "vendor/fast", "chat_completions")
	silent.ReplyModel = ""
	draft.Tests = []TestResult{silent}
	if position := Evaluate(testDocument(), draft, recipe).Groups[0].Positions[0]; position.State != PositionFailing {
		t.Fatalf("fast.0 = %+v, want failing: nothing says which model answered", position)
	}
}

func TestAListedRoutingModelIsLiveAndSaysWhoAnswered(t *testing.T) {
	recipe := &RecipeDraft{Bindings: map[string]Binding{
		"fast.0": {Connection: "gw", Model: "vllm-sr/auto", APIFormat: "chat_completions", Facts: agentFacts()},
	}}
	position := Evaluate(testDocument(), gatewayDraft(routedTest("vllm-sr/auto")), recipe).Groups[0].Positions[0]
	if position.State != PositionLive || position.Listing != ListingListed || position.AnsweredBy == "" || position.Note == "" {
		t.Fatalf("fast.0 = %+v, want live, with who answered", position)
	}
}

func TestAnUnlistedModelThatAnswersAsItselfIsAccepted(t *testing.T) {
	recipe := &RecipeDraft{Bindings: map[string]Binding{
		"fast.0": {Connection: "gw", Model: "claude-sonnet-5-5", APIFormat: "chat_completions", Facts: agentFacts()},
	}}
	test := liveTest("gw", "claude-sonnet-5-5", "chat_completions")
	test.ReplyModel = "claude-sonnet-5-5-20261001"
	position := Evaluate(testDocument(), gatewayDraft(test), recipe).Groups[0].Positions[0]
	if position.State != PositionLive || !strings.Contains(position.Note, "answered as claude-sonnet-5-5") {
		t.Fatalf("fast.0 = %+v, want live: the source answered as the model", position)
	}
}

func TestASourceModelNamedLikeTheRecipeIsLeftOutOfItsNames(t *testing.T) {
	doc := testDocument()
	doc.Recipe.ModelNames = []string{"vllm-sr/coding", "vllm-sr/auto"}
	vision := agentFacts()
	vision.Capabilities = append(vision.Capabilities, "vision")
	bindings := map[string]Binding{}
	for _, slot := range []string{"fast.0", "general.0", "strong.0", "vision.0", "jury.0"} {
		bindings[slot] = Binding{Connection: "gw", Model: "vllm-sr/auto", APIFormat: "chat_completions", Facts: vision}
	}
	bindings["jury.1"] = Binding{Connection: "gw", Model: "vllm-sr/d3-mini", APIFormat: "chat_completions", Facts: vision}
	test := routedTest("vllm-sr/auto")
	test.Image = &ProbeOutcome{OK: true}
	other := liveTest("gw", "vllm-sr/d3-mini", "chat_completions")
	readiness := Evaluate(doc, gatewayDraft(test, other), &RecipeDraft{Bindings: bindings})
	if !readiness.CanActivate {
		t.Fatalf("readiness = %+v, want activatable", readiness)
	}
	if !slices.Equal(readiness.Published, []string{"vllm-sr/coding"}) || len(readiness.NameClashes) != 1 ||
		readiness.NameClashes[0] != (NameClash{Name: "vllm-sr/auto", Connection: "gw", Model: "vllm-sr/auto"}) {
		t.Fatalf("published %v, clashes %+v; want vllm-sr/coding and the clash on vllm-sr/auto", readiness.Published, readiness.NameClashes)
	}
	names := ConfigModelNames(LiveBindings(readiness))
	for key, name := range names {
		if slices.Contains(doc.Recipe.ModelNames, name) {
			t.Fatalf("model %s is named %q, a name the recipe publishes", key, name)
		}
	}
	if names[ModelKey(bindings["fast.0"])] != "gw/vllm-sr/auto" {
		t.Fatalf("names = %v, want gw/vllm-sr/auto", names)
	}

	// Taking every name the recipe has blocks activation, in plain words.
	doc.Recipe.ModelNames = []string{"vllm-sr/auto"}
	blocked := Evaluate(doc, gatewayDraft(test, other), &RecipeDraft{Bindings: bindings})
	if blocked.CanActivate || len(blocked.Published) != 0 || !strings.Contains(blocked.Blocker, "Every name") {
		t.Fatalf("readiness = %+v, want activation blocked with a reason", blocked)
	}
}

func TestTheSameModelInTwoFormatsGetsTwoNames(t *testing.T) {
	live := []Binding{
		{Connection: "gw", Model: "m", APIFormat: "messages"},
		{Connection: "gw", Model: "m", APIFormat: "chat_completions"},
	}
	names := ConfigModelNames(live)
	if len(names) != 2 || names[ModelKey(live[1])] != "gw/m" || names[ModelKey(live[0])] != "gw-messages/m" {
		t.Fatalf("names = %v", names)
	}
}

func TestNoConnectionTakesTheRoutersNamespace(t *testing.T) {
	draft := &Draft{}
	if id := draft.NewConnectionID("vLLM-SR"); id != "vllm-sr-source" {
		t.Fatalf("NewConnectionID(vLLM-SR) = %q, want vllm-sr-source", id)
	}
}
