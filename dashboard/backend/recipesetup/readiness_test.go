package recipesetup

import (
	"testing"
)

// testDocument is a small recipe: a ladder of three levels, a vision pool, a
// pool whose algorithm compares two candidates, and a refusal.
func testDocument() *Document {
	agent := Needs{Tools: true, ContextWindow: 131072}
	return &Document{
		Schema: DocumentSchema,
		Recipe: RecipeInfo{ID: "coding", Title: "Coding", Version: "1.0.0", Entrypoint: "vllm-sr/coding"},
		Groups: []Group{
			{ID: "fast", Kind: GroupLevel, Title: "Fast", Positions: []Recommendation{{Model: "vendor/fast"}}, Needs: agent},
			{ID: "general", Kind: GroupLevel, Title: "General", Positions: []Recommendation{{Model: "vendor/general"}, {Model: "other/general"}}, Needs: agent},
			{ID: "strong", Kind: GroupLevel, Title: "Strong", Positions: []Recommendation{{Model: "vendor/strong"}}, Needs: agent},
			{ID: "vision", Kind: GroupPool, Title: "Vision", Positions: []Recommendation{{Model: "vendor/general"}}, Needs: Needs{ImageInput: true}},
			{ID: "jury", Kind: GroupPool, Title: "Jury", Positions: []Recommendation{{Model: "vendor/strong"}, {Model: "other/general"}}, Needs: agent},
		},
		Decisions: []Decision{
			{Name: "quick", Kind: DecisionFresh, Steps: []Step{{Group: "fast", Slots: []string{"fast"}, Effort: "low", Needs: agent}}},
			{Name: "implement", Kind: DecisionFresh, Steps: []Step{{Group: "general", Slots: []string{"general", "general.1"}, Effort: "high", Needs: agent}}},
			{Name: "escalate", Kind: DecisionMoves, Steps: []Step{
				{Group: "fast", Slots: []string{"fast"}, Needs: agent},
				{Group: "general", Slots: []string{"general", "general.1"}, Effort: "high", Needs: agent},
				{Group: "strong", Slots: []string{"strong"}, Effort: "high", Needs: agent},
			}},
			{Name: "pictures", Kind: DecisionPool, Steps: []Step{{Group: "vision", Slots: []string{"vision.0"}, Needs: Needs{ImageInput: true}}}},
			{Name: "compare", Kind: DecisionPool, Minimum: 2, Steps: []Step{{Group: "jury", Slots: []string{"jury.0", "jury.1"}, Needs: agent}}},
			{Name: "refuse", Kind: DecisionBlocks},
		},
	}
}

// liveTest is a passing test call whose reply names the model asked for.
func liveTest(connection, model, format string) TestResult {
	return TestResult{
		Connection: connection, Model: model, APIFormat: format, OK: true,
		Reply: ProbeOutcome{OK: true}, Tools: &ProbeOutcome{OK: true}, ReplyModel: model,
	}
}

func agentFacts() ModelFacts {
	return ModelFacts{ContextWindowSize: 200000, Capabilities: []string{"chat", "tools"}}
}

func decisionState(t *testing.T, readiness Readiness, name string) DecisionReadiness {
	t.Helper()
	for _, decision := range readiness.Decisions {
		if decision.Name == name {
			return decision
		}
	}
	t.Fatalf("decision %q missing from readiness", name)
	return DecisionReadiness{}
}

func TestNothingBoundLeavesEveryModelDecisionWaitingAndTheRefusalExempt(t *testing.T) {
	readiness := Evaluate(testDocument(), &Draft{}, nil)
	if readiness.Total != 5 || readiness.Exempt != 1 || readiness.Ready != 0 || readiness.CanActivate {
		t.Fatalf("readiness = %+v, want 0 of 5 ready, 1 exempt, not activatable", readiness)
	}
	if got := decisionState(t, readiness, "refuse").State; got != DecisionExempt {
		t.Fatalf("refuse = %s, want exempt", got)
	}
	if got := decisionState(t, readiness, "implement"); got.State != DecisionNeedsModel || got.Reason == "" {
		t.Fatalf("implement = %+v, want needs_model with a reason", got)
	}
}

func TestAFailoverServesAStepWhoseFirstChoiceIsUnbound(t *testing.T) {
	draft := &Draft{
		Connections: []Connection{{ID: "gw", Provider: "openai-compatible"}},
		Tests:       []TestResult{liveTest("gw", "general-b", "chat_completions")},
	}
	recipe := &RecipeDraft{Bindings: map[string]Binding{
		"general.1": {Connection: "gw", Model: "general-b", APIFormat: "chat_completions", Facts: agentFacts()},
	}}
	readiness := Evaluate(testDocument(), draft, recipe)
	implement := decisionState(t, readiness, "implement")
	if implement.State != DecisionReady || implement.Live != 1 {
		t.Fatalf("implement = %+v, want ready on its failover", implement)
	}
	escalate := decisionState(t, readiness, "escalate")
	if escalate.State != DecisionReady {
		t.Fatalf("escalate = %+v, want ready with one live rung", escalate)
	}
	skipped := 0
	for _, step := range escalate.Steps {
		if step.Skipped {
			skipped++
		}
	}
	if skipped != 2 {
		t.Fatalf("escalate skipped %d steps, want the 2 unbound rungs skipped", skipped)
	}
}

func TestADecisionWithOneLiveModelIsReadyAndWarnedOfNoFallback(t *testing.T) {
	draft := &Draft{
		Connections: []Connection{{ID: "gw", Provider: "openai-compatible"}},
		Tests: []TestResult{
			liveTest("gw", "fast-a", "chat_completions"),
			liveTest("gw", "general-a", "chat_completions"),
			liveTest("gw", "general-b", "chat_completions"),
		},
	}
	recipe := &RecipeDraft{Bindings: map[string]Binding{
		"fast.0":    {Connection: "gw", Model: "fast-a", APIFormat: "chat_completions", Facts: agentFacts()},
		"general.0": {Connection: "gw", Model: "general-a", APIFormat: "chat_completions", Facts: agentFacts()},
		"general.1": {Connection: "gw", Model: "general-b", APIFormat: "chat_completions", Facts: agentFacts()},
	}}
	readiness := Evaluate(testDocument(), draft, recipe)
	if quick := decisionState(t, readiness, "quick"); quick.State != DecisionReady || !quick.SingleModel {
		t.Fatalf("quick = %+v, want ready on its one model, warned", quick)
	}
	if implement := decisionState(t, readiness, "implement"); implement.Live != 2 || implement.SingleModel {
		t.Fatalf("implement = %+v, want two live models and no warning", implement)
	}
	if escalate := decisionState(t, readiness, "escalate"); escalate.SingleModel {
		t.Fatalf("escalate = %+v, want no warning across its rungs' three models", escalate)
	}
	if refuse := decisionState(t, readiness, "refuse"); refuse.SingleModel {
		t.Fatalf("refuse = %+v, want no warning on an exempt decision", refuse)
	}
	if pictures := decisionState(t, readiness, "pictures"); pictures.State == DecisionReady || pictures.SingleModel {
		t.Fatalf("pictures = %+v, want not ready and no warning", pictures)
	}
	if readiness.SingleModel != 1 {
		t.Fatalf("single_model = %d, want 1 (quick)", readiness.SingleModel)
	}
}

func TestABoundModelCountsOnlyOnceItsTestCallPasses(t *testing.T) {
	draft := &Draft{Connections: []Connection{{ID: "gw", Provider: "openai-compatible"}}}
	recipe := &RecipeDraft{Bindings: map[string]Binding{
		"fast.0": {Connection: "gw", Model: "small", APIFormat: "chat_completions", Facts: agentFacts()},
	}}
	if got := decisionState(t, Evaluate(testDocument(), draft, recipe), "quick").State; got != DecisionUntested {
		t.Fatalf("quick before a test = %s, want untested", got)
	}
	draft.RecordTest(TestResult{
		Connection: "gw", Model: "small", APIFormat: "chat_completions",
		Reply: ProbeOutcome{Code: "provider_rejected", Message: "Provider inference returned HTTP 401."},
	})
	if got := decisionState(t, Evaluate(testDocument(), draft, recipe), "quick").State; got != DecisionFailing {
		t.Fatalf("quick after a failed test = %s, want failing", got)
	}
	draft.RecordTest(liveTest("gw", "small", "chat_completions"))
	if got := decisionState(t, Evaluate(testDocument(), draft, recipe), "quick").State; got != DecisionReady {
		t.Fatalf("quick after a passing test = %s, want ready", got)
	}
}

func TestAModelWithoutImageInputDoesNotServeTheVisionPool(t *testing.T) {
	draft := &Draft{
		Connections: []Connection{{ID: "gw", Provider: "openai-compatible"}},
		Tests:       []TestResult{liveTest("gw", "text-only", "chat_completions")},
	}
	recipe := &RecipeDraft{Bindings: map[string]Binding{
		"vision.0": {Connection: "gw", Model: "text-only", APIFormat: "chat_completions", Facts: agentFacts()},
	}}
	readiness := Evaluate(testDocument(), draft, recipe)
	if got := decisionState(t, readiness, "pictures").State; got != DecisionLacks {
		t.Fatalf("pictures = %s, want lacks_capability", got)
	}
	draft.RecordTest(TestResult{
		Connection: "gw", Model: "text-only", APIFormat: "chat_completions", OK: true,
		Reply: ProbeOutcome{OK: true}, Image: &ProbeOutcome{OK: true}, ReplyModel: "text-only",
	})
	if got := decisionState(t, Evaluate(testDocument(), draft, recipe), "pictures").State; got != DecisionReady {
		t.Fatalf("pictures after its image probe passed = %s, want ready", got)
	}
}

func TestAPoolThatComparesCandidatesNeedsItsMinimumOfDistinctModels(t *testing.T) {
	draft := &Draft{
		Connections: []Connection{{ID: "gw", Provider: "openai-compatible"}},
		Tests:       []TestResult{liveTest("gw", "big", "chat_completions"), liveTest("gw", "mid", "chat_completions")},
	}
	recipe := &RecipeDraft{Bindings: map[string]Binding{
		"jury.0": {Connection: "gw", Model: "big", APIFormat: "chat_completions", Facts: agentFacts()},
	}}
	compare := decisionState(t, Evaluate(testDocument(), draft, recipe), "compare")
	if compare.State == DecisionReady || compare.Needed != 2 || compare.Live != 1 {
		t.Fatalf("compare with one jury model = %+v, want 1 of 2 and not ready", compare)
	}
	recipe.Bindings["jury.1"] = Binding{Connection: "gw", Model: "big", APIFormat: "chat_completions", Facts: agentFacts()}
	if got := decisionState(t, Evaluate(testDocument(), draft, recipe), "compare"); got.Live != 1 {
		t.Fatalf("the same model in both positions counts %d times, want once", got.Live)
	}
	recipe.Bindings["jury.1"] = Binding{Connection: "gw", Model: "mid", APIFormat: "chat_completions", Facts: agentFacts()}
	if got := decisionState(t, Evaluate(testDocument(), draft, recipe), "compare").State; got != DecisionReady {
		t.Fatalf("compare with two distinct models = %s, want ready", got)
	}
}

func TestEveryModelDecisionLiveAllowsActivation(t *testing.T) {
	connection := "gw"
	draft := &Draft{Connections: []Connection{{ID: connection, Provider: "openai-compatible"}}}
	vision := agentFacts()
	vision.Capabilities = append(vision.Capabilities, "vision")
	recipe := &RecipeDraft{Bindings: map[string]Binding{
		"fast.0":    {Connection: connection, Model: "small", APIFormat: "chat_completions", Facts: agentFacts()},
		"general.0": {Connection: connection, Model: "mid", APIFormat: "chat_completions", Facts: vision},
		"strong.0":  {Connection: connection, Model: "big", APIFormat: "messages", Facts: agentFacts()},
		"vision.0":  {Connection: connection, Model: "mid", APIFormat: "chat_completions", Facts: vision},
		"jury.0":    {Connection: connection, Model: "big", APIFormat: "messages", Facts: agentFacts()},
		"jury.1":    {Connection: connection, Model: "mid", APIFormat: "chat_completions", Facts: vision},
	}}
	for _, model := range []struct{ id, format string }{{"small", "chat_completions"}, {"mid", "chat_completions"}, {"big", "messages"}} {
		draft.RecordTest(liveTest(connection, model.id, model.format))
	}
	readiness := Evaluate(testDocument(), draft, recipe)
	if !readiness.CanActivate || readiness.Ready != 5 {
		t.Fatalf("readiness = %+v, want all 5 model decisions ready", readiness)
	}
}

func TestASmallContextWindowWarnsButStillServes(t *testing.T) {
	draft := &Draft{
		Connections: []Connection{{ID: "local", Provider: "vllm"}},
		Tests:       []TestResult{liveTest("local", "qwen", "chat_completions")},
	}
	small := ModelFacts{ContextWindowSize: 32768, Capabilities: []string{"tools"}}
	recipe := &RecipeDraft{Bindings: map[string]Binding{
		"fast.0": {Connection: "local", Model: "qwen", APIFormat: "chat_completions", Facts: small},
	}}
	readiness := Evaluate(testDocument(), draft, recipe)
	position := readiness.Groups[0].Positions[0]
	if position.State != PositionLive || len(position.Warnings) != 1 {
		t.Fatalf("fast.0 = %+v, want live with one context warning", position)
	}
}

func TestAFailedToolProbeOutweighsDeclaredTools(t *testing.T) {
	draft := &Draft{
		Connections: []Connection{{ID: "gw", Provider: "openai-compatible"}},
		Tests: []TestResult{{
			Connection: "gw", Model: "m", APIFormat: "chat_completions", Reply: ProbeOutcome{OK: true},
			Tools: &ProbeOutcome{Code: "no_tool_call"}, ReplyModel: "m",
		}},
	}
	recipe := &RecipeDraft{Bindings: map[string]Binding{
		"fast.0": {Connection: "gw", Model: "m", APIFormat: "chat_completions", Facts: agentFacts()},
	}}
	position := Evaluate(testDocument(), draft, recipe).Groups[0].Positions[0]
	if position.State != PositionLacks || position.Missing[0] != "tools" {
		t.Fatalf("fast.0 = %+v, want lacks_capability for tools despite declaring them", position)
	}
}

func TestAModelWithAnUnknownContextWindowCannotServe(t *testing.T) {
	draft := &Draft{
		Connections: []Connection{{ID: "local", Provider: "vllm"}},
		Tests:       []TestResult{liveTest("local", "custom", "chat_completions")},
	}
	recipe := &RecipeDraft{Bindings: map[string]Binding{
		"fast.0": {Connection: "local", Model: "custom", APIFormat: "chat_completions", Facts: ModelFacts{Capabilities: []string{"tools"}}},
	}}
	position := Evaluate(testDocument(), draft, recipe).Groups[0].Positions[0]
	if position.State != PositionLacks || len(position.Missing) != 1 || position.Missing[0] != "context_window" {
		t.Fatalf("fast.0 = %+v, want lacks_capability for its context window", position)
	}
}

func TestParseSlotReadsABareGroupAsItsFirstPosition(t *testing.T) {
	cases := map[string]Slot{"general": {Group: "general"}, "general.1": {Group: "general", Index: 1}, "vision.0": {Group: "vision"}}
	for raw, want := range cases {
		got, err := ParseSlot(raw)
		if err != nil || got != want {
			t.Fatalf("ParseSlot(%q) = %+v, %v; want %+v", raw, got, err, want)
		}
	}
	for _, bad := range []string{"", ".1", "general.x", "general.-1"} {
		if _, err := ParseSlot(bad); err == nil {
			t.Fatalf("ParseSlot(%q) accepted a bad slot", bad)
		}
	}
}

func TestDocumentValidateRefusesAStepOnAnUnknownGroup(t *testing.T) {
	doc := testDocument()
	if err := doc.Validate(); err != nil {
		t.Fatalf("valid document rejected: %v", err)
	}
	doc.Decisions[0].Steps[0].Group = "missing"
	if err := doc.Validate(); err == nil {
		t.Fatal("a step on an unknown group was accepted")
	}
}
