package extproc

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// handoffConfig hands a plan's tool loop from strong to fast after three tool
// turns, and back after two failures in a row.
func handoffConfig(handoff string) string {
	cfg := agentSessionConfig("{previous_turns: 2}", "{enabled: true, hold_decision_on_tool_turns: true}")
	return strings.Replace(cfg, "        modelRefs: [{model: strong}]\n",
		"        modelRefs: [{model: strong}, {model: fast}]\n        handoff: "+handoff+"\n", 1)
}

const testHandoff = "{to: fast, after_tool_turns: 3, return_after_failures: 2}"

// step is one tool turn of a loop: a call and its result, or twice the same at
// once.
type step struct {
	tool, command, output string
	failed, twice         bool
}

// The scratch tests and scripts a model asks the code with before it changes it.
const (
	scratchTest   = "mkdir -p tests/tmp && cat > tests/tmp/probe.test.ts <<'E'\nx\nE\nnpx vitest run tests/tmp"
	scratchScript = "cat > a.mjs <<'E'\nx\nE\nnode a.mjs"
	editScript    = "python3 - <<'E'\np = 'src/a.ts'\nopen(p, 'w').write(s)\nE"
)

func bash(command string) step { return step{tool: "Bash", command: command, output: "ok"} }
func edit() step               { return step{tool: "Edit", output: "edited"} }
func failing(s step) step      { s.failed = true; return s }

// loop is a conversation: an instruction and the tool turns after it.
func loop(messages []map[string]any, instruction string, steps ...step) []map[string]any {
	return appendToolSteps(append(slices.Clone(messages), agentUserText(instruction)), steps...)
}

func appendToolSteps(messages []map[string]any, steps ...step) []map[string]any {
	for _, s := range steps {
		id := fmt.Sprintf("t%d", len(messages))
		calls := []map[string]any{{"type": "tool_use", "id": id, "name": s.tool, "input": map[string]any{"command": s.command}}}
		results := []map[string]any{{"type": "tool_result", "tool_use_id": id, "content": s.output, "is_error": s.failed}}
		if s.twice {
			calls = append(calls, map[string]any{"type": "tool_use", "id": id + "b", "name": s.tool, "input": map[string]any{"command": s.command}})
			results = append(results, map[string]any{"type": "tool_result", "tool_use_id": id + "b", "content": s.output})
		}
		messages = append(messages, map[string]any{"role": "assistant", "content": calls}, map[string]any{"role": "user", "content": results})
	}
	return messages
}

// run routes the instruction and then every tool turn after it, as an agent
// sends them, and returns the model and ladder move of each request.
func run(t *testing.T, router *OpenAIRouter, session string, before []map[string]any, instruction string, steps ...step) (string, []agentTurn) {
	t.Helper()
	var models []string
	var turns []agentTurn
	for n := 0; n <= len(steps); n++ {
		turn := routeAgentTurn(t, router, session, loop(before, instruction, steps[:n]...))
		label := turn.model
		if turn.ctx.ladderMove == headers.LadderMoveHandoff || turn.ctx.ladderMove == headers.LadderMoveReturn {
			label += "(" + turn.ctx.ladderMove + ")"
		}
		models, turns = append(models, label), append(turns, turn)
	}
	return strings.Join(models, " "), turns
}

func handoffRouter(t *testing.T, handoff string, roles ...string) (*OpenAIRouter, *scriptedRoles) {
	t.Helper()
	resetHeldFailoversForTesting()
	t.Cleanup(resetHeldFailoversForTesting)
	return agentSessionRouter(t, handoffConfig(handoff), roles...)
}

// The loop goes to the handoff's model once the work was edited in two tool
// turns and something ran after that, no sooner than its tool turns say, and
// stays there without another decision call; the next instruction starts from
// the model the first was decided on.
func TestAToolLoopIsHandedOverOnceTheWorkIsUnderWay(t *testing.T) {
	router, decider := handoffRouter(t, testHandoff, "plan", "keep")
	steps := []step{edit(), edit(), bash("go test ./..."), bash("cat a.go"), bash("go vet ./...")}
	got, turns := run(t, router, "s1", nil, "Plan and make the cache migration.", steps...)
	if want := "strong strong strong fast(handoff) fast fast"; got != want {
		t.Fatalf("the loop ran on %q, want %q", got, want)
	}
	if decider.calls() != 1 {
		t.Errorf("%d decision calls, want the instruction's one", decider.calls())
	}
	replay := buildReplayLearningDiagnostics(turns[3].ctx)
	if replay == nil || replay.Protection == nil || replay.Protection.Reason != plannedHandoffReason {
		t.Errorf("Replay must record the handoff: %+v", replay)
	}
	if turns[4].ctx.ladderMove != headers.LadderMoveHold {
		t.Errorf("the turn after the handoff is %q", turns[4].ctx.ladderMove)
	}
	before := append(loop(nil, "Plan and make the cache migration.", steps...), agentAssistantText("Done."))
	if next := routeAgentTurn(t, router, "s1", append(before, agentUserText("Good, go on."))); next.decision != "keep" || next.model != "strong" {
		t.Errorf("the next instruction keeps %s (%s), want the model the last was decided on", next.model, next.decision)
	}
}

// What keeps a loop where it is: too few turns, a change that has not begun,
// nothing run since, a failure now, a failing test, or no handoff at all.
func TestAToolLoopStaysUntilItsWorkIsUnderWay(t *testing.T) {
	failedTests := step{tool: "Bash", command: "pytest", output: "==== 2 failed, 10 passed in 0.12s ===="}
	passedTests := step{tool: "Bash", command: "pytest", output: "==== 12 passed in 0.12s ===="}
	for name, tt := range map[string]struct {
		handoff string
		steps   []step
		want    string
	}{
		"too few turns":              {testHandoff, []step{edit(), bash("sed -i s/a/b/ a.go && go test ./...")}, "strong strong strong"},
		"nothing edited":             {testHandoff, []step{bash("ls"), bash("cat a.go"), bash("go test ./..."), bash("rg x")}, "strong strong strong strong strong"},
		"patch previews":             {testHandoff, []step{bash("git apply --check fix.patch"), bash("patch --dry-run <fix.patch"), bash("go test ./...")}, "strong strong strong strong"},
		"patches applied":            {testHandoff, []step{bash("git apply a.patch"), bash("patch <b.patch"), bash("go test ./...")}, "strong strong strong fast(handoff)"},
		"a branch, then the change":  {testHandoff, []step{bash("cat a.go && git checkout -b feat/x"), bash("go test ./..."), edit(), edit(), bash("go test ./...")}, "strong strong strong strong strong fast(handoff)"},
		"one edit":                   {testHandoff, []step{edit(), bash("go test ./..."), bash("go test ./..."), bash("cat a.go")}, "strong strong strong strong strong"},
		"both edits failed":          {testHandoff, []step{failing(edit()), failing(edit()), bash("go test ./...")}, "strong strong strong strong"},
		"retry after failed edit":    {testHandoff, []step{edit(), failing(edit()), bash("go test ./..."), edit(), bash("go test ./...")}, "strong strong strong strong strong fast(handoff)"},
		"failed edit and run":        {testHandoff, []step{edit(), failing(bash("sed -i s/a/b/ a.go && go test ./...")), bash("cat a.go")}, "strong strong strong strong"},
		"two edits at once":          {testHandoff, []step{{tool: "Edit", output: "edited", twice: true}, bash("go test ./..."), bash("go test ./..."), bash("cat a.go")}, "strong strong strong strong strong"},
		"run before the second edit": {testHandoff, []step{edit(), bash("go test ./... && sed -i s/a/b/ a.go"), bash("cat a.go"), bash("cat b.go")}, "strong strong strong strong strong"},
		"scratch tests":              {testHandoff, []step{bash(scratchTest), bash(scratchTest), bash(scratchTest), bash("npm test")}, "strong strong strong strong strong"},
		"scratch scripts":            {testHandoff, []step{bash(scratchScript), bash(scratchScript), bash(scratchScript), bash("npm test")}, "strong strong strong strong strong"},
		"nothing run since":          {testHandoff, []step{edit(), bash("go test ./..."), edit(), bash("cat a.go")}, "strong strong strong strong strong"},
		"an edit is no check":        {testHandoff, []step{bash(editScript), bash(editScript), bash(editScript), bash("npm test")}, "strong strong strong strong fast(handoff)"},
		"a failure now":              {testHandoff, []step{edit(), edit(), failing(bash("go vet ./...")), bash("go vet ./...")}, "strong strong strong strong fast(handoff)"},
		"failing tests":              {testHandoff, []step{edit(), failedTests, edit(), passedTests}, "strong strong strong strong fast(handoff)"},
		"edited and run in one":      {testHandoff, []step{edit(), bash("ls"), bash("sed -i s/a/b/ a.go && go test ./...")}, "strong strong strong fast(handoff)"},
		"no handoff on the decision": {"null", []step{edit(), edit(), bash("make"), bash("make")}, "strong strong strong strong strong"},
		"ten turns without a number": {"{to: fast}", append([]step{edit(), edit()}, slices.Repeat([]step{bash("make")}, 8)...), strings.Repeat("strong ", 10) + "fast(handoff)"},
	} {
		t.Run(name, func(t *testing.T) {
			router, _ := handoffRouter(t, tt.handoff, "plan")
			if got, _ := run(t, router, "s1", nil, "Plan it.", tt.steps...); got != tt.want {
				t.Errorf("the loop ran on %q, want %q", got, tt.want)
			}
		})
	}
}

// The successful result in a parallel turn must belong to the edit.
func TestHandoffMatchesTheEditResult(t *testing.T) {
	for _, tt := range []struct {
		failed, succeeded, want string
	}{
		{"edit", "read", "strong"},
		{"read", "edit", "fast"},
	} {
		t.Run(tt.failed+" failed", func(t *testing.T) {
			router, _ := handoffRouter(t, testHandoff, "plan")
			run(t, router, "s1", nil, "Plan it.", edit())
			messages := append(loop(nil, "Plan it.", edit()),
				map[string]any{"role": "assistant", "content": []map[string]any{
					{"type": "tool_use", "id": "edit", "name": "Edit", "input": map[string]any{"path": "a.go"}},
					{"type": "tool_use", "id": "read", "name": "Read", "input": map[string]any{"path": "b.go"}},
				}},
				agentToolResult(tt.succeeded, "ok", map[string]any{
					"type": "tool_result", "tool_use_id": tt.failed, "content": "error", "is_error": true,
				}))
			routeAgentTurn(t, router, "s1", messages)
			got := routeAgentTurn(t, router, "s1", appendToolSteps(messages, bash("go test ./...")))
			if got.model != tt.want {
				t.Fatalf("after the check got %s, want %s", got.model, tt.want)
			}
		})
	}
}

// A model that is stuck gives the loop back once, and it stays: a loop never
// goes back and forth.
func TestAStuckHandoffComesBackForGood(t *testing.T) {
	router, _ := handoffRouter(t, testHandoff, "plan", "keep")
	steps := []step{edit(), edit(), bash("make"), failing(bash("make")), failing(bash("make")), bash("make"), bash("make")}
	got, turns := run(t, router, "s1", nil, "Plan it.", steps...)
	if want := "strong strong strong fast(handoff) fast strong(return) strong strong"; got != want {
		t.Fatalf("the loop ran on %q, want %q", got, want)
	}
	if replay := buildReplayLearningDiagnostics(turns[5].ctx); replay == nil || replay.Protection == nil || replay.Protection.Reason != handoffReturnReason {
		t.Errorf("Replay must record the return: %+v", replay)
	}
	before := append(loop(nil, "Plan it.", steps...), agentAssistantText("Done."))
	if next := routeAgentTurn(t, router, "s1", append(before, agentUserText("Go on."))); next.model != "strong" {
		t.Errorf("the next instruction runs on %s", next.model)
	}
	never, _ := handoffRouter(t, "{to: fast, after_tool_turns: 3, return_after_failures: 0}", "plan")
	if got, _ := run(t, never, "s2", nil, "Plan it.", steps...); !strings.HasSuffix(got, "fast fast fast fast") {
		t.Errorf("a handoff that never returns ran on %q", got)
	}
}

// Each instruction counts its own turns, and a turn the harness wrote neither
// starts a loop nor ends one.
func TestEachInstructionIsHandedOverOnItsOwn(t *testing.T) {
	router, _ := handoffRouter(t, testHandoff, "plan", "plan")
	first := []step{edit(), edit(), bash("make")}
	if got, _ := run(t, router, "s1", nil, "Plan it.", first...); got != "strong strong strong fast(handoff)" {
		t.Fatalf("the first loop ran on %q", got)
	}
	before := append(loop(nil, "Plan it.", first...), agentAssistantText("Done."))
	if got, _ := run(t, router, "s1", before, "Now plan the next one.", edit(), edit(), bash("make")); got != "strong strong strong fast(handoff)" {
		t.Errorf("the second loop ran on %q", got)
	}
	router, _ = handoffRouter(t, testHandoff, "plan")
	messages := loop(nil, "Plan it.", edit(), bash("sed -i s/a/b/ a.go && make"))
	for n := 1; n <= len(messages); n += 2 {
		routeAgentTurn(t, router, "s2", messages[:n])
	}
	messages = append(messages, agentAssistantText("The task runs."), agentUserText("<task-notification>\n<task-id>b1</task-id>\n<status>completed</status>\n</task-notification>"))
	if turn := routeAgentTurn(t, router, "s2", messages); turn.model != "strong" {
		t.Fatalf("a notification runs on %s", turn.model)
	}
	messages = append(messages, agentToolCall("n1", "Read"), agentToolResult("n1", "log"))
	if turn := routeAgentTurn(t, router, "s2", messages); turn.model != "fast" || turn.ctx.ladderMove != headers.LadderMoveHandoff {
		t.Errorf("the loop's third tool turn, after a notification, runs on %s (%s)", turn.model, turn.ctx.ladderMove)
	}
}

// A handoff is noted when its request leaves, not when it is planned, and a
// failover before it leaves the loop where the failover put it.
func TestAHandoffIsNotedOnceItsRequestLeaves(t *testing.T) {
	router, _ := handoffRouter(t, testHandoff, "plan")
	steps := []step{edit(), edit(), bash("make")}
	_, turns := run(t, router, "s1", nil, "Plan it.", steps[:2]...)
	owner := turns[2].ctx.committedSessionDecision
	if owner == nil {
		t.Fatal("a held turn commits its session's decision")
	}
	if _, ok := readHeldFailover(heldFailoverKey(owner.SessionID), router.sessionMemoTTL(), failoverNow()); ok {
		t.Fatal("nothing is noted before the handoff")
	}
	router.noteHeldFailover(owner, config.ModelRef{Model: "strong"}, "fast", false)
	sessiontelemetry.RecordSessionServedModel(owner.SessionID, "strong", "fast", &config.ModelRef{Model: "fast"})
	turn := routeAgentTurn(t, router, "s1", loop(nil, "Plan it.", steps...))
	if turn.model != "fast" || turn.ctx.ladderMove != headers.LadderMoveHold {
		t.Errorf("after a failover the loop runs on %s (%s), want it held where it is", turn.model, turn.ctx.ladderMove)
	}
}

// On a ladder a handoff only leads down: a loop on its rung already, or below
// it, stays.
func TestAHandoffNeverClimbsALadder(t *testing.T) {
	router, _ := handoffRouter(t, testHandoff)
	refs := []config.ModelRef{{Model: "fast"}, {Model: "strong", Rung: 1}}
	ladder, plain := &config.Decision{ModelRefs: refs, Retention: &config.DecisionRetention{Move: "keep"}}, &config.Decision{ModelRefs: refs}
	for name, tt := range map[string]struct {
		decision *config.Decision
		held, to config.ModelRef
		want     bool
	}{
		"down the ladder": {ladder, refs[1], refs[0], false},
		"up the ladder":   {ladder, refs[0], refs[1], true},
		"without one":     {plain, refs[0], refs[1], false},
	} {
		if got := router.handoffClimbs(tt.decision, tt.held, tt.to); got != tt.want {
			t.Errorf("%s: %v, want %v", name, got, tt.want)
		}
	}
}

func TestHandoffConfigIsChecked(t *testing.T) {
	for handoff, want := range map[string]string{
		"{to: slow}":                              "not one of the decision's modelRefs",
		"{after_tool_turns: 3}":                   "to names no model",
		"{to: fast, after_tool_turns: 0}":         "after_tool_turns must be at least 1",
		"{to: fast, return_after_failures: -1}":   "return_after_failures must be 0 or more",
		"{to: fast, after_turns: 3}":              "after_turns",
		"{to: fast, return_after_failures: 0}":    "",
		"{to: fast, after_tool_turns: 1}":         "",
		"{to: strong}":                            "",
		"{to: fast, after_tool_turns: many_more}": "many_more",
	} {
		_, err := config.ParseYAMLBytes([]byte(handoffConfig(handoff)))
		if want == "" && err != nil || want != "" && (err == nil || !strings.Contains(err.Error(), want)) {
			t.Errorf("%s: %v, want %q", handoff, err, want)
		}
	}
}
