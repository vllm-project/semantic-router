package dsl

import (
	"strings"
	"testing"
)

func TestToolTurnHoldProgressRoundTrip(t *testing.T) {
	input := `ROUTE recover {
  PRIORITY 100
  MODEL "expert"
  TOOL_TURN_HOLD { steps: 2 retry_steps: 30 exit: "progress" }
}`
	cfg, errs := Compile(input)
	if len(errs) != 0 {
		t.Fatal(errs)
	}
	out, err := Decompile(cfg)
	if err != nil {
		t.Fatal(err)
	}
	again, errs := Compile(out)
	if len(errs) != 0 || len(again.Decisions) != 1 || again.Decisions[0].ToolTurnHold.ExitMode() != "progress" || again.Decisions[0].ToolTurnHold.RetrySteps != 30 {
		t.Fatalf("lost progress mode: %v %s", errs, out)
	}
}

func TestToolTurnHoldRoundTrip(t *testing.T) {
	input := `ROUTE repair {
  PRIORITY 100
  MODEL "expert"
  TOOL_TURN_HOLD { steps: 3 exit: "repair" }
}`
	cfg, errs := Compile(input)
	if len(errs) != 0 {
		t.Fatal(errs)
	}
	out, err := Decompile(cfg)
	if err != nil {
		t.Fatal(err)
	}
	again, errs := Compile(out)
	if len(errs) != 0 || len(again.Decisions) != 1 {
		t.Fatalf("%v %s", errs, out)
	}
	if h := again.Decisions[0].ToolTurnHold; h == nil || h.Steps != 3 || h.Exit != "repair" {
		t.Fatalf("lost hold: %s", out)
	}
	for _, bad := range []string{"steps: 33", "bad: 2", "steps: 1 steps: 2", `steps: 1 exit: "unknown"`, "steps: 2 retry_steps: 31", "steps: 1 retry_steps: -1"} {
		if _, errs := Compile(strings.Replace(input, `steps: 3 exit: "repair"`, bad, 1)); len(errs) == 0 {
			t.Fatalf("accepted %s", bad)
		}
	}
}
