package config

import "testing"

func TestLocalFailureReviewRequiresExclusiveRequestStageInput(t *testing.T) {
	no := false
	valid := SystemOneRule{Name: "review", Question: SystemOneQuestion{Type: "noul", Instructions: "Actual failure?"}, Input: SystemOneInput{Request: &no, ToolFailureReview: true}}
	if err := ValidateSystemOneRuleContract(valid); err != nil {
		t.Fatal(err)
	}
	for _, change := range []func(*SystemOneRule){
		func(r *SystemOneRule) { r.Input.Request = nil },
		func(r *SystemOneRule) { r.Input.History = true },
		func(r *SystemOneRule) { r.Input.RecentToolCalls = 1 },
		func(r *SystemOneRule) { r.Input.ActiveToolFailures = true },
		func(r *SystemOneRule) { r.Input.TaskToolCalls = 12 },
		func(r *SystemOneRule) { r.Input.Render = "text" },
		func(r *SystemOneRule) { r.Stage = "response" },
	} {
		rule := valid
		change(&rule)
		if err := ValidateSystemOneRuleContract(rule); err == nil {
			t.Fatalf("accepted unbounded or wrong-stage review: %+v", rule)
		}
	}
}

func TestLocalFailureProbeInputsAreExclusive(t *testing.T) {
	no := false
	for _, mode := range []string{ToolFailureProbeInitial, ToolFailureProbeRetry} {
		rule := SystemOneRule{Name: "probe", Question: SystemOneQuestion{Type: "noul", Instructions: "Actual failure?"}, Input: SystemOneInput{Request: &no, ToolFailureProbe: mode}}
		if err := ValidateSystemOneRuleContract(rule); err != nil {
			t.Fatal(err)
		}
		for _, input := range []SystemOneInput{
			{ToolFailureProbe: mode},
			{Request: &no, ToolFailureProbe: mode, ToolFailureReview: true},
			{Request: &no, ToolFailureProbe: mode, RecentToolCalls: 1},
			{Request: &no, ToolFailureProbe: mode, History: true},
			{Request: &no, ToolFailureProbe: "always"},
			{Request: &no, ToolFailureProbe: "follow_up"},
		} {
			invalid := rule
			invalid.Input = input
			if err := ValidateSystemOneRuleContract(invalid); err == nil {
				t.Fatalf("accepted %+v", input)
			}
		}
	}
}
