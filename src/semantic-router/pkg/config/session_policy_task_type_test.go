package config

import "testing"

// The task-type answer comes from the rule config/fragments/signal/systemone
// declares under that name, unless the policy names another; an empty name
// records none.
func TestTheTaskTypeQuestionReadsItsFragmentsRule(t *testing.T) {
	enabled := true
	other, none := "work_kind", ""
	for _, question := range []struct {
		name *string
		want string
	}{{nil, "task_type"}, {&other, "work_kind"}, {&none, ""}} {
		protection := RouterLearningProtectionConfig{SessionPolicy: &SessionPolicyConfig{
			Enabled: &enabled, Questions: SessionPolicyQuestions{TaskType: question.name},
		}}
		if got := protection.EffectiveSessionPolicy().TaskType; got != question.want {
			t.Errorf("task_type %v reads %q, want %q", question.name, got, question.want)
		}
	}
}
