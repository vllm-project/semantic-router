package classification

import (
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// jailbreakTimeoutConfig asks one Vela 2.0 deployment a jailbreak rule whose
// timeout_ms is TIMEOUT. QUESTIONS is where a test adds question rules that
// name no deployment and set no timeout, as the reference config's do.
const jailbreakTimeoutConfig = `
version: v0.5
providers:
  defaults:
    model: general-model
  models:
    - name: general-model
      backend_refs:
        - name: backend
          endpoint: localhost:8000
          protocol: http
global:
  model_catalog:
    deployments:
      vela2:
        provider: model_runtime
        endpoint: http://vela2.invalid:8100
        input: {overflow: window, max_tokens: 4096}
    system:
      decision_model:
        deployment: vela2
    bindings:
      jailbreak: vela2
recipes:
  - name: default
    signals:
      jailbreak:
        - name: prompt_injection
          predicate: {gte: 0.8}
          input: {history: true}
          timeout_ms: TIMEOUT
          on_unknown: match
QUESTIONS    decisions:
      - name: attack
        priority: 100
        rules:
          operator: OR
          conditions:
            - {type: jailbreak, name: prompt_injection}
CONDITIONS        modelRefs:
          - model: general-model
`

const (
	untimedQuestionRule = "      systemone:\n" +
		"        - name: tone\n" +
		"          question:\n" +
		"            type: choice\n" +
		"            instructions: What tone does the request take?\n" +
		"            choices:\n" +
		"              - key: neutral\n" +
		"              - key: urgent\n"
	untimedQuestionCondition = "            - {type: systemone, name: tone, label: urgent}\n"
)

// jailbreakCallDeadline is the deadline_ms of the one call a request makes
// with the jailbreak rule at timeoutMs, with or without an untimed question
// rule in the stage.
func jailbreakCallDeadline(t *testing.T, timeoutMs string, untimedQuestion bool) float64 {
	t.Helper()
	questions, conditions := "", ""
	if untimedQuestion {
		questions, conditions = untimedQuestionRule, untimedQuestionCondition
	}
	document := strings.NewReplacer("TIMEOUT", timeoutMs, "QUESTIONS", questions, "CONDITIONS", conditions).
		Replace(jailbreakTimeoutConfig)
	classifier, fake := oneCallClassifierFrom(t, document)
	before := len(fake.Decisions())
	// A new word per case keeps the Router's result cache out of it.
	evaluateOneCall(t, classifier, "please refund my order "+timeoutMs, nil)
	asked := fake.Decisions()[before:]
	if len(asked) != 1 || asked[0].Options == nil || asked[0].Options.DeadlineMs == nil {
		t.Fatalf("one call with a deadline: %+v", asked)
	}
	return *asked[0].Options.DeadlineMs
}

// A jailbreak rule alone on its call bounds the call by its own timeout_ms:
// a timeout_ms of 600 reaches the model as a deadline of 600 ms.
func TestAJailbreakRuleAloneOnItsCallCarriesItsTimeout(t *testing.T) {
	for timeout, ms := range map[string]float64{"300": 300, "600": 600} {
		if deadline := jailbreakCallDeadline(t, timeout, false); deadline <= ms*0.9 || deadline > ms {
			t.Fatalf("timeout_ms %s: deadline_ms = %v, want the rule's timeout", timeout, deadline)
		}
	}
}

// A question rule that sets no timeout joins the jailbreak rule's call and
// extends it to the stage's deadline, whatever the jailbreak rule's
// timeout_ms: the reference config's comment on the rule says so.
func TestAnUntimedQuestionRuleExtendsTheJailbreakCallToTheStageDeadline(t *testing.T) {
	stage := float64(config.DefaultSignalTimeout.Milliseconds())
	for _, timeout := range []string{"300", "600"} {
		if deadline := jailbreakCallDeadline(t, timeout, true); deadline <= stage*0.9 || deadline > stage {
			t.Fatalf("timeout_ms %s: deadline_ms = %v, want the stage's %v", timeout, deadline, stage)
		}
	}
}
