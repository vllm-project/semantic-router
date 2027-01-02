package extproc

import (
	"context"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
)

// Use the task adapter to apply deployment-scoped context just as the runtime
// lease does before sending the decision request.
type responseMediaDecider struct {
	*responseStageDecider
	plan modelservice.TaskPlan
}

type responseMediaProbe func(context.Context, string, modelservice.Request) (modelservice.Response, error)

func (p responseMediaProbe) Decide(ctx context.Context, deployment string, request modelservice.Request) (modelservice.Response, error) {
	return p(ctx, deployment, request)
}

func (d responseMediaDecider) Decide(ctx context.Context, deployment string, request modelservice.Request) (modelservice.Response, error) {
	var response modelservice.Response
	probe := responseMediaProbe(func(ctx context.Context, deployment string, withMedia modelservice.Request) (modelservice.Response, error) {
		request.Images, request.Videos = withMedia.Images, withMedia.Videos
		var err error
		response, err = d.responseStageDecider.Decide(ctx, deployment, request)
		return response, err
	})
	_, _, err := modelservice.ExecuteTaskPlans(ctx, probe, deployment, request, []modelservice.TaskPlan{d.plan})
	return response, err
}

func TestDecisionMediaDoesNotReachResponseStage(t *testing.T) {
	decider := newJailbreakDecider(0.95)
	rule := responseStageRule()
	rule.Deployment = config.DefaultDecisionDeployment
	router, ctx := newResponseStageRouter(t, decider, "", config.ResponseGuardBlock, rule)
	definition, _ := modelservice.BuiltinTask("jailbreak")
	plan, err := modelservice.CompileTask(definition, definition.Question, modelservice.ModelCard{Surfaces: []string{"decisions"}, QuestionTypes: []string{"choice"}})
	if err != nil {
		t.Fatal(err)
	}
	router.classifierForRequest(ctx).SetDecisionDecider(responseMediaDecider{responseStageDecider: decider, plan: plan})
	ctx.TraceContext = t.Context()
	ctx.decisionMedia = map[string]modelservice.DecisionMedia{
		config.DefaultDecisionDeployment: {
			Images: []string{"data:image/png;base64,iVBORw0KGgo="},
			Videos: []string{"data:video/mp4;base64,AAAAFGZ0eXBpc29t"},
		},
	}

	assertBlockedWith(t, guardAnswer(t, router, ctx, unsafeAnswer), "jailbreak content detected")
	if decider.calls.Load() != 1 || decider.lastAnswer() != unsafeAnswer || decider.sawMedia.Load() {
		t.Fatalf("response guard calls=%d, answer=%q, received attachments=%t", decider.calls.Load(), decider.lastAnswer(), decider.sawMedia.Load())
	}
	// Positive control: reusing the request context must let the same
	// response classifier observe the attachments.
	router.classifierForRequest(ctx).EvaluateResponseSignals(requestDecisionContext(ctx), ctx.responseInput(unsafeAnswer), func(string, string) bool { return true })
	if !decider.sawMedia.Load() {
		t.Fatal("positive control did not pass request media to the response classifier")
	}
}
