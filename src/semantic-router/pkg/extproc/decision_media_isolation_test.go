package extproc

import (
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
)

func TestDecisionMediaDoesNotReachResponseStage(t *testing.T) {
	decider := newJailbreakDecider(0.95)
	router, ctx := newResponseStageRouter(t, decider, "", config.ResponseGuardBlock)
	ctx.TraceContext = t.Context()
	ctx.decisionMedia = map[string]modelservice.DecisionMedia{
		"primary": {
			Images: []string{"data:image/png;base64,iVBORw0KGgo="},
			Videos: []string{"data:video/mp4;base64,AAAAFGZ0eXBpc29t"},
		},
	}

	assertBlockedWith(t, guardAnswer(t, router, ctx, unsafeAnswer), "jailbreak content detected")
	if decider.calls.Load() != 1 || decider.lastAnswer() != unsafeAnswer || decider.mediaCount.Load() != 0 {
		t.Fatalf("response guard calls=%d, answer=%q, attachments=%d", decider.calls.Load(), decider.lastAnswer(), decider.mediaCount.Load())
	}
}
