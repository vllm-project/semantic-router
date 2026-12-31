package classification

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
)

// sendSystemOneFailover tries the deployments in order under one caller
// budget. Each deployment reads its own view of the same source state.
// Attempt failures are not signal failures until the chain gives up.
func (c *Classifier) sendSystemOneFailover(ctx context.Context, call *systemOneCall, request modelservice.Request) (systemOneCallResult, error) {
	started := time.Now()
	ctx, cancel := decisionFailoverContext(ctx, call.rules, started)
	defer cancel()
	var response modelservice.Response
	var err error
	for i, deployment := range call.fallbackChain {
		if stopped := ctx.Err(); stopped != nil {
			return systemOneCallResult{}, stopped
		}
		answer, imagesLeftOut, attemptErr := c.sendFailoverAttempt(ctx, deployment, call, request, i > 0, started)
		if errors.Is(attemptErr, modelservice.ErrDecisionCircuitOpen) {
			if err == nil {
				err = modelservice.ErrUnavailable
			}
			continue
		}
		response, err = answer, attemptErr
		if !answersGivenUp(ctx) {
			metrics.RecordSystemOneSignalFailoverAttempt(deployment, call.rules[0].rule.EffectiveStage(), i > 0, modelservice.ErrorReason(err))
		}
		if err == nil {
			return systemOneCallResult{response: response, answeredBy: deployment, imagesLeftOut: imagesLeftOut}, nil
		}
		if !modelservice.CanFailOverDecision(err) {
			break
		}
	}
	return systemOneCallResult{response: response}, err
}

// A rule timeout bounds the whole chain; the enclosing stage or request may
// end it sooner. No rule timeout leaves the caller's deadline in effect.
func decisionFailoverContext(ctx context.Context, rules []askedRule, started time.Time) (context.Context, context.CancelFunc) {
	var timeout time.Duration
	for _, asked := range rules {
		if t := time.Duration(asked.rule.TimeoutMs) * time.Millisecond; t > 0 && (timeout == 0 || t < timeout) {
			timeout = t
		}
	}
	if timeout == 0 {
		return context.WithCancel(ctx)
	}
	return context.WithDeadline(ctx, started.Add(timeout))
}

func (c *Classifier) sendFailoverAttempt(ctx context.Context, deployment string, call *systemOneCall, request modelservice.Request, backup bool, started time.Time) (modelservice.Response, bool, error) {
	resource := c.Config.ModelDeployments[deployment]
	if backup {
		// The stage expects this participant to ask the primary only. Mark it
		// as waiting while sending to a different deployment, so that neither
		// the backup nor other participants hold up the stage's primary calls.
		done := modelservice.Await(ctx)
		defer done()
		ctx = modelservice.Unbundled(ctx)
	}
	switch {
	case call.rules[0].rule.FullCoverage():
	case len(call.sections) > 0:
		limit, headShare := c.routingViewBudget(deployment, sectionTexts(call.sections)...)
		request.State = boundedTextState(call.sections, limit, headShare)
	default:
		limit, headShare := c.routingViewBudget(deployment, stateTexts(request)...)
		request = boundedState(request, limit, headShare)
	}
	images, imagesLeftOut := c.newestImages(deployment, request.Images)
	request.Images = images
	request.MaxTokens = resource.ScanBudget()
	if err := c.checkFailoverMedia(deployment, request); err != nil {
		return modelservice.Response{}, false, err
	}
	timeout := resource.CallTimeout()
	if timeout == 0 {
		timeout = config.DefaultSystemOneTimeoutMs * time.Millisecond
	}
	// The primary and the rule budget share a start time. Equal configured
	// timeouts are a full attempt, not a caller-imposed early cutoff.
	if backup {
		started = time.Now()
	}
	ownDeadline := started.Add(timeout)
	attempt, cancel := context.WithDeadline(modelservice.WithOwnDecisionDeadline(ctx), ownDeadline)
	defer cancel()
	response, err := c.askDecisionDeployment(modelservice.WithDecisionFailover(attempt, ownDeadline), deployment, request)
	if err == nil && attempt.Err() != nil {
		return modelservice.Response{}, false, attempt.Err()
	}
	return response, imagesLeftOut, err
}

// An attached card can arrive after preparation. Do not silently drop media
// when an observed deployment cannot read it.
func (c *Classifier) checkFailoverMedia(deployment string, request modelservice.Request) error {
	if len(request.Images)+len(request.Videos) == 0 {
		return nil
	}
	card, ok := c.deploymentCard(deployment)
	if !ok {
		return nil
	}
	modalities := card.ReadModalities()
	if len(request.Images) != 0 && !slices.Contains(modalities, config.SystemOneModalityImage) {
		return fmt.Errorf("%w: deployment %q does not read image input", modelservice.ErrRejected, deployment)
	}
	if len(request.Videos) != 0 && !slices.Contains(modalities, config.SystemOneModalityVideo) {
		return fmt.Errorf("%w: deployment %q does not read video input", modelservice.ErrRejected, deployment)
	}
	return nil
}
