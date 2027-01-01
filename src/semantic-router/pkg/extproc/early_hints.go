package extproc

import (
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

var _ routing.EarlyHintsSession = (*routingSession)(nil)

// EarlyHints are the routing facts of a request whose client sent
// x-vsr-early-hints: the recipe, decision and model the Router selected, and
// x-vsr-trace for a caller allowed it. A fallback can still change the model
// the response names.
func (s *routingSession) EarlyHints() routing.Header {
	ctx := s.ctx
	if ctx == nil || ctx.Headers[headers.VSREarlyHints] == "" {
		return nil
	}
	var hints routing.Header
	for _, field := range []routing.HeaderField{
		{Name: headers.VSRSelectedRecipe, Value: string(ctx.Routing.RecipeName())},
		{Name: headers.VSRSelectedDecision, Value: ctx.VSRSelectedDecisionName},
		{Name: headers.VSRSelectedModel, Value: ctx.VSRSelectedModel},
		{Name: headers.VSRTrace, Value: responseTrace(ctx)},
	} {
		if field.Value != "" {
			hints = append(hints, field)
		}
	}
	return hints
}
