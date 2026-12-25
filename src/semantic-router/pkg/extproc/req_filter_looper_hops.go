package extproc

import (
	"context"
	"errors"
	"io"
	"net/http"
	"sort"
	"strconv"
	"strings"
	"time"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/configsnapshot"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/looper"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/masking"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/principal"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing/budget"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing/graph"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/upstream"
)

// errNoLooperHops reports a router with nothing to send Looper hops with: no
// configuration snapshot that owns an upstream set.
var errNoLooperHops = errors.New("the router's configuration has no upstream set to send Looper calls with")

// looperHops returns the caller that serves this router's Looper hops in
// process: each hop is a routing session on this router, sent through the
// upstream set of the configuration snapshot it serves. A caller set on the
// router takes their place.
func (r *OpenAIRouter) looperHops() graph.Caller {
	if r.hopCaller != nil {
		return r.hopCaller
	}
	set := r.upstreamSet()
	if set == nil {
		if testLooperHops != nil {
			return testLooperHops(r)
		}
		return nil
	}
	opts := routing.DefaultOptions
	opts.ExecutesFallback = true
	return &graph.SessionCaller{
		Engine:       routing.NewEngine(r, opts),
		Upstream:     upstreamSender{set: set},
		MaxBodyBytes: r.Config.Looper.GetMaxResponseBytes(),
	}
}

// testLooperHops, set only by tests, sends the hops of a router that has no
// upstream set, such as one a test builds without the configuration
// lifecycle.
var testLooperHops func(*OpenAIRouter) graph.Caller

// upstreamSet is the upstream set of the snapshot this router serves.
func (r *OpenAIRouter) upstreamSet() *upstream.Set {
	r.routerLearningMu.Lock()
	generation := r.generation
	r.routerLearningMu.Unlock()
	if generation == nil || generation.snapshot == nil {
		return nil
	}
	set, _ := generation.snapshot.Part(configsnapshot.ComponentUpstream).(*upstream.Set)
	return set
}

func (r *OpenAIRouter) withLooperHopContext(ctx context.Context, reqCtx *RequestContext) (context.Context, *looperHopRefusals) {
	// The hops act for the client request: they share its principal, and
	// with it its delegated credential.
	ctx = principal.Inherit(ctx, reqCtx.TraceContext)
	ctx = masking.WithRequestScope(ctx, requestMaskingScope(reqCtx))
	ctx = r.withReplayRunParent(ctx, reqCtx)
	ctx = withHopEntrypoint(ctx, reqCtx)
	return withLooperHopRefusals(ctx)
}

func (r *OpenAIRouter) runLooperGraph(
	ctx context.Context,
	program *graph.Program,
	hops graph.Caller,
	in graph.Input,
	req *looper.Request,
	decision *config.Decision,
	reqCtx *RequestContext,
) (*graph.Outcome, *looperHopRefusals, error) {
	ctx, refusals := r.withLooperHopContext(ctx, reqCtx)
	outcome, err := graph.Run(ctx, program, in, graph.Options{
		Caller: hops,
		Hop:    routing.Hop{Decision: decision.Name, Recipe: string(req.RecipeName)},
	})
	if err == nil && principal.Refused(reqCtx.TraceContext) {
		// A hop or check refused for want of the credential fails the run,
		// whatever the other models answered.
		err = principal.ErrCredentialMissing
	}
	return outcome, refusals, err
}

// executeLooperGraph runs the decision's built-in Looper template with its
// hops in process.
func (r *OpenAIRouter) executeLooperGraph(
	ctx context.Context,
	program *graph.Program,
	hops graph.Caller,
	req *looper.Request,
	originalModel string,
	decision *config.Decision,
	reqCtx *RequestContext,
) (*looper.Response, *ext_proc.ProcessingResponse) {
	in := graph.Input{Values: map[string]any{}}
	looper.RequestValue.Put(in.Values, req)
	outcome, refusals, err := r.runLooperGraph(ctx, program, hops, in, req, decision, reqCtx)
	if err != nil {
		logLooperCallBudgetExhaustion(err, outcome, decision, reqCtx)
		err = explainLooperRunError(looperStepError(err), refusals, outcome)
		return nil, r.looperExecutionErrorResponse(err, originalModel, decision, reqCtx)
	}
	resp, ok := looper.ResponseValue.In(outcome.Values)
	if !ok {
		return nil, r.looperExecutionErrorResponse(looper.ErrNoRequest, originalModel, decision, reqCtx)
	}
	logging.ComponentEvent("extproc", "looper_execution_completed", map[string]interface{}{
		"request_id":     reqCtx.RequestID,
		"decision":       decision.Name,
		"algorithm":      resp.AlgorithmType,
		"models_used":    resp.ModelsUsed,
		"iterations":     resp.Iterations,
		"selected_model": resp.Model,
		"hops":           outcome.Hops,
		"physical_calls": outcome.PhysicalCalls,
	})
	return resp, nil
}

// executeLooperStreamingGraph runs final-stage streaming preparation inside the
// shared request graph so algorithm budgets, hop limits, cancellation, spans,
// and hop refusals are enforced identically to buffered Looper execution.
func (r *OpenAIRouter) executeLooperStreamingGraph(
	ctx context.Context,
	program *graph.Program,
	hops graph.Caller,
	req *looper.Request,
	originalModel string,
	decision *config.Decision,
	reqCtx *RequestContext,
) (*looper.StreamingSynthesisPlan, *ext_proc.ProcessingResponse) {
	in := graph.Input{Values: map[string]any{}}
	looper.RequestValue.Put(in.Values, req)
	looper.StreamingPrepareValue.Put(in.Values, true)

	var deadline time.Time
	if program.Limits.Timeout > 0 {
		deadline = time.Now().Add(program.Limits.Timeout)
	}
	outcome, refusals, err := r.runLooperGraph(ctx, program, hops, in, req, decision, reqCtx)
	if err != nil {
		logLooperCallBudgetExhaustion(err, outcome, decision, reqCtx)
		stepErr := explainLooperRunError(looperStepError(err), refusals, outcome)
		return nil, r.looperStreamingPrepareErrorResponse(err, stepErr, originalModel, decision, reqCtx)
	}
	plan, ok := looper.StreamingPlanValue.In(outcome.Values)
	if !ok || plan == nil {
		return nil, r.looperStreamingPrepareErrorResponse(looper.ErrNoRequest, looper.ErrNoRequest, originalModel, decision, reqCtx)
	}
	if plan.BufferedResponse == nil {
		if !deadline.IsZero() {
			reqCtx.looperBudgetDeadline = deadline
		}
		if program.Limits.MaxHops > 0 {
			usedCalls := max(outcome.PhysicalCalls, outcome.Hops+1)
			remaining := max(0, program.Limits.MaxHops-usedCalls)
			if ledger, ok := budget.Current(ctx); ok {
				remaining = min(remaining, max(0, ledger.Remaining()))
			}
			reqCtx.looperRemainingRetries = &remaining
		}
	}
	return plan, nil
}

// logLooperCallBudgetExhaustion records the typed, content-free diagnostic for
// a run that stopped at the per-request call budget: the decision, the
// algorithm, the limit, and the logical and physical counts observed. It logs nothing
// for other failures.
func logLooperCallBudgetExhaustion(err error, outcome *graph.Outcome, decision *config.Decision, reqCtx *RequestContext) {
	if !errors.Is(err, graph.ErrHopLimit) {
		return
	}
	observed := 0
	physical := 0
	if outcome != nil {
		observed = outcome.Hops
		physical = outcome.PhysicalCalls
	}
	algorithm := ""
	if decision.Algorithm != nil {
		algorithm = decision.Algorithm.Type
	}
	logging.ComponentErrorEvent("extproc", "looper_call_budget_exhausted", map[string]interface{}{
		"request_id": reqCtx.RequestID,
		"decision":   decision.Name,
		"algorithm":  algorithm,
		"limit":      config.MaxUpstreamCallsPerRequest,
		"hops":       observed,
		"calls":      physical,
	})
}

// looperStepError is the algorithm's own error, which the client response
// and the failure evidence quote, without the graph's step attribution.
func looperStepError(err error) error {
	var stepErr *graph.StepError
	if errors.As(err, &stepErr) && stepErr.Type == looper.StepType {
		return stepErr.Err
	}
	return err
}

// upstreamSender sends a hop's planned call through the upstream layer, as
// the standalone gateway sends a client's.
type upstreamSender struct {
	set *upstream.Set
}

func (s upstreamSender) Send(ctx context.Context, call *routing.Call) (*graph.Delivery, error) {
	result, err := s.set.Execute(ctx, call, "")
	if err != nil {
		if errors.Is(err, budget.ErrExhausted) {
			return nil, err
		}
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return localDelivery(err), nil
	}
	if result.Immediate != nil {
		return &graph.Delivery{Immediate: result.Immediate}, nil
	}
	resp := result.Response
	delivery := &graph.Delivery{
		Response: &routing.UpstreamResponse{Status: resp.StatusCode, Header: routingHeaderOf(resp.Header), Body: resp.Body},
		Close:    func() { _ = resp.Body.Close() },
	}
	if resp.Local != nil {
		delivery.Local = &routing.LocalReply{Status: resp.StatusCode, Failure: string(resp.Local.Kind)}
	}
	return delivery, nil
}

// localDelivery answers a failure the upstream layer reports as an error,
// rather than as Envoy's local reply, with that local reply.
func localDelivery(err error) *graph.Delivery {
	status := http.StatusServiceUnavailable
	var upstreamErr *upstream.Error
	if errors.As(err, &upstreamErr) {
		status = upstreamErr.StatusCode()
	}
	text := http.StatusText(status)
	header := routing.Header{{Name: "content-type", Value: "text/plain"}, {Name: "content-length", Value: strconv.Itoa(len(text))}}
	return &graph.Delivery{
		Response: &routing.UpstreamResponse{Status: status, Header: header, Body: io.NopCloser(strings.NewReader(text))},
		Local:    &routing.LocalReply{Status: status, Failure: string(upstream.KindOf(err))},
	}
}

// routingHeaderOf converts a response header to the routing core's shape:
// lowercase names, sorted.
func routingHeaderOf(h http.Header) routing.Header {
	names := make([]string, 0, len(h))
	for name := range h {
		names = append(names, name)
	}
	sort.Strings(names)
	out := make(routing.Header, 0, len(names))
	for _, name := range names {
		for _, value := range h[name] {
			out = append(out, routing.HeaderField{Name: strings.ToLower(name), Value: value})
		}
	}
	return out
}
