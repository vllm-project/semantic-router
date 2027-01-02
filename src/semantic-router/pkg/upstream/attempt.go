package upstream

import (
	"context"
	"errors"
	"io"
	"mime"
	"net/http"
	"net/http/httptrace"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/trace"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/tracing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing/budget"
)

const (
	// firstChunkSize bounds what an attempt reads ahead to see the first byte.
	firstChunkSize = 4 << 10
	// startedHeadLimit bounds what an attempt reads ahead to see a streamed
	// answer start; a stream that sends this much without starting commits.
	startedHeadLimit = 256 << 10
	// endedWait is how long the end of a stream may take after the end of its answer.
	endedWait = time.Second
)

// call is the state of one Do.
type call struct {
	req          *Request
	cluster      *cluster
	defaultRoute bool
	policy       Policy
	rnd          Rand
	clock        Clock
	attempts     []Attempt
	// tried lists the endpoints attempted, which a retry avoids.
	tried []*endpoint
	// sent reports whether the last attempt's request reached the endpoint.
	sent bool
	// served is the body of the last attempt that produced a response.
	served *stream
	// retrySlot frees the circuit-breaker retry the call holds, if any.
	retrySlot func()
	// started reports that the attempt's answer has started where it is read whole, so
	// that the call's ResponseStartDeadline no longer ends it.
	started atomic.Bool
}

// try runs one attempt and returns its response once it is ready to commit.
// A failure before that point is classified, recorded on the call and
// returned, so a retry decision can still act on it.
func (c *call) try(ctx context.Context) (*Response, *Error) {
	start := time.Now()
	c.started.Store(false)
	if failure := c.responseStartFailure(ctx); failure != nil {
		return nil, failure
	}
	c.cluster.used.Store(true)
	release, overflow := c.cluster.breaker.acquire(ctx)
	if overflow != nil {
		c.record(nil, start, 0, overflow)
		return nil, overflow
	}
	if failure := c.responseStartFailure(ctx); failure != nil {
		release()
		return nil, failure
	}
	ep := c.cluster.pickAvoiding(c.tried)
	if ep == nil {
		release()
		failure := &Error{Kind: KindNoHealthyUpstream, Cluster: c.cluster.spec.Name}
		c.record(nil, start, 0, failure)
		return nil, failure
	}
	c.tried = append(c.tried, ep)
	r := c.begin(ctx, ep, start, release)
	resp, head, failure := r.exchange(c) //nolint:bodyclose // the body becomes the stream the caller closes
	c.sent = r.conn.wrote.Load()
	c.record(ep, start, statusOf(resp), failure)
	if failure != nil {
		r.finish(string(failure.Kind), failure)
		return nil, failure
	}
	r.span.SetAttributes(attribute.Int(tracing.AttrHTTPStatusCode, resp.StatusCode))
	c.cluster.observe(ep, resp.StatusCode)
	return c.respond(r, resp, head), nil
}

// Check the absolute deadline even if its cancellation callback has not run.
func (c *call) responseStartFailure(ctx context.Context) *Error {
	deadline := c.req.ResponseStartDeadline
	if deadline.IsZero() {
		return nil
	}
	if ctx.Err() != nil {
		failure := contextError(ctx)
		failure.Cluster = c.cluster.spec.Name
		return failure
	}
	if !time.Now().Before(deadline) {
		return &Error{Kind: KindTimeout, Stage: StageTotal, Cluster: c.cluster.spec.Name, Err: errResponseStartDeadline}
	}
	return nil
}

func (c *call) record(ep *endpoint, start time.Time, status int, failure *Error) {
	a := Attempt{Cluster: c.cluster.spec.Name, Start: start, Latency: time.Since(start), StatusCode: status, Err: failure}
	outcome := statusClass(status)
	if failure != nil {
		outcome = string(failure.Kind)
	}
	if ep != nil {
		a.Endpoint, a.Address = ep.spec.Name, ep.spec.Address()
	}
	c.attempts = append(c.attempts, a)
	metrics.RecordUpstreamAttempt(a.Cluster, a.Endpoint, outcome, a.Latency.Seconds())
}

func (c *call) respond(r *run, resp *http.Response, head []byte) *Response {
	removeHopByHop(resp.Header)
	r.status = resp.StatusCode
	body := newStream(r, resp.Body, head, c.policy.Timeouts.Idle)
	c.served = body
	refused := false
	if c.req.Refusal != nil && streamsAnswer(resp) {
		_, refused = c.req.Refusal(head)
	}
	return &Response{
		StatusCode:   resp.StatusCode,
		Header:       resp.Header,
		Body:         body,
		BodyEmpty:    resp.ContentLength == 0 || resp.Body == http.NoBody,
		Trailer:      resp.Trailer,
		Cluster:      c.cluster.spec.Name,
		DefaultRoute: c.defaultRoute,
		Endpoint:     r.ep.spec,
		Attempts:     c.attempts,
		Refused:      refused,
	}
}

// run is one attempt in flight against one endpoint.
type run struct {
	ctx     context.Context
	cancel  context.CancelCauseFunc
	span    trace.Span
	timers  *attemptTimers
	conn    transportTrace
	ep      *endpoint
	owner   *cluster
	cluster string
	// release returns the attempt's circuit-breaker slot.
	release func()
	// status is the HTTP status observed in try, or zero before a response.
	status int
	once   sync.Once
}

func (c *call) begin(ctx context.Context, ep *endpoint, start time.Time, release func()) *run {
	name := c.cluster.spec.Name
	ep.active.Add(1)
	metrics.AddUpstreamActiveRequests(name, ep.spec.Name, 1)
	attemptCtx, cancel := context.WithCancelCause(ctx)
	spanCtx, span := tracing.StartSpan(attemptCtx, tracing.SpanUpstreamAttempt,
		trace.WithSpanKind(trace.SpanKindClient),
		trace.WithTimestamp(start),
		trace.WithAttributes(
			attribute.String(tracing.AttrUpstreamCluster, name),
			attribute.String(tracing.AttrUpstreamEndpoint, ep.spec.Name),
			attribute.String(tracing.AttrEndpointAddress, ep.spec.Address()),
			attribute.Int(tracing.AttrUpstreamAttempt, len(c.attempts)+1),
		))
	r := &run{ctx: spanCtx, cancel: cancel, span: span, ep: ep, owner: c.cluster, cluster: name, release: release}
	r.timers = &attemptTimers{cancel: cancel, timers: map[TimeoutStage]*time.Timer{}}
	r.timers.arm(c.policy.Timeouts.PerTry, StagePerTry)
	r.conn.onWrote = func() { r.timers.arm(c.policy.Timeouts.FirstByte, StageFirstByte) }
	return r
}

// exchange sends the request and waits until the response is ready to
// commit: its headers, and when the first-byte timeout is set, its first body
// byte, or for a successful event stream with a Started check, the start of
// the answer. A whole answer that was asked for as a stream is read to its end.
func (r *run) exchange(c *call) (*http.Response, []byte, *Error) {
	out, err := outbound(httptrace.WithClientTrace(r.ctx, r.conn.clientTrace()),
		c.req, &c.cluster.spec, &r.ep.spec, c.defaultRoute)
	if err != nil {
		return nil, nil, r.located(asError(err))
	}
	if budgetErr := budget.Consume(r.ctx); budgetErr != nil {
		if out.Body != nil {
			_ = out.Body.Close()
		}
		if r.ctx.Err() != nil {
			return nil, nil, r.located(contextError(r.ctx))
		}
		return nil, nil, r.located(&Error{Kind: KindBudgetExhausted, Err: budgetErr})
	}
	for _, kv := range tracing.InjectSpanContextToSlice(r.ctx) {
		out.Header.Set(kv[0], kv[1])
	}
	resp, err := c.cluster.pool.transport.RoundTrip(out)
	var head []byte
	if err == nil && (enabled(c.policy.Timeouts.FirstByte) || c.req.Streamed != nil) && !c.req.usePrimaryStatus(resp.StatusCode) {
		head, err = firstChunk(resp.Body)
		if err == nil && c.req.Started != nil && streamsAnswer(resp) {
			head, err = readUntilStarted(resp.Body, head, c.req.Started)
		}
	}
	if err == nil && c.req.Refusal != nil && streamsAnswer(resp) {
		head, err = readUntilSettled(resp.Body, head, c.req.Refusal)
	}
	whole := false
	if err == nil && c.req.Streamed != nil && streamsAnswer(resp) {
		if c.req.Started == nil || c.req.Started(head) {
			c.started.Store(true)
		}
		head, err = r.readWhole(resp, head, c.req.Streamed.Read(), c.policy.Timeouts.Idle, &c.started)
		whole = err == nil
	}
	r.timers.stop()
	if err == nil && !whole && r.ctx.Err() != nil {
		err = context.Cause(r.ctx)
	}
	if err != nil {
		if resp != nil {
			_ = resp.Body.Close()
		}
		return nil, nil, r.located(r.classify(err))
	}
	return resp, head, nil
}

// readWhole reads a streamed answer to its end, each wait bounded by idle, and puts the
// whole one in its place. The client has seen nothing of a stream that breaks off, so the
// attempt fails and can still be retried or fall back. Once the answer has ended, it
// doesn't matter how the stream does.
func (r *run) readWhole(resp *http.Response, head []byte, answer routing.AnswerReader, idle time.Duration, started *atomic.Bool) ([]byte, error) {
	r.timers.disarm(StageFirstByte)
	_, err := answer.Write(head)
	if answer.Started() {
		started.Store(true)
	}
	buf := make([]byte, copyBufferSize)
	for err == nil {
		if answer.Ended() {
			idle = endedWait
		}
		r.timers.arm(idle, StageIdle)
		var n int
		n, err = resp.Body.Read(buf)
		if _, readErr := answer.Write(buf[:n]); readErr != nil {
			return nil, readErr
		}
		if answer.Started() {
			started.Store(true)
		}
	}
	if !errors.Is(err, io.EOF) && !answer.Ended() {
		return nil, err
	}
	status, body, err := answer.Whole()
	if err != nil {
		return nil, err
	}
	_ = resp.Body.Close()
	resp.StatusCode, resp.ContentLength, resp.Body = status, int64(len(body)), io.NopCloser(strings.NewReader(""))
	resp.Header.Set("Content-Type", "application/json")
	resp.Header.Set("Content-Length", strconv.Itoa(len(body)))
	return body, nil
}

// classify names why the exchange failed: a timeout or cancellation of the
// attempt, a connection that could not be opened, or one that broke after
// the request went out.
func (r *run) classify(err error) *Error {
	if r.ctx.Err() != nil {
		return contextError(r.ctx)
	}
	var connect *connectError
	if errors.As(err, &connect) || !r.conn.connected.Load() {
		return &Error{Kind: KindConnectFailure, Err: err}
	}
	return &Error{Kind: KindReset, Err: err}
}

func (r *run) located(e *Error) *Error {
	e.Cluster, e.Endpoint = r.cluster, r.ep.spec.Name
	return e
}

// finish closes the attempt once: it releases the endpoint and the attempt's
// context, and ends its span. A served attempt finishes when its body ends.
func (r *run) finish(outcome string, failure *Error) {
	r.once.Do(func() {
		// A 5xx already charged the endpoint. A reset after a successful
		// status still counts, but the fallback deadline is local.
		if code, charged := outlierCode(failure); charged && r.status < http.StatusInternalServerError &&
			(r.status == 0 || !errors.Is(failure, errResponseStartDeadline)) {
			r.owner.observe(r.ep, code)
		}
		r.release()
		r.ep.active.Add(-1)
		metrics.AddUpstreamActiveRequests(r.cluster, r.ep.spec.Name, -1)
		if r.status != 0 {
			metrics.RecordUpstreamStream(r.cluster, r.ep.spec.Name, outcome)
		}
		r.span.SetAttributes(attribute.String(tracing.AttrUpstreamOutcome, outcome))
		if failure != nil {
			r.span.SetStatus(codes.Error, failure.Error())
		}
		r.span.End()
		r.cancel(nil)
	})
}

// outlierCode is the status Envoy's router records against an endpoint for a
// failure it caused: 503 for a connection that failed or broke, 504 for a
// timeout of the request. A stream idle timeout, a cancellation or a local
// rejection says nothing about the endpoint.
func outlierCode(failure *Error) (int, bool) {
	if failure == nil {
		return 0, false
	}
	switch failure.Kind {
	case KindConnectFailure, KindRefusedStream, KindReset:
		return http.StatusServiceUnavailable, true
	case KindTimeout:
		return http.StatusGatewayTimeout, failure.Stage != StageIdle
	default:
		return 0, false
	}
}

// firstChunk reads the first piece of a body so that a stream that stalls
// before its first byte fails while the attempt can still be retried.
func firstChunk(body io.Reader) ([]byte, error) {
	buf := make([]byte, firstChunkSize)
	n, err := body.Read(buf)
	if errors.Is(err, io.EOF) {
		err = nil
	}
	return buf[:n], err
}

// streamsAnswer reports a successful event stream that arrives as sent, the
// response whose start a Started check reads. A compressed one, which the
// transport passes on undecoded, commits at its first byte.
func streamsAnswer(resp *http.Response) bool {
	mediaType, _, _ := mime.ParseMediaType(resp.Header.Get("Content-Type"))
	encoding := resp.Header.Get("Content-Encoding")
	return resp.StatusCode >= http.StatusOK && resp.StatusCode < http.StatusMultipleChoices &&
		mediaType == "text/event-stream" && (encoding == "" || strings.EqualFold(encoding, "identity"))
}

// readUntilStarted reads on from head until started reports the answer has
// started, the body ends or head reaches startedHeadLimit. A stream that opens
// with chunks carrying nothing yet, such as a role, and then stalls thus fails
// at the first-byte timeout while the attempt can still be retried.
func readUntilStarted(body io.Reader, head []byte, started func([]byte) bool) ([]byte, error) {
	buf := make([]byte, firstChunkSize)
	for !started(head) && len(head) < startedHeadLimit {
		n, err := body.Read(buf)
		head = append(head, buf[:n]...)
		if errors.Is(err, io.EOF) {
			return head, nil
		}
		if err != nil {
			return head, err
		}
	}
	return head, nil
}

// readUntilSettled reads on from head until refusal reports it settled, the
// body ends or head reaches startedHeadLimit, so a stream refused before any
// of its answer is whole in head before the response commits.
func readUntilSettled(body io.Reader, head []byte, refusal func([]byte) (bool, bool)) ([]byte, error) {
	buf := make([]byte, firstChunkSize)
	for len(head) < startedHeadLimit {
		if settled, _ := refusal(head); settled {
			return head, nil
		}
		n, err := body.Read(buf)
		head = append(head, buf[:n]...)
		if errors.Is(err, io.EOF) {
			return head, nil
		}
		if err != nil {
			return head, err
		}
	}
	return head, nil
}

func statusOf(resp *http.Response) int {
	if resp == nil {
		return 0
	}
	return resp.StatusCode
}

func asError(err error) *Error {
	var upstreamErr *Error
	if errors.As(err, &upstreamErr) {
		return upstreamErr
	}
	return &Error{Kind: KindInvalidRequest, Err: err}
}

// transportTrace notes how far one attempt got through the transport.
type transportTrace struct {
	connected atomic.Bool
	wrote     atomic.Bool
	onWrote   func()
}

func (t *transportTrace) clientTrace() *httptrace.ClientTrace {
	return &httptrace.ClientTrace{
		GotConn: func(httptrace.GotConnInfo) { t.connected.Store(true) },
		WroteRequest: func(info httptrace.WroteRequestInfo) {
			if info.Err == nil {
				t.wrote.Store(true)
				t.onWrote()
			}
		},
	}
}

// attemptTimers are the per-attempt timeouts: each cancels the attempt with
// its stage as the cause, and none fires once the response is ready.
type attemptTimers struct {
	mu      sync.Mutex
	cancel  context.CancelCauseFunc
	timers  map[TimeoutStage]*time.Timer
	stopped bool
}

// arm starts the timeout of a stage, or starts it anew.
func (t *attemptTimers) arm(d time.Duration, stage TimeoutStage) {
	if !enabled(d) {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.stopped {
		return
	}
	if timer := t.timers[stage]; timer != nil {
		timer.Reset(d)
		return
	}
	t.timers[stage] = time.AfterFunc(d, func() { t.cancel(&timeoutCause{stage: stage}) })
}

func (t *attemptTimers) disarm(stage TimeoutStage) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if timer := t.timers[stage]; timer != nil {
		timer.Stop()
	}
}

func (t *attemptTimers) stop() {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.stopped = true
	for _, timer := range t.timers {
		timer.Stop()
	}
}
