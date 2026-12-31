package routing

import (
	"context"
	"errors"
	"fmt"
	"io"
	"strconv"
	"sync"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
)

// RouteHeader is the request header whose value selects the upstream route:
// the local Envoy template's route table matches it exactly on provider model
// names.
const RouteHeader = headers.VSRRouteModel

// Engine is the transport-agnostic routing core shared by every gateway mode.
type Engine interface {
	// Plan resolves the entrypoint and recipe, evaluates signals, the decision
	// and request-side plugins, and returns what to do with the request. The
	// caller ends the request with Plan.Finish.
	Plan(ctx context.Context, req *Request) (*Plan, error)
	// Respond runs response-side plugins on the upstream response and returns
	// what the client receives.
	Respond(ctx context.Context, plan *Plan, resp *UpstreamResponse) (*Response, error)
}

// Request is a client request as a gateway's HTTP connection manager presents
// it: pseudo-headers first, then the client's headers.
type Request struct {
	Header Header
	Body   []byte
}

// Plan is what the routing core decided for one request.
type Plan struct {
	// Immediate is the client response when the core answers itself.
	Immediate *Response
	// Call is the upstream call otherwise.
	Call     *Call
	Budget   Budget
	Evidence Evidence
	// EarlyHints are the routing facts a session reports once it has routed
	// the request, for a gateway to send before the upstream call; empty when
	// the client did not ask.
	EarlyHints Header

	session Session
	finish  sync.Once
}

// Call is one upstream call.
type Call struct {
	// Route is the route key: the RouteHeader value Envoy's route table would
	// match. Empty means the default route.
	Route string
	// Request is the upstream request after every request-phase effect.
	Request Request
	// Fallback prepares the next candidate when the call fails; nil when the
	// session offers no fallback.
	Fallback Fallback
	// Reliability overrides the provider model's timeouts and retries for
	// this call, lowest first: the decision's, then a request-graph step's.
	// Each merges over the ones before it; none keeps the provider model's.
	Reliability []*Reliability
	// ResponseStartDeadline bounds the wait for a response to commit, or for
	// an answer that Streamed reads whole to start, across retries. A zero
	// deadline leaves the call's existing timeouts in effect. The accepted
	// response body keeps its own timeouts.
	ResponseStartDeadline time.Time
	// Started, when set, reports whether the first bytes of a streamed
	// response carry the start of the answer. The call's first-byte timeout
	// runs until they do, so a stream that opens with chunks that carry
	// nothing yet, such as a role, and then stalls can still be retried or
	// fall back. Without it the first byte counts.
	Started func(head []byte) bool
	// Streamed, when set, asks for an answer that the client gets whole as a
	// stream. A call with a first-byte timeout or a ResponseStartDeadline is sent
	// so, since a backend sends the first byte of a whole answer with its last.
	Streamed *StreamedAnswer
	// Refusal, when set, reads the first bytes of a successful event stream
	// for the provider refusing to answer: settled once they carry the
	// answer's start or the stream's end, refused when the stream ended
	// refused with none of the answer. A refused call is a failure the
	// call's Fallback may act on (FailureRefusal), before the client
	// receives any of it.
	Refusal func(head []byte) (settled, refused bool)
}

// Budget bounds the work for one request.
type Budget struct {
	// Deadline is when the request must finish; zero means none.
	Deadline time.Time
}

// Response is what the client receives.
type Response struct {
	Status int
	// Header holds regular headers; Status carries ":status".
	Header Header
	// Body is the buffered body. It is nil when Stream is set.
	Body []byte
	// Stream yields the body chunk by chunk for a streamed response.
	Stream BodyStream
}

// BodyStream yields a streamed response body.
type BodyStream interface {
	// Next returns the next chunk for the client, and io.EOF after the last.
	Next() ([]byte, error)
}

// UpstreamResponse is the backend's response as the gateway received it.
type UpstreamResponse struct {
	Status int
	// Header holds regular headers.
	Header Header
	// Body is the response body; nil when the response has none.
	Body io.Reader
	// Deadline is the upstream call's total deadline, for response phases
	// that continue the call. Zero means there is no deadline to inherit.
	Deadline time.Time
}

// Options configure an Engine.
type Options struct {
	// MaxBufferedBodyBytes bounds a buffered upstream response body.
	MaxBufferedBodyBytes int64
	// Limits bound header maps after mutation.
	Limits Limits
	// ExecutesFallback declares that the caller runs Call.Fallback itself (the
	// native gateway does). The engine then attaches the session's fallback to
	// each planned call, and the session stops falling back in its response
	// phases. Without it the session behaves as behind Envoy.
	ExecutesFallback bool
}

// DefaultOptions match the local Envoy template, which buffers up to 500 MiB
// per connection.
var DefaultOptions = Options{MaxBufferedBodyBytes: 500 << 20, Limits: DefaultLimits}

// ErrBufferLimit reports an upstream body larger than MaxBufferedBodyBytes.
var ErrBufferLimit = errors.New("buffered body exceeds the limit")

// ErrResponseCommitted reports an immediate response requested after the
// response headers reached the client, which Envoy cannot honor either.
var ErrResponseCommitted = errors.New("immediate response after the response headers were sent")

// NewEngine returns the Engine that drives p's sessions with the local Envoy
// template's processing mode (headers sent both ways; bodies buffered both
// ways unless a response-headers effect streams the response body) and
// applies their effects with Envoy's rules.
func NewEngine(p Processor, opts Options) Engine {
	if opts.MaxBufferedBodyBytes <= 0 {
		opts.MaxBufferedBodyBytes = DefaultOptions.MaxBufferedBodyBytes
	}
	if opts.Limits == (Limits{}) {
		opts.Limits = DefaultLimits
	}
	return &engine{processor: p, opts: opts}
}

type engine struct {
	processor Processor
	opts      Options
}

// Finish ends the request lifecycle with err as Session.Close takes it: nil
// when the response was delivered, a *LocalReply when the gateway answered
// for a backend that did not, and another error when the transport ended the
// request early. Only the first call counts.
func (p *Plan) Finish(err error) {
	if p == nil || p.session == nil {
		return
	}
	p.finish.Do(func() { p.session.Close(err) })
}

// LocalReplyHeader is what the session adds to a local reply for the planned call.
func (p *Plan) LocalReplyHeader() Header {
	if session, ok := p.session.(LocalReplySession); ok {
		return session.LocalReplyHeader()
	}
	return nil
}

func (e *engine) Plan(ctx context.Context, req *Request) (*Plan, error) {
	if req == nil {
		return nil, errors.New("routing: nil request")
	}
	session, err := e.processor.Open(ctx)
	if err != nil {
		return nil, err
	}
	plan := &Plan{session: session}
	if deadline, ok := ctx.Deadline(); ok {
		plan.Budget.Deadline = deadline
	}
	upstream := Request{Header: req.Header.Clone(), Body: req.Body}
	reroute := false
	hasBody := len(req.Body) > 0

	effect, err := session.RequestHeaders(req.Header.Clone(), !hasBody)
	if err == nil {
		err = e.applyRequestEffect(plan, &upstream, effect, false, &reroute)
	}
	if err == nil && plan.Immediate == nil && hasBody {
		effect, err = session.RequestBody(req.Body, true)
		if err == nil {
			err = e.applyRequestEffect(plan, &upstream, effect, true, &reroute)
		}
	}
	if err != nil {
		plan.Finish(err)
		return nil, err
	}
	plan.Evidence = session.Evidence()
	if plan.Immediate == nil {
		// Envoy picks the route from the original headers and picks again from
		// the mutated headers only after an effect clears its route cache.
		route := req.Header.Get(RouteHeader)
		if reroute {
			route = upstream.Header.Get(RouteHeader)
		}
		plan.Call = &Call{Route: route, Request: upstream}
		if fallbackSession, ok := session.(FallbackSession); ok && e.opts.ExecutesFallback {
			plan.Call.Fallback = fallbackSession.Fallback()
		}
		if reliabilitySession, ok := session.(ReliabilitySession); ok {
			if override := reliabilitySession.Reliability(); override != nil {
				plan.Call.Reliability = []*Reliability{override}
			}
		}
		if startSession, ok := session.(ResponseStartSession); ok {
			plan.Call.Started = startSession.ResponseStarted()
		}
		if answerSession, ok := session.(StreamedAnswerSession); ok {
			plan.Call.Streamed = answerSession.StreamedAnswer()
		}
		if refusalSession, ok := session.(ResponseRefusalSession); ok {
			plan.Call.Refusal = refusalSession.ResponseRefusal()
		}
		if hintsSession, ok := session.(EarlyHintsSession); ok {
			plan.EarlyHints = hintsSession.EarlyHints()
		}
	}
	return plan, nil
}

func (e *engine) applyRequestEffect(plan *Plan, msg *Request, effect *Effect, bodyPhase bool, reroute *bool) error {
	if effect == nil {
		return nil
	}
	if effect.Immediate != nil {
		plan.Immediate = RenderImmediate(effect.Immediate, e.opts.Limits)
		return nil
	}
	if err := ApplyHeaderMutation(&msg.Header, effect.Header, false, e.opts.Limits); err != nil {
		return err
	}
	if bodyPhase && effect.Body != nil {
		if err := CheckContentLength(msg.Header, effect.Body); err != nil {
			return err
		}
		msg.Body = ApplyBodyMutation(msg.Body, effect.Body)
	}
	if effect.ClearRouteCache && effect.Header != nil {
		*reroute = true
	}
	return nil
}

func (e *engine) Respond(ctx context.Context, plan *Plan, resp *UpstreamResponse) (*Response, error) {
	if plan == nil || plan.session == nil || plan.Call == nil || resp == nil {
		return nil, errors.New("routing: Respond needs a planned call and its upstream response")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	session := plan.session
	defer func() { plan.Evidence = session.Evidence() }()
	if receiver, ok := session.(interface{ SetUpstreamDeadline(time.Time) }); ok {
		receiver.SetUpstreamDeadline(resp.Deadline)
	}

	header := Header{{Name: ":status", Value: strconv.Itoa(resp.Status)}}
	for _, field := range resp.Header {
		header.Add(field.Name, field.Value)
	}
	hasBody := resp.Body != nil
	effect, err := session.ResponseHeaders(header.Clone(), !hasBody)
	if err != nil {
		return nil, err
	}
	if effect != nil && effect.Immediate != nil {
		return RenderImmediate(effect.Immediate, e.opts.Limits), nil
	}
	streamed := effect != nil && effect.ResponseBodyMode == BodyModeStreamed
	if err = ApplyHeaderMutation(&header, headerMutationOf(effect), streamed, e.opts.Limits); err != nil {
		return nil, err
	}
	if !hasBody {
		return clientResponse(header, nil), nil
	}
	if streamed {
		out := clientResponse(header, nil)
		out.Stream = &bodyStream{ctx: ctx, session: session, upstream: resp.Body, buf: make([]byte, 32<<10)}
		return out, nil
	}

	body, err := readBounded(resp.Body, e.opts.MaxBufferedBodyBytes)
	if err != nil {
		return e.cutBody(ctx, session, err)
	}
	effect, err = session.ResponseBody(body, true)
	if err != nil {
		return nil, err
	}
	if effect != nil && effect.Immediate != nil {
		return RenderImmediate(effect.Immediate, e.opts.Limits), nil
	}
	if err = ApplyHeaderMutation(&header, headerMutationOf(effect), false, e.opts.Limits); err != nil {
		return nil, err
	}
	if effect != nil && effect.Body != nil {
		if err = CheckContentLength(header, effect.Body); err != nil {
			return nil, err
		}
		body = ApplyBodyMutation(body, effect.Body)
	}
	return clientResponse(header, body), nil
}

// cutBody answers for a buffered upstream body that failed to arrive whole:
// with the session's answer when it gives one, else with err, which the
// gateway ends the request on. A body over the buffer limit or a request its
// client left keeps its error.
func (e *engine) cutBody(ctx context.Context, session Session, err error) (*Response, error) {
	cut, ok := session.(CutBodySession)
	if !ok || ctx.Err() != nil || errors.Is(err, ErrBufferLimit) {
		return nil, err
	}
	effect, cutErr := cut.ResponseBodyCut(err)
	if cutErr != nil {
		return nil, cutErr
	}
	if effect == nil || effect.Immediate == nil {
		return nil, err
	}
	return RenderImmediate(effect.Immediate, e.opts.Limits), nil
}

func headerMutationOf(effect *Effect) *HeaderMutation {
	if effect == nil {
		return nil
	}
	return effect.Header
}

func clientResponse(header Header, body []byte) *Response {
	status, _ := strconv.Atoi(header.Get(":status"))
	return &Response{Status: status, Header: header.WithoutPseudo(), Body: body}
}

func readBounded(r io.Reader, limit int64) ([]byte, error) {
	body, err := io.ReadAll(io.LimitReader(r, limit+1))
	if err != nil {
		return nil, err
	}
	if int64(len(body)) > limit {
		return nil, fmt.Errorf("%w (%d bytes)", ErrBufferLimit, limit)
	}
	return body, nil
}

// bodyStream runs the response-body phase on each upstream chunk once the
// headers have been forwarded. Header mutations in these effects are ignored,
// as Envoy ignores them after the headers are sent.
type bodyStream struct {
	ctx      context.Context
	session  Session
	upstream io.Reader
	buf      []byte
	// end is why the upstream body ended: io.EOF, or what cut it off.
	end  error
	done bool
}

func (s *bodyStream) Next() ([]byte, error) {
	for !s.done {
		if s.end != nil {
			s.done = true
			out, err := s.finish()
			if err != nil || len(out) > 0 {
				return out, err
			}
			break
		}
		var n int
		n, s.end = s.upstream.Read(s.buf)
		if n == 0 {
			continue
		}
		out, err := s.process(append([]byte(nil), s.buf[:n]...), false)
		if err != nil || len(out) > 0 {
			return out, err
		}
	}
	return nil, io.EOF
}

// finish is the last the client gets once the upstream body ended. A body that
// broke off ends with what the session says of it, so that half an answer does
// not pass for a whole one, or else with the error, on which the gateway breaks
// the client's connection; that is also what a client that left gets.
func (s *bodyStream) finish() ([]byte, error) {
	if errors.Is(s.end, io.EOF) {
		return s.process(nil, true)
	}
	cut, ok := s.session.(CutBodySession)
	if !ok || s.ctx.Err() != nil {
		return nil, s.end
	}
	out, err := s.apply(nil, func() (*Effect, error) { return cut.ResponseStreamCut(s.end) })
	if err == nil && len(out) == 0 {
		return nil, s.end
	}
	return out, err
}

func (s *bodyStream) process(chunk []byte, endOfStream bool) ([]byte, error) {
	return s.apply(chunk, func() (*Effect, error) { return s.session.ResponseBody(chunk, endOfStream) })
}

// apply is what the client gets of chunk after a phase's effect on it.
func (s *bodyStream) apply(chunk []byte, phase func() (*Effect, error)) ([]byte, error) {
	effect, err := phase()
	if err != nil {
		return nil, err
	}
	if effect == nil {
		return chunk, nil
	}
	if effect.Immediate != nil {
		return nil, ErrResponseCommitted
	}
	return ApplyBodyMutation(chunk, effect.Body), nil
}
