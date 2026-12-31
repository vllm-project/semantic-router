package gateway

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/netip"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/upstream"
)

// Upstream sends a planned call to the model backends, its fallback chain
// included; *upstream.Set implements it.
type Upstream interface {
	Execute(ctx context.Context, call *routing.Call, listener string) (*upstream.Result, error)
}

// Serving is what one request is served with, all from one configuration.
type Serving struct {
	// SystemOne serves native decision inference under this generation's own
	// listener grant. It does not enter the Chat routing pipeline.
	SystemOne http.Handler
	// RoutingDisabled preserves native inference while declining Chat and Responses.
	RoutingDisabled bool
	Engine          routing.Engine
	Upstream        Upstream
	// APIKeys, when set, are the only client keys the listener accepts.
	APIKeys []string
	// Models, when set, are the only request models the listener's LLM APIs
	// accept together, which GET /v1/models lists; the routing core enforces
	// a path's own models, which Gate gives, on the model it parses.
	Models []string
	// APIPath, when set, reads a request path under one of the listener's API
	// prefixes as the API's own path; every later step, the Gate, System One
	// and the routing core included, sees the request under that path.
	APIPath func(path string) string
	// Gate, when set, is the listener's API grant: the models it accepts on
	// a request path (nil accepts every model), or false and the detail of
	// the 404 a path it does not serve answers.
	Gate func(path string) (models []string, detail string, served bool)
	// UnservedRoute, when set, is the model a request on a path is routed as
	// when it names a model the path's API does not accept or the Router
	// does not serve; empty, such a request is refused.
	UnservedRoute func(path string) string
	// ListsLLM and ListsSystemOne say which models GET /v1/models lists: the
	// LLM APIs' as OpenAI data, the systemone API's as models.
	ListsLLM, ListsSystemOne bool
	// IdentityHeaders are dropped from client requests in addition to the
	// built-in x-authz-* identity headers: the names the configuration reads
	// a client identity from, which no authenticator in front asserts.
	IdentityHeaders []string
	// TrustIdentity, when it trusts a request, keeps those headers: the
	// listener sits behind an authenticating proxy or a trusted application.
	TrustIdentity IdentityTrust
}

// IdentityTrust is a listener's trust in client identity headers.
type IdentityTrust struct {
	// Headers keeps the identity headers instead of dropping them.
	Headers bool
	// Peers, when set, keeps them only on connections from these networks.
	Peers []netip.Prefix
}

// trusts reports whether r's identity headers are kept. It reads the TCP
// peer, never X-Forwarded-For, which any client can set.
func (t IdentityTrust) trusts(r *http.Request) bool {
	if !t.Headers {
		return false
	}
	if len(t.Peers) == 0 {
		return true
	}
	peer, err := netip.ParseAddrPort(r.RemoteAddr)
	if err != nil {
		return false
	}
	for _, prefix := range t.Peers {
		if prefix.Contains(peer.Addr().Unmap()) {
			return true
		}
	}
	return false
}

// Pinner pins the Serving of one request on a listener. The handler calls
// release once the response, a streamed body included, is written, so a
// configuration change never splits a request, its fallback chain included.
type Pinner interface {
	Pin(ctx context.Context, listener string) (serving Serving, release func(), err error)
}

// Static serves every request with the same Serving.
func Static(serving Serving) Pinner { return staticServing(serving) }

type staticServing Serving

func (s staticServing) Pin(context.Context, string) (Serving, func(), error) {
	return Serving(s), func() {}, nil
}

// Options configure a Handler.
type Options struct {
	Serving Pinner
	// Listener names the listener whose route defaults the upstream layer
	// applies.
	Listener string
	// MaxRequestBodyBytes bounds a request body. The local Envoy template
	// buffers up to 500 MiB per connection.
	MaxRequestBodyBytes int64
	// ReadTimeout bounds reading a request: the listener's timeout, which
	// bounds a whole call. Zero leaves it unbounded.
	ReadTimeout time.Duration
	// Ready reports whether the gateway can serve; /ready answers 503 until
	// it does and again while it drains. Nil means always ready.
	Ready func() bool
	// AccessLog, when set, receives one record per request.
	AccessLog func(AccessRecord)
}

// DefaultMaxRequestBodyBytes matches the local Envoy template's buffer limit.
const DefaultMaxRequestBodyBytes = 500 << 20

// Handler serves inference traffic through the routing core.
type Handler struct {
	opts Options
	// inFlight counts the requests being served, on every protocol, for a
	// drain to wait on (Drain).
	inFlight atomic.Int64
}

// NewHandler returns a Handler for opts.
func NewHandler(opts Options) (*Handler, error) {
	if opts.Serving == nil {
		return nil, errors.New("gateway: a serving source is required")
	}
	if opts.MaxRequestBodyBytes <= 0 {
		opts.MaxRequestBodyBytes = DefaultMaxRequestBodyBytes
	}
	return &Handler{opts: opts}, nil
}

func (h *Handler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	h.inFlight.Add(1)
	defer h.inFlight.Add(-1)
	if h.serveProbe(w, r) {
		return
	}
	if h.opts.ReadTimeout > 0 && r.Body != nil && r.Body != http.NoBody {
		// The listener's timeout bounds a whole call, so it bounds reading
		// the body too: a client that stalls it holds neither the connection
		// nor the configuration generation the request pins. Once the body
		// ends, the server lifts the deadline.
		_ = http.NewResponseController(w).SetReadDeadline(time.Now().Add(h.opts.ReadTimeout))
	}
	cw := &countingWriter{ResponseWriter: w}
	x := &exchange{record: newAccessRecord(r)}
	defer h.logAccess(x, cw)
	h.serveRequest(cw, r, x)
}

func (h *Handler) serveRequest(w http.ResponseWriter, r *http.Request, x *exchange) {
	ctx := r.Context()
	serving, release, err := h.opts.Serving.Pin(ctx, h.opts.Listener)
	if err != nil {
		writeError(w, http.StatusServiceUnavailable, "unavailable", "The router is not serving.")
		return
	}
	defer release()
	r = withAPIPath(r, serving.APIPath)
	// A trailing slash names the same path everywhere else in the request
	// path, so the listing is not sent to the listener's API gate as an
	// unknown path.
	listing := isModelsListing(r.Method, r.URL.Path)
	if listing {
		// Both the routing core and System One must see the canonical listing path.
		r = withAPIPath(r, func(string) string { return "/v1/models" })
	}
	models := serving.Models
	if serving.Gate != nil && !listing {
		allowed, detail, served := serving.Gate(r.URL.Path)
		if !served {
			writeDetail(w, http.StatusNotFound, detail)
			return
		}
		models = allowed
	}
	// With Chat routing off (Engine mode), or on a listener that serves no
	// LLM API, the System One model list answers GET /v1/models, which the
	// System One SDKs read.
	systemOneModels := listing && serving.SystemOne != nil && (serving.RoutingDisabled || (serving.ListsSystemOne && !serving.ListsLLM))
	if isSystemOnePath(r.URL.Path) || systemOneModels {
		if serving.SystemOne == nil {
			http.NotFound(w, r)
			return
		}
		// A System One request's calls act for its client too, so it
		// keeps the authenticator's outputs only from a trusted sender.
		if !serving.TrustIdentity.trusts(r) {
			for name := range headerSet(append(append([]string(nil), identityHeaders...), serving.IdentityHeaders...)) {
				r.Header.Del(name)
			}
		}
		serving.SystemOne.ServeHTTP(w, r)
		return
	}
	keys := newAPIKeys(serving.APIKeys)
	if !keys.check(r) {
		writeUnauthorized(w)
		return
	}
	if serving.RoutingDisabled {
		writeError(w, http.StatusNotFound, "routing_disabled", "Chat routing is disabled for this instance.")
		return
	}
	if r.URL.Path == "/" && (r.Method == http.MethodGet || r.Method == http.MethodHead) {
		writeError(w, http.StatusNotFound, "not_found",
			"Unknown endpoint: GET /. Use POST /v1/chat/completions or GET /v1/models.")
		return
	}
	if listing && serving.ListsSystemOne && serving.SystemOne != nil {
		h.serveListing(w, r, serving, x, keys)
		return
	}
	keys.strip(r)
	route := ""
	if serving.UnservedRoute != nil && !listing {
		route = serving.UnservedRoute(r.URL.Path)
	}
	h.serveRouted(w, r, serving, x, models, route)
}

// isModelsListing reports whether the request asks for the model list, with
// or without the trailing slash a base URL may contribute.
func isModelsListing(method, path string) bool {
	return method == http.MethodGet && strings.TrimSuffix(path, "/") == "/v1/models"
}

// isSystemOnePath reports whether a path is one of the System One API's.
func isSystemOnePath(path string) bool {
	switch path {
	case "/v1/systemone", "/v1/systemone/batch", "/v1/decisions", "/v1/systemone/models", "/v1/systemone/rules":
		return true
	}
	return false
}

// serveListing answers GET /v1/models on a listener that serves LLM APIs and
// systemone: the LLM models as OpenAI data, with the System One listing's
// models beside them. A listing that already carries models, the empty
// catalog Codex asks for, stays as the routing core wrote it.
func (h *Handler) serveListing(w http.ResponseWriter, r *http.Request, serving Serving, x *exchange, keys *apiKeys) {
	// The systemone listing checks the listener's key itself, so it gets the
	// request before the credential is removed; the routed listing forwards a
	// request that carries none.
	systemOneRequest := r.Clone(r.Context())
	keys.strip(r)
	llm := newBufferedResponse()
	h.serveRouted(llm, r, serving, x, serving.Models, "")
	systemOne := newBufferedResponse()
	serving.SystemOne.ServeHTTP(systemOne, systemOneRequest)
	var listed, native map[string]json.RawMessage
	if llm.status != http.StatusOK || json.Unmarshal(llm.body.Bytes(), &listed) != nil || listed == nil ||
		listed["models"] != nil || systemOne.status != http.StatusOK || json.Unmarshal(systemOne.body.Bytes(), &native) != nil ||
		native["models"] == nil {
		llm.writeTo(w)
		return
	}
	listed["models"] = native["models"]
	body, err := json.Marshal(listed)
	if err != nil {
		llm.writeTo(w)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(body)
}

// serveRouted serves a request through the routing core, accepting the
// request models in models (nil accepts every model) and routing any other
// as route when one is set.
func (h *Handler) serveRouted(w http.ResponseWriter, r *http.Request, serving Serving, x *exchange, models []string, route string) {
	ctx := routing.WithUnservedModelRoute(routing.WithAPIPath(routing.WithListenerModels(r.Context(), models), serving.APIPath), route)
	x.record.RequestID = r.Header.Get(headers.RequestID)
	body, err := readBody(r, h.opts.MaxRequestBodyBytes)
	if err != nil {
		writeBodyReadError(w, r, err)
		return
	}
	var strip map[string]bool
	if !serving.TrustIdentity.trusts(r) {
		strip = headerSet(append(append([]string(nil), identityHeaders...), serving.IdentityHeaders...))
	}
	req := routingRequest(r, body, strip)
	x.record.RequestID = req.Header.Get(headers.RequestID)
	plan, err := serving.Engine.Plan(ctx, req)
	if err != nil {
		writeError(w, http.StatusInternalServerError, "routing_error", "The router could not process the request.")
		return
	}
	finishErr := h.serve(ctx, w, serving, plan, x)
	plan.Finish(finishErr)
	if finishErr != nil && ctx.Err() == nil && errors.Is(finishErr, errResponseStarted) {
		// The headers are out, so the client learns of the failure the way
		// Envoy tells it: the stream is reset rather than ended cleanly.
		panic(http.ErrAbortHandler)
	}
}

var errResponseStarted = errors.New("the response failed after it started")

// writeEarlyHints sends hints as a 103 Early Hints response, then takes them
// off the header map the final response starts from.
func writeEarlyHints(w http.ResponseWriter, hints routing.Header) {
	header := w.Header()
	for _, field := range hints {
		header.Add(field.Name, field.Value)
	}
	w.WriteHeader(http.StatusEarlyHints)
	for _, field := range hints {
		header.Del(field.Name)
	}
}

// serve answers a plan and returns why the exchange ended early, the local
// reply it answered with, or nil.
func (h *Handler) serve(ctx context.Context, w http.ResponseWriter, serving Serving, plan *routing.Plan, x *exchange) error {
	if plan.Immediate != nil {
		return transportError(ctx, writeResponse(w, plan.Immediate))
	}
	if len(plan.EarlyHints) > 0 {
		writeEarlyHints(w, plan.EarlyHints)
	}
	resp, closeBody, err := h.forward(ctx, serving, plan, x)
	if err != nil {
		if ctx.Err() == nil {
			writeError(w, http.StatusInternalServerError, "routing_error", "The router could not process the response.")
		}
		return transportError(ctx, err)
	}
	defer closeBody()
	if err := writeResponse(w, resp); err != nil {
		return transportError(ctx, err)
	}
	if x.local != nil {
		return x.local
	}
	return nil
}

// forward sends the planned call upstream and runs the response phases. The
// caller closes the upstream body once the client response is written.
//
// A local reply skips the response phases: Envoy's ext_proc ends processing
// on Envoy's own local replies, so behind Envoy the client gets the reply as
// it is. Here the session names the model in its header. It then ends with the
// reply, as x.local, so it knows what the client got.
func (h *Handler) forward(ctx context.Context, serving Serving, plan *routing.Plan, x *exchange) (*routing.Response, func(), error) {
	sent := time.Now()
	result, err := serving.Upstream.Execute(ctx, plan.Call, h.opts.Listener)
	if err != nil {
		if ctx.Err() != nil {
			return nil, nil, ctx.Err()
		}
		x.record.UpstreamServiceTime = time.Since(sent)
		reply := localReply(err)
		x.local = &routing.LocalReply{Status: reply.StatusCode, Failure: string(upstream.KindOf(err))}
		return verbatim(reply, plan), func() {}, nil
	}
	x.record.UpstreamServiceTime = time.Since(sent)
	if result.Immediate != nil {
		// The fallback chain answered without a backend.
		return result.Immediate, func() {}, nil
	}
	resp := result.Response
	if resp.Endpoint.Host != "" {
		x.record.UpstreamHost = resp.Endpoint.Address()
	}
	closeBody := func() { _ = resp.Body.Close() }
	if resp.Local != nil {
		x.local = &routing.LocalReply{Status: resp.StatusCode, Failure: string(resp.Local.Kind)}
		return verbatim(resp, plan), closeBody, nil
	}
	out, err := serving.Engine.Respond(ctx, plan, &routing.UpstreamResponse{
		Status:   resp.StatusCode,
		Header:   routingHeader(resp.Header),
		Body:     responseBody(plan.Call, resp),
		Deadline: resp.Deadline,
	})
	if err != nil {
		closeBody()
		return nil, nil, err
	}
	return out, closeBody, nil
}

// responseBody is nil for a response that has no body, as Envoy then ends the
// stream with the headers. Content-Length: 0 is deliberately not in that set:
// it must still run the response-body phase so a successful reply with a
// missing completion body is rejected like any other empty body, regardless
// of HTTP framing.
func responseBody(call *routing.Call, resp *upstream.Response) io.Reader {
	switch {
	case call.Request.Header.Get(":method") == http.MethodHead,
		resp.StatusCode == http.StatusNoContent, resp.StatusCode == http.StatusNotModified:
		return nil
	default:
		return resp.Body
	}
}

// localReply stands in for a failure the upstream layer reports as an error
// rather than as Envoy's local reply, and reaches the client as one does.
func localReply(err error) *upstream.Response {
	status := http.StatusServiceUnavailable
	var upstreamErr *upstream.Error
	if errors.As(err, &upstreamErr) {
		status = upstreamErr.StatusCode()
	}
	text := http.StatusText(status)
	return &upstream.Response{
		StatusCode: status,
		Header:     http.Header{"Content-Type": {"text/plain"}, "Content-Length": {strconv.Itoa(len(text))}},
		Body:       io.NopCloser(strings.NewReader(text)),
	}
}

// verbatim is a local reply as the client receives it, with no response
// phase applied but what the plan's session says of it in the header. Local
// replies are short plain text, so the body is read whole.
func verbatim(resp *upstream.Response, plan *routing.Plan) *routing.Response {
	body, _ := io.ReadAll(resp.Body)
	return &routing.Response{Status: resp.StatusCode, Header: append(routingHeader(resp.Header), plan.LocalReplyHeader()...), Body: body}
}

func routingHeader(h http.Header) routing.Header {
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

// writeResponse writes a client response; a streamed body is flushed chunk by
// chunk. A failure after the headers went out wraps errResponseStarted.
func writeResponse(w http.ResponseWriter, resp *routing.Response) error {
	header := w.Header()
	for _, field := range resp.Header {
		header.Add(field.Name, field.Value)
	}
	if !resp.Header.Has("content-type") {
		// Envoy sends no content type the response lacks; Go would sniff one.
		header["Content-Type"] = nil
	}
	w.WriteHeader(resp.Status)
	if resp.Stream == nil {
		// Go refuses any write after a status that carries no body, and wraps
		// the refusal as a failure after the headers went out. A 204 or 304
		// has no body to send, so stop at the status rather than reporting the
		// refusal as a broken response.
		if !statusAllowsBody(resp.Status) {
			return nil
		}
		if _, err := w.Write(resp.Body); err != nil {
			return errors.Join(errResponseStarted, err)
		}
		return nil
	}
	controller := http.NewResponseController(w)
	if err := controller.Flush(); err != nil {
		return errors.Join(errResponseStarted, err)
	}
	for {
		chunk, err := resp.Stream.Next()
		if errors.Is(err, io.EOF) {
			return nil
		}
		if err != nil {
			return errors.Join(errResponseStarted, err)
		}
		if _, err := w.Write(chunk); err != nil {
			return errors.Join(errResponseStarted, err)
		}
		if err := controller.Flush(); err != nil {
			return errors.Join(errResponseStarted, err)
		}
	}
}

// statusAllowsBody reports whether a response status may carry a body. Go's
// ResponseWriter rejects a write after 204 and 304, so writeResponse must stop
// at the status for those rather than treat the refusal as a broken response.
func statusAllowsBody(status int) bool {
	return status != http.StatusNoContent && status != http.StatusNotModified
}

// transportError reports why the exchange ended early: the client's
// cancellation or deadline wins over the write error it caused.
func transportError(ctx context.Context, err error) error {
	if err == nil {
		return nil
	}
	if ctxErr := ctx.Err(); ctxErr != nil {
		return ctxErr
	}
	return err
}

var errBodyTooLarge = errors.New("request body too large")

func writeBodyReadError(w http.ResponseWriter, r *http.Request, err error) {
	if r != nil && r.ProtoMajor == 1 {
		w.Header().Set("Connection", "close")
	}
	var sizeErr *http.MaxBytesError
	switch {
	case errors.Is(err, errBodyTooLarge), errors.As(err, &sizeErr):
		writeError(w, http.StatusRequestEntityTooLarge, "request_too_large", "The request body is too large.")
	case errors.Is(err, os.ErrDeadlineExceeded):
		writeError(w, http.StatusRequestTimeout, "request_timeout", "The request body did not arrive in time.")
	default:
		writeError(w, http.StatusBadRequest, "invalid_request_body", "The request body could not be read.")
	}
}

func readBody(r *http.Request, limit int64) ([]byte, error) {
	if r.Body == nil || r.Body == http.NoBody {
		return nil, nil
	}
	if r.ContentLength > limit {
		return nil, errBodyTooLarge
	}
	body, err := io.ReadAll(io.LimitReader(r.Body, limit+1))
	if err != nil {
		return nil, err
	}
	if int64(len(body)) > limit {
		return nil, errBodyTooLarge
	}
	return body, nil
}

// writeError answers with an OpenAI-style error the gateway itself produces.
func writeError(w http.ResponseWriter, status int, code, message string) {
	kind := "server_error"
	if status < http.StatusInternalServerError {
		kind = "invalid_request_error"
	}
	body, _ := json.Marshal(map[string]map[string]string{
		"error": {"message": message, "type": kind, "code": code},
	})
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Content-Length", strconv.Itoa(len(body)))
	w.WriteHeader(status)
	_, _ = w.Write(body)
}

// withAPIPath is r as the API it asks for sees it: its path without the
// listener's prefix for the API, the query and the rest of the request as the
// client sent them. The client's own request is left untouched.
func withAPIPath(r *http.Request, apiPath func(string) string) *http.Request {
	if apiPath == nil {
		return r
	}
	path := apiPath(r.URL.Path)
	if path == r.URL.Path {
		return r
	}
	clone := r.Clone(r.Context())
	clone.URL.Path, clone.URL.RawPath = path, ""
	clone.RequestURI = clone.URL.RequestURI()
	return clone
}
