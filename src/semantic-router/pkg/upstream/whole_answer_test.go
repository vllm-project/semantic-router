package upstream

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// tokens joins the tokens of a stream. The event "busy" is the backend's error.
type tokens struct{ strings.Builder }

func (t *tokens) Started() bool { return strings.Contains(t.String(), "data: token") }

func (t *tokens) Ended() bool { return strings.Contains(t.String(), "data: end") }

func (t *tokens) Whole() (int, []byte, error) {
	switch stream := t.String(); {
	case strings.Contains(stream, "data: busy"):
		return http.StatusTooManyRequests, []byte(`{"error":"busy"}`), nil
	case !strings.Contains(stream, "data: end"):
		return 0, nil, io.ErrUnexpectedEOF
	default:
		answer, err := json.Marshal(strings.Count(stream, "data: token"))
		return http.StatusOK, answer, err
	}
}

// wantsWhole is a request for a whole answer that can be asked for as a stream.
func wantsWhole(routeKey string, timeouts Timeouts, retry *RetryPolicy) *Request {
	req := withTimeouts(post(routeKey), timeouts)
	req.Policy.Retry = retry
	req.Header.Set("Accept-Encoding", "gzip")
	req.Streamed = &routing.StreamedAnswer{
		Ask:     func(body []byte) []byte { return bytes.Replace(body, []byte(`{`), []byte(`{"stream":true,`), 1) },
		Started: startedAtToken,
		Read:    func() routing.AnswerReader { return &tokens{} },
	}
	return req
}

// writes streams its events, each after pause.
func writes(pause time.Duration, events ...string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		for _, event := range events {
			select {
			case <-time.After(pause):
			case <-r.Context().Done():
				return
			}
			_, _ = io.WriteString(w, "data: "+event+"\n\n")
			w.(http.Flusher).Flush()
		}
		if events[len(events)-1] == "stalls" {
			<-r.Context().Done()
		}
	}
}

// A backend sends a whole answer when it has written all of it. One that writes for
// longer than the first-byte timeout answers all the same, since it is asked for a stream.
func TestDoAsksForAWholeAnswerAsAStream(t *testing.T) {
	var body, encoding atomic.Value
	server := backend(t, func(w http.ResponseWriter, r *http.Request) {
		sent, _ := io.ReadAll(r.Body)
		body.Store(string(sent))
		encoding.Store(r.Header.Get("Accept-Encoding"))
		writes(60*time.Millisecond, "role", "token", "token", "token", "token", "token", "end")(w, r)
	})
	set := newSet(t, Options{}, clusterOf("writes", endpointOf(t, "e", server)))
	req := wantsWhole("writes", Timeouts{FirstByte: 200 * time.Millisecond, Idle: 200 * time.Millisecond}, nil)
	resp, err := set.Do(t.Context(), req)
	if err != nil {
		t.Fatal(err)
	}
	if resp.Local != nil || resp.StatusCode != http.StatusOK || resp.BodyEmpty ||
		resp.Header.Get("Content-Type") != "application/json" || resp.Header.Get("Content-Length") != "1" {
		t.Fatalf("local = %v, status = %d, empty = %t, header = %v", resp.Local, resp.StatusCode, resp.BodyEmpty, resp.Header)
	}
	if answer, err := readAll(t, resp); err != nil || answer != "5" {
		t.Fatalf("answer = %q, err = %v", answer, err)
	}
	if body.Load() != `{"stream":true,"model":"m","messages":[]}` || encoding.Load() != "identity" {
		t.Fatalf("the backend got %v, Accept-Encoding %v", body.Load(), encoding.Load())
	}
	if string(req.Body) != `{"model":"m","messages":[]}` || req.Header.Get("Accept-Encoding") != "gzip" {
		t.Fatalf("the caller's request became %s, %v", req.Body, req.Header)
	}
	assertIdle(t, set)
}

// Without a first-byte timeout there is nothing to tell apart, and the answer comes as
// the backend sends it.
func TestDoAsksForAWholeAnswerWithoutAFirstByteTimeout(t *testing.T) {
	set := newSet(t, Options{}, clusterOf("whole", endpointOf(t, "e", backend(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.Copy(w, r.Body)
	}))))
	resp, err := set.Do(t.Context(), wantsWhole("whole", Timeouts{}, nil))
	if err != nil {
		t.Fatal(err)
	}
	if answer, err := readAll(t, resp); err != nil || answer != `{"model":"m","messages":[]}` {
		t.Fatalf("answer = %q, err = %v", answer, err)
	}
}

// A model that takes over has a deadline to start its answer, not to have written all of
// it. So a whole answer is asked for as a stream there too, and each try has to start in
// time, also behind one that broke off.
func TestDoGivesAWholeAnswerTimeToStart(t *testing.T) {
	retry := &RetryPolicy{NumRetries: 1, On: ParseRetryOn("reset"), BackOffBase: time.Millisecond, BackOffMax: time.Millisecond}
	late := func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		<-r.Context().Done()
		_, _ = io.WriteString(w, `{"answer":1}`)
	}
	for name, tc := range map[string]struct {
		tries  []http.HandlerFunc
		status int
		answer string
	}{
		"writes for longer":             {[]http.HandlerFunc{writes(60*time.Millisecond, "role", "token", "token", "token", "token", "token", "token", "end")}, http.StatusOK, "6"},
		"stalls before its first token": {[]http.HandlerFunc{writes(0, "role", "stalls")}, http.StatusGatewayTimeout, ""},
		"answers whole, and too late":   {[]http.HandlerFunc{late}, http.StatusGatewayTimeout, ""},
		"breaks off, and starts again":  {[]http.HandlerFunc{writes(0, "token"), writes(60*time.Millisecond, "token", "token", "token", "token", "token", "token", "end")}, http.StatusOK, "6"},
		"breaks off, and stalls then":   {[]http.HandlerFunc{writes(0, "token"), writes(0, "role", "stalls")}, http.StatusGatewayTimeout, ""},
		"breaks off when it is over":    {[]http.HandlerFunc{writes(60*time.Millisecond, "token", "token", "token", "token", "token", "token")}, http.StatusGatewayTimeout, ""},
	} {
		t.Run(name, func(t *testing.T) {
			var asked atomic.Int32
			set := newSet(t, Options{}, clusterOf("starts", endpointOf(t, "e", backend(t, func(w http.ResponseWriter, r *http.Request) {
				tc.tries[min(int(asked.Add(1)), len(tc.tries))-1](w, r)
			}))))
			req := wantsWhole("starts", Timeouts{Total: 10 * time.Second}, retry)
			start := time.Now()
			req.ResponseStartDeadline = start.Add(300 * time.Millisecond)
			resp, err := set.Do(t.Context(), req)
			if err != nil {
				t.Fatal(err)
			}
			answer, err := readAll(t, resp)
			if err != nil || resp.StatusCode != tc.status || tc.answer != "" && answer != tc.answer || int(asked.Load()) != len(tc.tries) || time.Since(start) > 5*time.Second {
				t.Fatalf("status = %d, answer = %q, asked %d times, after %v, err = %v", resp.StatusCode, answer, asked.Load(), time.Since(start), err)
			}
			if resp.Local != nil && (resp.Local.Kind != KindTimeout || resp.Local.Stage != StageTotal) {
				t.Fatalf("local = %v", resp.Local)
			}
			assertIdle(t, set)
		})
	}
}

// A stream that reaches the read-ahead limit before its answer starts still has to
// start within the call's response start deadline; reading ahead is not starting.
func TestDoKeepsTheStartDeadlineAfterAHeadLimit(t *testing.T) {
	frame := "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"" +
		strings.Repeat("a", 300<<10) + "\"}}]}\n\n"
	set := newSet(t, Options{}, clusterOf("head", endpointOf(t, "e", backend(t, func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, frame)
		w.(http.Flusher).Flush()
		<-r.Context().Done()
	}))))
	req := wantsWhole("head", Timeouts{Total: 10 * time.Second}, nil)
	start := time.Now()
	req.ResponseStartDeadline = start.Add(300 * time.Millisecond)
	resp, err := set.Do(t.Context(), req)
	if err != nil {
		t.Fatal(err)
	}
	if resp.StatusCode != http.StatusGatewayTimeout || time.Since(start) > 2*time.Second {
		t.Fatalf("status = %d after %v, want a 504 within the start deadline", resp.StatusCode, time.Since(start))
	}
	if resp.Local == nil || resp.Local.Kind != KindTimeout || resp.Local.Stage != StageTotal {
		t.Fatalf("local = %v", resp.Local)
	}
	assertIdle(t, set)
}

// The client of a whole answer has seen nothing yet when its stream stops, breaks off or
// brings an error, so the call can be retried, and without a retry it fails as a call for
// a whole answer does.
func TestDoRetriesAWholeAnswerThatFails(t *testing.T) {
	timeouts := Timeouts{FirstByte: 150 * time.Millisecond, Idle: 150 * time.Millisecond}
	retry := &RetryPolicy{NumRetries: 1, On: ParseRetryOn("reset,retriable-status-codes"), RetriableStatusCodes: []int{429}, BackOffBase: time.Millisecond, BackOffMax: time.Millisecond}
	for name, tc := range map[string]struct {
		fails  http.HandlerFunc
		status int
		local  *Error
	}{
		"stalls before its first token": {writes(0, "role", "stalls"), http.StatusGatewayTimeout, &Error{Kind: KindTimeout, Stage: StageFirstByte}},
		"stalls halfway":                {writes(0, "role", "token", "stalls"), http.StatusGatewayTimeout, &Error{Kind: KindTimeout, Stage: StageIdle}},
		"breaks off":                    {writes(0, "role", "token"), http.StatusServiceUnavailable, &Error{Kind: KindReset}},
		"brings an error":               {writes(0, "role", "token", "busy"), http.StatusTooManyRequests, nil},
	} {
		t.Run(name, func(t *testing.T) {
			var asked atomic.Int32
			set := newSet(t, Options{}, clusterOf("once", endpointOf(t, "e", backend(t, func(w http.ResponseWriter, r *http.Request) {
				if asked.Add(1) == 1 {
					tc.fails(w, r)
					return
				}
				writes(0, "token", "end")(w, r)
			}))), clusterOf("always", endpointOf(t, "e", backend(t, tc.fails))))
			resp, err := set.Do(t.Context(), wantsWhole("once", timeouts, retry))
			if err != nil {
				t.Fatal(err)
			}
			if answer, readErr := readAll(t, resp); readErr != nil || resp.StatusCode != http.StatusOK || answer != "1" || asked.Load() != 2 {
				t.Fatalf("status = %d, answer = %q, asked %d times, err = %v", resp.StatusCode, answer, asked.Load(), readErr)
			}
			resp, err = set.Do(t.Context(), wantsWhole("always", timeouts, nil))
			if err != nil {
				t.Fatal(err)
			}
			_, _ = readAll(t, resp)
			if resp.StatusCode != tc.status || (resp.Local == nil) != (tc.local == nil) ||
				tc.local != nil && (resp.Local.Kind != tc.local.Kind || resp.Local.Stage != tc.local.Stage) {
				t.Fatalf("status = %d, local = %v; want %d, %v", resp.StatusCode, resp.Local, tc.status, tc.local)
			}
			assertIdle(t, set)
		})
	}
}

// An answer that has come to its end is whole, however its stream ends.
func TestDoTakesAWholeAnswerAtItsEnd(t *testing.T) {
	for name, ends := range map[string]func(*http.Request){
		"the connection stays open": func(r *http.Request) { <-r.Context().Done() },
		"the connection breaks":     func(*http.Request) { panic(http.ErrAbortHandler) },
	} {
		t.Run(name, func(t *testing.T) {
			set := newSet(t, Options{}, clusterOf("ends", endpointOf(t, "e", backend(t, func(w http.ResponseWriter, r *http.Request) {
				writes(0, "token", "token", "end")(w, r)
				ends(r)
			}))))
			start := time.Now()
			resp, err := set.Do(t.Context(), wantsWhole("ends", Timeouts{FirstByte: time.Second, Idle: time.Minute}, nil))
			if err != nil {
				t.Fatal(err)
			}
			if answer, err := readAll(t, resp); err != nil || resp.StatusCode != http.StatusOK || answer != "2" || time.Since(start) > 10*time.Second {
				t.Fatalf("status = %d, answer = %q after %v, err = %v", resp.StatusCode, answer, time.Since(start), err)
			}
			assertIdle(t, set)
		})
	}
}

// A backend that answers without a stream, or refuses to, is taken at its word and isn't
// asked again.
func TestDoTakesAWholeAnswerFromABackendWithoutStreams(t *testing.T) {
	for status, says := range map[int]string{http.StatusOK: `{"answer":1}`, http.StatusBadRequest: `{"error":"no streams"}`} {
		var asked atomic.Int32
		set := newSet(t, Options{}, clusterOf("plain", endpointOf(t, "e", backend(t, func(w http.ResponseWriter, _ *http.Request) {
			asked.Add(1)
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(status)
			_, _ = io.WriteString(w, says)
		}))))
		resp, err := set.Do(t.Context(), wantsWhole("plain", Timeouts{FirstByte: time.Second}, nil))
		if err != nil {
			t.Fatal(err)
		}
		if answer, err := readAll(t, resp); err != nil || resp.StatusCode != status || answer != says || asked.Load() != 1 {
			t.Fatalf("status = %d, answer = %q, asked %d times, err = %v", resp.StatusCode, answer, asked.Load(), err)
		}
	}
}

// assertIdle fails when a call that is over still holds its endpoint.
func assertIdle(t *testing.T, set *Set) {
	t.Helper()
	for name, c := range set.clusters {
		for _, ep := range c.hosts.Load().hosts {
			if n := ep.active.Load(); n != 0 {
				t.Fatalf("%s still counts %d active requests", name, n)
			}
		}
	}
}
