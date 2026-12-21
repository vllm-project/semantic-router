package upstream

import (
	"bytes"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"
)

// startedAtToken reads an answer as started once a token chunk arrives.
func startedAtToken(head []byte) bool { return bytes.Contains(head, []byte("data: token")) }

// roleThenToken answers with a chunk that carries only a role, flushed, and
// the token chunk after delay.
func roleThenToken(contentType string, status int, delay time.Duration) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", contentType)
		w.WriteHeader(status)
		_, _ = io.WriteString(w, "data: role\n\n")
		w.(http.Flusher).Flush()
		select {
		case <-time.After(delay):
		case <-r.Context().Done():
			return
		}
		_, _ = io.WriteString(w, "data: token\n\n")
	}
}

// A stream that opens with a role chunk and then stalls fails at the
// first-byte timeout when its request tells that the answer has not started,
// while the attempt can still be retried or fall back.
func TestDoFirstByteWaitsForTheAnswerToStart(t *testing.T) {
	server := backend(t, roleThenToken("text/event-stream", http.StatusOK, 2*time.Second))
	set := newSet(t, Options{}, clusterOf("stalls", endpointOf(t, "e", server)))
	req := withTimeouts(post("stalls"), Timeouts{FirstByte: 100 * time.Millisecond})
	req.Started = startedAtToken
	start := time.Now()
	resp, err := set.Do(t.Context(), req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if failure := resp.Local; failure == nil || failure.Kind != KindTimeout || failure.Stage != StageFirstByte {
		t.Fatalf("failure = %v, want a first-byte timeout", resp.Local)
	}
	assertLocalReply(t, resp, http.StatusGatewayTimeout, "upstream request timeout")
	if elapsed := time.Since(start); elapsed > time.Second {
		t.Fatalf("the first-byte timeout took %v", elapsed)
	}
}

// Once the answer starts, the caller gets the stream from its first byte;
// without a Started check the first byte commits the stream, as before.
func TestDoReturnsAStreamOnceItsAnswerStarts(t *testing.T) {
	server := backend(t, roleThenToken("text/event-stream; charset=utf-8", http.StatusOK, 200*time.Millisecond))
	set := newSet(t, Options{}, clusterOf("starts", endpointOf(t, "e", server)))
	for _, check := range []struct {
		name    string
		started func([]byte) bool
		waits   bool
	}{{"with a check", startedAtToken, true}, {"without one", nil, false}} {
		t.Run(check.name, func(t *testing.T) {
			req := withTimeouts(post("starts"), Timeouts{FirstByte: 2 * time.Second})
			req.Started = check.started
			start := time.Now()
			resp, err := set.Do(t.Context(), req)
			if err != nil {
				t.Fatal(err)
			}
			defer resp.Body.Close()
			if resp.Local != nil {
				t.Fatalf("local reply %v", resp.Local)
			}
			if waited := time.Since(start) >= 150*time.Millisecond; waited != check.waits {
				t.Fatalf("Do returned after %v; waiting for the token = %t, want %t", time.Since(start), waited, check.waits)
			}
			if body, err := readAll(t, resp); err != nil || body != "data: role\n\ndata: token\n\n" {
				t.Fatalf("body = %q, err = %v", body, err)
			}
		})
	}
}

// Only a successful event stream that arrives as sent waits for its answer: a
// JSON reply, an error status and a compressed stream commit at their first
// byte, whatever the check says.
func TestDoWaitsForTheAnswerOnlyInASuccessfulStream(t *testing.T) {
	stalls := roleThenToken("text/event-stream", http.StatusOK, 2*time.Second)
	for name, handler := range map[string]http.HandlerFunc{
		"json":  roleThenToken("application/json", http.StatusOK, 2*time.Second),
		"error": roleThenToken("text/event-stream", http.StatusServiceUnavailable, 2*time.Second),
		"compressed": func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Encoding", "gzip")
			stalls(w, r)
		},
	} {
		t.Run(name, func(t *testing.T) {
			set := newSet(t, Options{}, clusterOf(name, endpointOf(t, "e", backend(t, handler))))
			req := withTimeouts(post(name), Timeouts{FirstByte: 100 * time.Millisecond})
			req.Started = func([]byte) bool { return false }
			resp, err := set.Do(t.Context(), req)
			if err != nil {
				t.Fatal(err)
			}
			defer resp.Body.Close()
			if resp.Local != nil {
				t.Fatalf("local reply %v; want the response committed", resp.Local)
			}
		})
	}
}

// A stream that never starts commits once it has sent startedHeadLimit bytes,
// and one that ends without starting commits at its end.
func TestDoBoundsTheWaitForAnAnswer(t *testing.T) {
	opening := strings.Repeat("data: role\n\n", startedHeadLimit/len("data: role\n\n")+1)
	for name, handler := range map[string]http.HandlerFunc{
		"long opening": func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, opening)
			w.(http.Flusher).Flush()
			<-r.Context().Done()
		},
		"ended": func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: role\n\n")
		},
	} {
		t.Run(name, func(t *testing.T) {
			set := newSet(t, Options{}, clusterOf("bounded", endpointOf(t, "e", backend(t, handler))))
			req := withTimeouts(post("bounded"), Timeouts{FirstByte: 2 * time.Second})
			req.Started = func([]byte) bool { return false }
			start := time.Now()
			resp, err := set.Do(t.Context(), req)
			if err != nil {
				t.Fatal(err)
			}
			defer resp.Body.Close()
			if resp.Local != nil {
				t.Fatalf("local reply %v; want the response committed", resp.Local)
			}
			if elapsed := time.Since(start); elapsed > time.Second {
				t.Fatalf("Do waited %v", elapsed)
			}
		})
	}
}
