package upstream

import (
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

func TestDoWholeAnswerStartsBeyondReadAhead(t *testing.T) {
	engine := protocolcodec.NewBuiltinEngine()
	format := llmprotocol.OpenAIChatV1
	const role = "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n"
	const token = "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"},\"finish_reason\":null}]}\n\n"
	const finish = "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"
	for _, tc := range []struct {
		name     string
		preamble int
		stalls   bool
	}{
		{"below limit", 100 << 10, false},
		{"beyond limit", 300 << 10, false},
		{"beyond limit then stalls", 300 << 10, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			set := newSet(t, Options{}, clusterOf("head", endpointOf(t, "e", backend(t, func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = io.WriteString(w, role)
				comment := ": " + strings.Repeat("p", 1020) + "\n\n"
				_, _ = io.WriteString(w, strings.Repeat(comment, tc.preamble/len(comment)+1))
				w.(http.Flusher).Flush()
				if tc.stalls {
					<-r.Context().Done()
					return
				}
				select {
				case <-time.After(100 * time.Millisecond):
				case <-r.Context().Done():
					return
				}
				_, _ = io.WriteString(w, token[:len(token)/2])
				w.(http.Flusher).Flush()
				select {
				case <-time.After(30 * time.Millisecond):
				case <-r.Context().Done():
					return
				}
				_, _ = io.WriteString(w, token[len(token)/2:])
				w.(http.Flusher).Flush()
				select {
				case <-time.After(1200 * time.Millisecond):
				case <-r.Context().Done():
					return
				}
				_, _ = io.WriteString(w, finish)
				w.(http.Flusher).Flush()
			}))))
			req := wantsWhole("head", Timeouts{Total: 10 * time.Second}, nil)
			req.Streamed = &routing.StreamedAnswer{
				Ask:     func(body []byte) []byte { return protocolcodec.AskForStream(format, body) },
				Started: func(head []byte) bool { return engine.StreamStarted(format, head) },
				Read:    func() routing.AnswerReader { return engine.WholeAnswer(format) },
			}
			start := time.Now()
			req.ResponseStartDeadline = start.Add(time.Second)
			resp, err := set.Do(t.Context(), req)
			if err != nil {
				t.Fatal(err)
			}
			body, err := readAll(t, resp)
			if err != nil {
				t.Fatal(err)
			}
			if tc.stalls {
				if resp.StatusCode != http.StatusGatewayTimeout || time.Since(start) > 3*time.Second {
					t.Fatalf("status=%d after %s; want start timeout", resp.StatusCode, time.Since(start))
				}
			} else if resp.StatusCode != http.StatusOK || !strings.Contains(body, `"content":"Hi"`) {
				t.Fatalf("status=%d after %s, body=%s; want completed answer", resp.StatusCode, time.Since(start), body)
			}
			assertIdle(t, set)
		})
	}
}
