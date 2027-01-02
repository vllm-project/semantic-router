package modelservice

import (
	"bytes"
	"context"
	"encoding/base64"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strings"
	"sync"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice/api"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/utils/decisionmedia"
)

// benchmarkMedia are the attachments of a request: a screenshot, and the
// most images a deployment takes at their largest size.
var benchmarkMedia = []struct {
	name         string
	count, bytes int
}{{"1x1MB", 1, 1 << 20}, {"4x8MB", 4, decisionmedia.ImageMaxBytes}}

func benchmarkURLs(count, size int) []string {
	urls := make([]string, count)
	for index := range urls {
		data := bytes.Repeat([]byte{byte(index), 0x5a, 0xc3, 0x17, 0x88}, size/5+1)[:size]
		copy(data, "\x89PNG\r\n\x1a\n")
		urls[index] = "data:image/png;base64," + base64.StdEncoding.EncodeToString(data)
	}
	return urls
}

var benchmarkTaskID = regexp.MustCompile(`"id":"([^"]*)"`)

// drainingRuntime reads a bundle as fast as the connection carries it, keeps
// its tail (which names the task) and answers without a complete answer, so
// nothing is served from the result cache.
func drainingRuntime(b *testing.B) *Client {
	b.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		tail, buffer := make([]byte, 0, 1024), make([]byte, 1<<20)
		for {
			n, err := r.Body.Read(buffer)
			tail = append(tail, buffer[max(0, n-512):n]...)
			tail = append(tail[:0], tail[max(0, len(tail)-512):]...)
			if err != nil {
				break
			}
		}
		id := ""
		if found := benchmarkTaskID.FindSubmatch(tail); found != nil {
			id = string(found[1])
		}
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprintf(w, `{"results":[{"id":%q,"status":200,"decisions":{"model":"m","answers":{},"usage":{}}}]}`, id)
	}))
	b.Cleanup(server.Close)
	client, err := NewClient(server.URL)
	if err != nil {
		b.Fatal(err)
	}
	client.bundleTasks.Store(64)
	return client
}

func benchmarkCalls(b *testing.B, ctx context.Context, client *Client, count int) []*bundleCall {
	b.Helper()
	cache := newResultCache(16)
	calls := make([]*bundleCall, count)
	for index := range calls {
		id := fmt.Sprintf("q%d", index)
		request := attachDecisionMedia(ctx, "vision", Request{State: strings.Repeat("what is wrong here? ", 50), Questions: []Question{choiceQuestion(id)}})
		wire, err := encodeDecisionRequest(ctx, request)
		if err != nil {
			b.Fatal(err)
		}
		calls[index] = &bundleCall{client: client, ctx: ctx, task: api.BundleTask{Id: id, Decisions: &wire}, decision: &decisionCall{request: request, cache: cache}}
	}
	return calls
}

func benchmarkContext(urls []string) context.Context {
	return WithDecisionMedia(context.Background(), map[string]DecisionMedia{"vision": {Images: urls}})
}

// BenchmarkDecisionMediaFuse is the work done under the bundle's lock.
func BenchmarkDecisionMediaFuse(b *testing.B) {
	for _, media := range benchmarkMedia {
		urls := benchmarkURLs(media.count, media.bytes)
		b.Run(media.name, func(b *testing.B) {
			calls := benchmarkCalls(b, benchmarkContext(urls), &Client{}, 6)
			calls[0].decision.request.mediaKey() // Bundle.decide has done this
			b.ReportAllocs()
			b.ResetTimer()
			for range b.N {
				for _, call := range calls {
					call.decision.wire = wireBytes{}
				}
				if tasks := fuseDecisions(64, calls); len(tasks) != 1 {
					b.Fatal(len(tasks))
				}
			}
		})
	}
}

// BenchmarkDecisionMediaSend is one exchange that carries the attachments.
func BenchmarkDecisionMediaSend(b *testing.B) {
	for _, media := range benchmarkMedia {
		urls := benchmarkURLs(media.count, media.bytes)
		b.Run(media.name, func(b *testing.B) {
			client := drainingRuntime(b)
			task := benchmarkCalls(b, benchmarkContext(urls), client, 1)[0].task
			b.ReportAllocs()
			b.ResetTimer()
			for range b.N {
				if _, _, err := client.sendBundle(context.Background(), []api.BundleTask{task}); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkDecisionMediaStage is a request stage end to end: validate the
// attachments, ask six questions about them in one bundle, read the answers.
func BenchmarkDecisionMediaStage(b *testing.B) {
	for _, media := range benchmarkMedia {
		urls := benchmarkURLs(media.count, media.bytes)
		b.Run(media.name, func(b *testing.B) {
			client, cache := drainingRuntime(b), newResultCache(16)
			b.ReportAllocs()
			b.ResetTimer()
			for range b.N {
				sources := make([]*decisionmedia.Source, len(urls))
				for index, url := range urls {
					sources[index] = &decisionmedia.Source{Kind: "image", URL: url}
				}
				policy := decisionmedia.Policy{Images: &decisionmedia.Limit{Count: 4, Bytes: decisionmedia.ImageMaxBytes}}
				selected := decisionmedia.Select(sources, policy, nil)
				if len(selected.Images) != len(urls) {
					b.Fatal("an attachment was skipped")
				}
				ctx, bundle := WithBundle(benchmarkContext(selected.Images), 0)
				leaves := make([]func(), 6)
				for index := range leaves {
					leaves[index] = bundle.Join()
				}
				var wg sync.WaitGroup
				for index, leave := range leaves {
					wg.Add(1)
					go func() {
						defer wg.Done()
						defer leave()
						request := attachDecisionMedia(ctx, "vision", Request{State: "what is wrong here?", Questions: []Question{choiceQuestion(fmt.Sprintf("q%d", index))}})
						if _, _, err := client.decide(ctx, request, cache, "vision"); err != nil {
							b.Error(err)
						}
					}()
				}
				wg.Wait()
			}
		})
	}
}

// BenchmarkDecisionMediaFloor is what the hardware allows: the same bytes
// copied once in memory, and sent over the same connection ready made.
func BenchmarkDecisionMediaFloor(b *testing.B) {
	for _, media := range benchmarkMedia {
		body := []byte(strings.Join(benchmarkURLs(media.count, media.bytes), ""))
		b.Run("copy/"+media.name, func(b *testing.B) {
			target := make([]byte, len(body))
			b.SetBytes(int64(len(body)))
			for range b.N {
				copy(target, body)
			}
		})
		b.Run("http/"+media.name, func(b *testing.B) {
			client := drainingRuntime(b)
			b.ReportAllocs()
			b.ResetTimer()
			b.SetBytes(int64(len(body)))
			for range b.N {
				response, err := client.api.CreateBundleWithBodyWithResponse(context.Background(), "application/json", bytes.NewReader(body))
				if err != nil {
					b.Fatal(err)
				}
				_, _ = io.Discard.Write(response.Body)
			}
		})
	}
}
