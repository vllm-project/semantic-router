package looper

import (
	"context"
	"encoding/json"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelruntime/connector"
)

type ratingsRecordingConnector struct {
	calls  atomic.Int32
	onCall func(ctx context.Context, model string, call int32) (connector.Result, error)
}

func (c *ratingsRecordingConnector) DoRequest(
	ctx context.Context,
	_ connector.Operation,
	req connector.Request,
) (connector.Result, error) {
	call := c.calls.Add(1)
	var payload struct {
		Model string `json:"model"`
	}
	_ = json.Unmarshal(req.Body, &payload)
	if err := ctx.Err(); err != nil {
		return connector.Result{}, err
	}
	if c.onCall != nil {
		return c.onCall(ctx, payload.Model, call)
	}
	return connector.Result{
		StatusCode: 200,
		Body:       []byte(ratingsCompletionFixture(payload.Model)),
	}, nil
}

func (c *ratingsRecordingConnector) Close() error { return nil }

func ratingsCompletionFixture(model string) string {
	payload, _ := json.Marshal(map[string]interface{}{
		"id":      "chatcmpl-ratings",
		"object":  "chat.completion",
		"created": int64(1),
		"model":   model,
		"choices": []map[string]interface{}{
			{
				"index": 0,
				"message": map[string]interface{}{
					"role":    "assistant",
					"content": "answer from " + model,
				},
				"finish_reason": "stop",
			},
		},
		"usage": map[string]interface{}{
			"prompt_tokens":     4,
			"completion_tokens": 4,
			"total_tokens":      8,
		},
	})
	return string(payload)
}

func newRatingsTestLooper(conn modelConnector) *RatingsLooper {
	client := &Client{connector: conn, endpoint: "http://ratings.test"}
	return newRatingsLooper(&config.LooperConfig{Endpoint: "http://ratings.test"}, clientBinding{client: client})
}

func TestRatingsLooperCanceledContextSkipsDispatch(t *testing.T) {
	for _, onError := range []string{"skip", "fail"} {
		t.Run(onError, func(t *testing.T) {
			conn := &ratingsRecordingConnector{}
			l := newRatingsTestLooper(conn)

			ctx, cancel := context.WithCancel(context.Background())
			cancel()

			req := usageBackendRequest(config.ModelRef{Model: "model-a"}, config.ModelRef{Model: "model-b"})
			req.Algorithm = &config.AlgorithmConfig{
				Type:    config.DecisionAlgorithmRatings,
				OnError: onError,
				Ratings: &config.RatingsAlgorithmConfig{MaxConcurrent: 1},
			}

			_, err := l.Execute(ctx, req)
			require.ErrorIs(t, err, context.Canceled)
			require.Zero(t, conn.calls.Load(), "canceled context must not dispatch queued backend calls")
		})
	}
}

func TestRatingsLooperCancellationStopsQueuedDispatch(t *testing.T) {
	inFlight := make(chan struct{})
	release := make(chan struct{})

	conn := &ratingsRecordingConnector{
		onCall: func(_ context.Context, model string, call int32) (connector.Result, error) {
			if call == 1 {
				close(inFlight)
				<-release
				return connector.Result{StatusCode: 503, Body: []byte(`{"error":"unavailable"}`)}, nil
			}
			return connector.Result{
				StatusCode: 200,
				Body:       []byte(ratingsCompletionFixture(model)),
			}, nil
		},
	}
	l := newRatingsTestLooper(conn)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	req := usageBackendRequest(
		config.ModelRef{Model: "model-a"},
		config.ModelRef{Model: "model-b"},
		config.ModelRef{Model: "model-c"},
	)
	req.Algorithm = &config.AlgorithmConfig{
		Type:    config.DecisionAlgorithmRatings,
		OnError: "skip",
		Ratings: &config.RatingsAlgorithmConfig{MaxConcurrent: 1},
	}

	errCh := make(chan error, 1)
	go func() {
		_, err := l.Execute(ctx, req)
		errCh <- err
	}()

	<-inFlight
	cancel()
	close(release)

	err := <-errCh
	require.ErrorIs(t, err, context.Canceled)
	require.Equal(t, int32(1), conn.calls.Load(), "queued candidates must not dispatch after context cancellation")
}

func TestRatingsLooperCancellationWithPartialSuccessSkipsQueued(t *testing.T) {
	inFlight := make(chan struct{})
	release := make(chan struct{})
	firstModelCh := make(chan string, 1)

	conn := &ratingsRecordingConnector{
		onCall: func(_ context.Context, model string, call int32) (connector.Result, error) {
			if call == 1 {
				firstModelCh <- model
				close(inFlight)
				<-release
			}
			return connector.Result{
				StatusCode: 200,
				Body:       []byte(ratingsCompletionFixture(model)),
			}, nil
		},
	}
	l := newRatingsTestLooper(conn)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	req := usageBackendRequest(
		config.ModelRef{Model: "model-a"},
		config.ModelRef{Model: "model-b"},
	)
	req.Algorithm = &config.AlgorithmConfig{
		Type:    config.DecisionAlgorithmRatings,
		OnError: "skip",
		Ratings: &config.RatingsAlgorithmConfig{MaxConcurrent: 1},
	}

	type execResult struct {
		resp *Response
		err  error
	}
	done := make(chan execResult, 1)
	go func() {
		resp, err := l.Execute(ctx, req)
		done <- execResult{resp: resp, err: err}
	}()

	firstModel := <-firstModelCh
	<-inFlight
	cancel()
	close(release)

	res := <-done
	require.NoError(t, res.err)
	require.Equal(t, []string{firstModel}, res.resp.ModelsUsed)
	require.Equal(t, int32(1), conn.calls.Load(), "queued candidates must not dispatch after cancellation even when slot 1 succeeded")
}
