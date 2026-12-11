package systemonecodec

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/systemoneprotocol"
)

// A missing batch endpoint (404) disables batch and retries each item alone.
func TestAskFallsBackWhenBatchEndpointMissing(t *testing.T) {
	var batchDisabled atomic.Bool
	var unavailableCalls atomic.Int32
	var batchCalls, singleCalls atomic.Int32
	exchange := Exchange{
		Codec:         VLLMSR50Codec{},
		BatchDisabled: &batchDisabled,
		Observer:      Observer{BatchUnavailable: func() { unavailableCalls.Add(1) }},
		Send: func(_ context.Context, call WireCall, body []byte) (WireReply, error) {
			if call.Batch || strings.Contains(string(body), `"requests"`) {
				batchCalls.Add(1)
				return WireReply{
					Status: http.StatusNotFound,
					Body:   []byte(`{"error":{"code":"not_found","message":"no such endpoint","type":"systemone_error"}}`),
				}, nil
			}
			singleCalls.Add(1)
			var payload struct {
				Questions map[string]json.RawMessage `json:"questions"`
			}
			if json.Unmarshal(body, &payload) != nil || len(payload.Questions) == 0 {
				t.Fatalf("single body: %s", body)
			}
			answers := map[string]any{}
			for name := range payload.Questions {
				answers[name] = map[string]any{"type": "noul", "noul": 0.75}
			}
			encoded, _ := json.Marshal(map[string]any{"model": "vela", "answers": answers, "usage": map[string]int{"input_tokens": 1, "output_tokens": 0}})
			return WireReply{Status: http.StatusOK, Body: encoded}, nil
		},
	}
	request := func(name string) systemoneprotocol.NamedRequest {
		return systemoneprotocol.NamedRequest{
			Name: name,
			Request: systemoneprotocol.Request{
				State:     state(t, `"candidate `+name+`"`),
				Questions: []systemoneprotocol.NamedQuestion{{Name: "q", Question: question50(t, `{"type":"noul","instructions":"Ok?"}`)}},
			},
		}
	}
	results := exchange.Ask(context.Background(), systemoneprotocol.Batch{
		Items: []systemoneprotocol.NamedRequest{request("a"), request("b")},
	}, nil)
	if batchCalls.Load() != 1 || singleCalls.Load() != 2 {
		t.Fatalf("calls batch=%d single=%d", batchCalls.Load(), singleCalls.Load())
	}
	if !batchDisabled.Load() || unavailableCalls.Load() < 1 {
		t.Fatalf("batchDisabled=%v unavailable=%d", batchDisabled.Load(), unavailableCalls.Load())
	}
	for index, result := range results {
		if result.Err != nil {
			t.Fatalf("item %d: %v", index, result.Err)
		}
		if len(result.Response.Answers) != 1 || result.Response.Answers[0].Key != "q" ||
			textOf(mustGet(result.Response.Answers[0].Value, "type")) != "noul" {
			t.Fatalf("item %d answer: %+v", index, result.Response)
		}
	}

	batchCalls.Store(0)
	singleCalls.Store(0)
	results = exchange.Ask(context.Background(), systemoneprotocol.Batch{
		Items: []systemoneprotocol.NamedRequest{request("c"), request("d")},
	}, nil)
	if batchCalls.Load() != 0 || singleCalls.Load() != 2 {
		t.Fatalf("after disable: batch=%d single=%d", batchCalls.Load(), singleCalls.Load())
	}
	if unavailableCalls.Load() != 1 {
		t.Fatalf("BatchUnavailable should fire once, got %d", unavailableCalls.Load())
	}
	for index, result := range results {
		if result.Err != nil {
			t.Fatalf("second ask item %d: %v", index, result.Err)
		}
	}
}

// A 404 with model_not_found (model loading) must not disable batch permanently.
func TestAskKeepsBatchWhenModelNotFound(t *testing.T) {
	var batchDisabled atomic.Bool
	var unavailableCalls atomic.Int32
	var batchCalls, singleCalls atomic.Int32
	exchange := Exchange{
		Codec:         VLLMSR50Codec{},
		BatchDisabled: &batchDisabled,
		Observer:      Observer{BatchUnavailable: func() { unavailableCalls.Add(1) }},
		Send: func(_ context.Context, call WireCall, body []byte) (WireReply, error) {
			if call.Batch || strings.Contains(string(body), `"requests"`) {
				batchCalls.Add(1)
				return WireReply{
					Status: http.StatusNotFound,
					Body:   []byte(`{"code":"model_not_found","detail":"model still loading"}`),
				}, nil
			}
			singleCalls.Add(1)
			return WireReply{Status: http.StatusOK, Body: []byte(`{}`)}, nil
		},
	}
	request := func(name string) systemoneprotocol.NamedRequest {
		return systemoneprotocol.NamedRequest{
			Name: name,
			Request: systemoneprotocol.Request{
				State:     state(t, `"candidate `+name+`"`),
				Questions: []systemoneprotocol.NamedQuestion{{Name: "q", Question: question50(t, `{"type":"noul","instructions":"Ok?"}`)}},
			},
		}
	}
	results := exchange.Ask(context.Background(), systemoneprotocol.Batch{
		Items: []systemoneprotocol.NamedRequest{request("a"), request("b")},
	}, nil)
	if batchCalls.Load() != 1 {
		t.Fatalf("expected one batch call, got %d", batchCalls.Load())
	}
	if singleCalls.Load() != 0 {
		t.Fatalf("must not fall back to singles on model_not_found, got %d", singleCalls.Load())
	}
	if batchDisabled.Load() || unavailableCalls.Load() != 0 {
		t.Fatalf("batchDisabled=%v unavailable=%d", batchDisabled.Load(), unavailableCalls.Load())
	}
	for index, result := range results {
		if result.Err == nil {
			t.Fatalf("item %d: expected model_not_found error", index)
		}
		var problem *systemoneprotocol.Problem
		if !errors.As(result.Err, &problem) || problem.Code != "model_not_found" {
			t.Fatalf("item %d: want model_not_found, got %v", index, result.Err)
		}
	}

	batchCalls.Store(0)
	_ = exchange.Ask(context.Background(), systemoneprotocol.Batch{
		Items: []systemoneprotocol.NamedRequest{request("c"), request("d")},
	}, nil)
	if batchCalls.Load() != 1 {
		t.Fatalf("batch must stay enabled, second ask batchCalls=%d", batchCalls.Load())
	}
}
