package graph

import (
	"context"
	"math"
	"testing"
)

func TestLogprobAtLeastReadsStreamedTokens(t *testing.T) {
	jsonBody := `{"choices":[{"index":0,"logprobs":{"content":[{"token":"A","logprob":-0.2},{"token":"B","logprob":-0.4}]}}]}`
	sseBody := "data: " + `{"choices":[{"index":0,"delta":{"content":"A"},"logprobs":{"content":[{"token":"A","logprob":-0.2}]}}]}` + "\n\n" +
		"data: " + `{"choices":[{"index":0,"delta":{"content":"B"},"logprobs":{"content":[{"token":"B","logprob":-0.4}]}}]}` + "\n\n" +
		"data: [DONE]\n\n"
	laterChoice := sseBody + "data: " + `{"choices":[{"index":1,"logprobs":{"content":[{"token":"Z","logprob":-0.9}]}}]}` + "\n\n"
	// An n>1 stream emits one choice per event. Including the interleaved
	// index-1 token would move the mean from -0.3 to -0.5, which still passes
	// a -0.5 threshold. -0.45 distinguishes the two means.
	interleaved := "data: " + `{"choices":[{"index":0,"logprobs":{"content":[{"token":"A","logprob":-0.2}]}}]}` + "\n\n" +
		"data: " + `{"choices":[{"index":1,"logprobs":{"content":[{"token":"Z","logprob":-0.9}]}}]}` + "\n\n" +
		"data: " + `{"choices":[{"index":0,"logprobs":{"content":[{"token":"B","logprob":-0.4}]}}]}` + "\n\n" +
		"data: [DONE]\n\n"
	for _, tc := range []struct {
		name    string
		body    string
		average float64
	}{
		{name: "json", body: jsonBody, average: -0.3},
		{name: "sse", body: sseBody, average: -0.3},
		{name: "later choice ignored", body: laterChoice, average: -0.3},
		{name: "interleaved choice ignored", body: interleaved, average: -0.3},
	} {
		t.Run(tc.name, func(t *testing.T) {
			average, ok := averageLogprob([]byte(tc.body))
			if !ok || math.Abs(average-tc.average) > 1e-12 {
				t.Fatalf("average: got (%v, %v), want (%v, true)", average, ok, tc.average)
			}
			st := &State{Results: []*Result{{Status: 200, Body: []byte(tc.body)}}}
			holds, err := LogprobAtLeast(-0.45).Holds(context.Background(), nil, st)
			if err != nil || !holds {
				t.Fatalf("threshold -0.45: got (%v, %v), want (true, nil)", holds, err)
			}
			holds, err = LogprobAtLeast(-0.1).Holds(context.Background(), nil, st)
			if err != nil || holds {
				t.Fatalf("threshold -0.1: got (%v, %v), want (false, nil)", holds, err)
			}
		})
	}
}

func TestLogprobAtLeastWithoutTokenLogprobs(t *testing.T) {
	for _, body := range []string{
		`{"choices":[{"index":0,"message":{"content":"A"}}]}`,
		"data: " + `{"choices":[{"index":0,"delta":{"content":"A"}}]}` + "\n\ndata: [DONE]\n\n",
		"",
		"not an event stream",
	} {
		st := &State{Results: []*Result{{Status: 200, Body: []byte(body)}}}
		holds, err := LogprobAtLeast(-0.5).Holds(context.Background(), nil, st)
		if err != nil || holds {
			t.Fatalf("%q: got (%v, %v), want (false, nil)", body, holds, err)
		}
	}
}
