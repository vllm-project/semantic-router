package graph

import (
	"context"
	"testing"
)

func TestLogprobAtLeastReadsStreamedTokens(t *testing.T) {
	jsonBody := `{"choices":[{"index":0,"logprobs":{"content":[{"token":"A","logprob":-0.2},{"token":"B","logprob":-0.4}]}}]}`
	sseBody := "data: " + `{"choices":[{"index":0,"delta":{"content":"A"},"logprobs":{"content":[{"token":"A","logprob":-0.2}]}}]}` + "\n\n" +
		"data: " + `{"choices":[{"index":0,"delta":{"content":"B"},"logprobs":{"content":[{"token":"B","logprob":-0.4}]}}]}` + "\n\n" +
		"data: [DONE]\n\n"
	laterChoice := sseBody + "data: " + `{"choices":[{"index":1,"logprobs":{"content":[{"token":"Z","logprob":-0.9}]}}]}` + "\n\n"
	for _, tc := range []struct {
		name string
		body string
	}{
		{name: "json", body: jsonBody},
		{name: "sse", body: sseBody},
		{name: "later choice ignored", body: laterChoice},
	} {
		t.Run(tc.name, func(t *testing.T) {
			st := &State{Results: []*Result{{Status: 200, Body: []byte(tc.body)}}}
			holds, err := LogprobAtLeast(-0.5).Holds(context.Background(), nil, st)
			if err != nil || !holds {
				t.Fatalf("threshold -0.5: got (%v, %v), want (true, nil)", holds, err)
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
