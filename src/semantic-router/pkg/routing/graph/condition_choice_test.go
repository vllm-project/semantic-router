package graph

import (
	"context"
	"fmt"
	"regexp"
	"testing"
)

// The rows of #8989: each choice keeps its index, text and score and only the
// array order changes, so text and log probabilities must both come from
// choice index 0.
func TestContentAndLogprobReadTheSameChoice(t *testing.T) {
	choice := func(index int, text string, logprob float64) string {
		return fmt.Sprintf(`{"index":%d,"message":{"content":%q},"logprobs":{"content":[{"token":%q,"logprob":%g}]}}`,
			index, text, text, logprob)
	}
	no0, yes1 := choice(0, "no", -0.1), choice(1, "yes", -1.0)
	yes0, no1 := choice(0, "yes", -0.1), choice(1, "no", -1.0)
	answer := All(ContentMatches(regexp.MustCompile("^yes$")), LogprobAtLeast(-0.5))
	for _, tc := range []struct {
		name          string
		first, second string
		content       string
		holds         bool
	}{
		{name: "index order", first: no0, second: yes1, content: "no"},
		{name: "reversed", first: yes1, second: no0, content: "no"},
		{name: "confident yes, index order", first: yes0, second: no1, content: "yes", holds: true},
		{name: "confident yes, reversed", first: no1, second: yes0, content: "yes", holds: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			body := `{"choices":[` + tc.first + "," + tc.second + `]}`
			st := &State{Results: []*Result{{Status: 200, Body: []byte(body)}}}
			if got := st.Results[0].Content(); got != tc.content {
				t.Fatalf("content: got %q, want %q", got, tc.content)
			}
			holds, err := answer.Holds(context.Background(), nil, st)
			if err != nil || holds != tc.holds {
				t.Fatalf("content_matches and logprob_at_least: got (%v, %v), want (%v, nil)", holds, err, tc.holds)
			}
		})
	}
}

func TestCompletionTextReadsChoiceIndexZero(t *testing.T) {
	for _, tc := range []struct {
		name string
		body string
		want string
	}{
		{name: "index omitted", body: `{"choices":[{"message":{"content":"A"}}]}`, want: "A"},
		{name: "text completion, reversed", body: `{"choices":[{"index":1,"text":"B"},{"index":0,"text":"A"}]}`, want: "A"},
		{name: "no index 0", body: `{"choices":[{"index":1,"message":{"content":"B"}}]}`, want: ""},
		{name: "no choices", body: `{"choices":[]}`, want: ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := completionText([]byte(tc.body)); got != tc.want {
				t.Fatalf("got %q, want %q", got, tc.want)
			}
		})
	}
}
