package looper

import (
	"context"
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// answerCheckTable answers the answer_check question from per-answer scores
// and errors, so one test can mix accepted, rejected and failed checks.
type answerCheckTable struct {
	score map[string]float64
	err   map[string]error
	asked []string
}

func (c *answerCheckTable) CheckAnswer(_ context.Context, _ string, answer string) (float64, error) {
	c.asked = append(c.asked, answer)
	return c.score[answer], c.err[answer]
}

func (c *answerCheckTable) Refusal(context.Context, string, string) (float64, float64, error) {
	return 0, 0, errors.New("refusal is not part of these tests")
}

// answerCheckRequest is a small-then-large escalation accepted by the
// answer_check question at gte 0.7.
func answerCheckRequest(onError string, checker AnswerChecker) *Request {
	request := escalateRequest(onError, "")
	request.Algorithm.Escalate.Accept = &config.EscalateAccept{SystemOne: &config.EscalateAnswerCheck{GTE: gte(0.7)}}
	request.AnswerChecks = checker
	return request
}

// An answer the check accepts ends the escalation: the larger model is never
// called and only that answer is checked.
func TestEscalateAnswerCheckStopsAtTheFirstAcceptedAnswer(t *testing.T) {
	server, calls := newEscalateLogprobBackend(t, map[string]int{}, false)
	defer server.Close()
	checker := &answerCheckTable{score: map[string]float64{"small answer": 0.9}}

	response, err := NewEscalateLooper(&config.LooperConfig{Endpoint: server.URL}).Execute(
		context.Background(), answerCheckRequest(config.EscalateOnErrorLastAttempt, checker))
	if err != nil || response.Model != "small" {
		t.Fatalf("Execute() = %+v, %v, want the small answer", response, err)
	}
	if !slices.Equal(*calls, []string{"small"}) || !slices.Equal(checker.asked, []string{"small answer"}) {
		t.Fatalf("calls = %v, checks = %v, want one call and one check", *calls, checker.asked)
	}
}

// When the check accepts no answer, last_attempt serves the last checked
// answer and fail fails the request; both pay for every candidate.
func TestEscalateAnswerCheckOnErrorWhenNoAnswerIsAccepted(t *testing.T) {
	for _, onError := range []string{config.EscalateOnErrorLastAttempt, config.EscalateOnErrorFail} {
		t.Run(onError, func(t *testing.T) {
			server, calls := newEscalateLogprobBackend(t, map[string]int{}, false)
			defer server.Close()
			checker := &answerCheckTable{score: map[string]float64{"small answer": 0.1, "large answer": 0.2}}

			response, err := NewEscalateLooper(&config.LooperConfig{Endpoint: server.URL}).Execute(
				context.Background(), answerCheckRequest(onError, checker))
			if !slices.Equal(*calls, []string{"small", "large"}) || len(checker.asked) != 2 {
				t.Fatalf("calls = %v, checks = %v, want both candidates checked", *calls, checker.asked)
			}
			if onError == config.EscalateOnErrorLastAttempt {
				if err != nil || response.Model != "large" {
					t.Fatalf("Execute() = %+v, %v, want the last checked answer", response, err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), "no model's answer was accepted by answer_check") {
				t.Fatalf("Execute() error = %v, want no accepted answer", err)
			}
		})
	}
}

// A check that cannot run makes its answer unusable, not rejected: the
// escalation moves on, and the trace keeps the unusable attempt apart from
// the checked one, which carries the check's type, score and threshold.
func TestEscalateAnswerCheckFailureMovesOnToTheNextModel(t *testing.T) {
	server, calls := newEscalateLogprobBackend(t, map[string]int{}, false)
	defer server.Close()
	checker := &answerCheckTable{
		score: map[string]float64{"large answer": 0.9},
		err:   map[string]error{"small answer": errors.New("decision model answer is invalid: input_coverage_unknown")},
	}

	response, err := ExecuteWithLatency(context.Background(),
		NewEscalateLooper(&config.LooperConfig{Endpoint: server.URL}),
		answerCheckRequest(config.EscalateOnErrorFail, checker))
	if err != nil || response.Model != "large" || !slices.Equal(*calls, []string{"small", "large"}) {
		t.Fatalf("Execute() = %+v, %v (calls %v), want the large answer", response, err, *calls)
	}
	attempts := response.ExecutionTrace.Attempts
	if len(attempts) != 2 {
		t.Fatalf("attempts = %+v, want two", attempts)
	}
	first, second := attempts[0], attempts[1]
	if first.Reason != AttemptReasonUnusable || first.Usable == nil || *first.Usable || first.Score != nil || first.VerifierType != "" {
		t.Fatalf("first attempt = %+v, want an unusable answer without a score", first)
	}
	if second.Reason != AttemptReasonThresholdMet || !second.Selected || second.VerifierType != "answer_check" ||
		second.Score == nil || *second.Score != 0.9 || second.Threshold == nil || *second.Threshold != 0.7 ||
		second.Accepted == nil || !*second.Accepted {
		t.Fatalf("second attempt = %+v, want the accepted answer_check evidence", second)
	}
}

// After a failed check, an answer the check rejects is still a checked
// answer: last_attempt serves it, fail fails the request. Neither serves
// the answer whose check could not run.
func TestEscalateAnswerCheckFailureThenRejection(t *testing.T) {
	for _, onError := range []string{config.EscalateOnErrorLastAttempt, config.EscalateOnErrorFail} {
		t.Run(onError, func(t *testing.T) {
			server, _ := newEscalateLogprobBackend(t, map[string]int{}, false)
			defer server.Close()
			checker := &answerCheckTable{
				score: map[string]float64{"large answer": 0.2},
				err:   map[string]error{"small answer": context.DeadlineExceeded},
			}

			response, err := NewEscalateLooper(&config.LooperConfig{Endpoint: server.URL}).Execute(
				context.Background(), answerCheckRequest(onError, checker))
			if onError == config.EscalateOnErrorLastAttempt {
				if err != nil || response.Model != "large" {
					t.Fatalf("Execute() = %+v, %v, want the rejected but checked large answer", response, err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), "no model's answer was accepted") {
				t.Fatalf("Execute() error = %v, want no accepted answer", err)
			}
		})
	}
}

// A request cancelled during a check stops the escalation: the larger model
// is not called and the cancellation is returned.
func TestEscalateAnswerCheckCancellationStopsTheEscalation(t *testing.T) {
	server, calls := newEscalateLogprobBackend(t, map[string]int{}, false)
	defer server.Close()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	checker := &cancellingAnswerCheck{cancel: cancel}

	_, err := NewEscalateLooper(&config.LooperConfig{Endpoint: server.URL}).Execute(ctx, answerCheckRequest(config.EscalateOnErrorLastAttempt, checker))
	if err == nil || !errors.Is(err, context.Canceled) {
		t.Fatalf("Execute() error = %v, want context.Canceled", err)
	}
	if !slices.Equal(*calls, []string{"small"}) {
		t.Fatalf("backend calls = %v, want only the small model", *calls)
	}
}

// cancellingAnswerCheck cancels the request while its first answer is checked.
type cancellingAnswerCheck struct{ cancel context.CancelFunc }

func (c *cancellingAnswerCheck) CheckAnswer(ctx context.Context, _, _ string) (float64, error) {
	c.cancel()
	return 0, ctx.Err()
}

func (c *cancellingAnswerCheck) Refusal(context.Context, string, string) (float64, float64, error) {
	return 0, 0, errors.New("refusal is not part of these tests")
}
