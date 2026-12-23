package classification

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// ToolProgress contains observations, not a model preference. It is rebuilt
// from visible history, so routing does not require learning or session locks.
type ToolProgress struct {
	CompletedToolCalls  int  `json:"completed_tool_calls"`
	UnresolvedTests     int  `json:"unresolved_tests"`
	RecentErrors        int  `json:"recent_errors"`
	Incomplete          bool `json:"incomplete"`
	RepairFailures      int  `json:"repair_failures"`
	RecurredFailures    int  `json:"recurred_failures,omitempty"`
	RecoveredFailures   int  `json:"recovered_failures"`
	FailureReview       int  `json:"failure_review"`
	ToolTimeouts        int  `json:"tool_timeouts"`
	RepeatedToolResults int  `json:"repeated_tool_results"`
	ResumedToolRepeats  int  `json:"resumed_tool_repeats,omitempty"`
	ToolArgumentSweep   int  `json:"tool_argument_sweep,omitempty"`
	ToolFeedbackPlateau int  `json:"tool_feedback_plateau,omitempty"`
	ToolResultCycle     int  `json:"tool_result_cycle,omitempty"`
	ToolOperationCycle  int  `json:"tool_operation_cycle,omitempty"`
	ToolRevisitRun      int  `json:"tool_revisit_run,omitempty"`
	RepeatedReplies     int  `json:"repeated_replies"`
	NewTestFailures     int  `json:"new_test_failures"`
	NewFailures         int  `json:"new_failures"`
	BlockedFailures     int  `json:"blocked_failures,omitempty"`
	// BatchKey is an opaque, request-local identity for window de-duplication.
	BatchKey        string `json:"-"`
	HasOpenFailures bool   `json:"-"`
}

func (e *ToolEvidence) Progress() ToolProgress { return e.progress }

// The lazy extractor and the held-decision shortcut must agree on every
// conversation source that depends on paired tool results.
func readsToolProgress(source string) bool {
	switch source {
	case "repeated_tool_result", "resumed_tool_repeat", "repeated_assistant_reply", "tool_failure_event", "unresolved_test_failure", "recent_tool_error", "tool_evidence_incomplete",
		"completed_tool_call", "tool_failure_candidate", "tool_repair_failure", "tool_failure_recurred", "tool_failure_recovered",
		"tool_failure_review", "tool_timeout", "tool_argument_sweep", "tool_feedback_plateau", "tool_result_cycle", "tool_revisit_run", "tool_operation_cycle":
		return true
	}
	return false
}

// MarshalJSON exposes the same bounded, visible evidence used for routing.
// Offline prefix replay can audit it without invoking a semantic model.
func (e *ToolEvidence) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Progress ToolProgress      `json:"progress"`
		Recent   []toolObservation `json:"recent_calls"`
		Active   []toolObservation `json:"active_failures"`
		Task     []toolObservation `json:"task_tool_calls"`
		Review   []toolObservation `json:"tool_failure_review,omitempty"`
	}{e.progress, e.last(2), e.active, e.task, e.review})
}

// Include status and the full result, not its possibly truncated display
// string. Different call IDs are expected on a genuine retry.
func toolResultKey(item *completedCall) ([sha256.Size]byte, bool) {
	b, err := json.Marshal([]any{item.operation, item.result.IsError, item.result.Content})
	return sha256.Sum256(b), err == nil
}

func (e *ToolEvidence) projectToolProgress(messages []llmprotocol.Message, calls []*completedCall, pending toolFailures) {
	p := &e.progress
	p.Incomplete = e.unpaired
	for _, item := range e.active {
		switch item.Outcome {
		case "test_failed":
			p.UnresolvedTests++
		case "failed":
			p.RecentErrors++
		}
	}
	latest := -1
	for i, msg := range messages {
		if msg.Role == llmprotocol.RoleAssistant {
			latest = i
		}
	}
	var previous *completedCall
	var previousKey string
	var recoveredAt map[[sha256.Size]byte]int
	var revisit bool
	var lastCompletion int
	var serialStart int
	// Hash each completed prefix, including the visible instruction. A
	// compressed, replaced or truncated prefix cannot continue a hold.
	h := sha256.New()
	encoder := json.NewEncoder(h)
	if len(messages) > 0 && messages[0].Role == llmprotocol.RoleUser {
		if err := encoder.Encode(messages[0]); err != nil {
			p.Incomplete = true
		}
	}
	e.batches = make(map[string]toolBatch)
	for i, item := range calls {
		var key string
		if item.ambiguous || item.result == nil {
			continue
		}
		p.CompletedToolCalls++
		p.Incomplete = p.Incomplete || item.partial
		// Siblings and overlapping calls do not observe each other's output.
		parallel := (i+1 < len(calls) && calls[i+1].issued < item.completed) || item.issued < lastCompletion
		lastCompletion = max(lastCompletion, item.completed)
		// The same calls regrouped into parallel batches have different
		// causal order and cannot continue a sequential prefix.
		_ = encoder.Encode([]any{item.batch, item.issued, item.completed, item.call.ID, item.resultKey})
		if i+1 == len(calls) || calls[i+1].batch != item.batch {
			key = fmt.Sprintf("%x", h.Sum(nil))
			e.batches[key] = toolBatch{
				calls: p.CompletedToolCalls, message: item.batch + 1,
				result: item.resultKey, failedRetry: item.repeated,
				retryPending: !parallel && pending.confirmedFailure(item),
				operation:    item.operation, output: item.outputKey,
			}
			if item.batch == latest {
				p.BatchKey = key
			}
		}
		if item.batch == latest {
			if item.view.Outcome == "test_failed" {
				p.NewTestFailures++
			}
			if item.view.Timeout != nil {
				p.ToolTimeouts++
			}
			if item.failed {
				p.NewFailures++
				if blockedToolFailure(item) {
					p.BlockedFailures++
				}
			}
			if item.recovered {
				p.RecoveredFailures++
			}
			if item.repeated {
				p.RepairFailures++
			}
		}
		e.outcomes.observe(item)
		if parallel || item.partial || strings.TrimSpace(item.view.Result) == "" || runsInBackground(item.call.Arguments) {
			serialStart = i + 1
			previous = nil
			revisit = false
			p.RepeatedToolResults = 0
			continue
		}
		// A confirmed recovery closes the retry chain. A later failure is
		// a new event, even if the intervening calls were unrelated.
		if item.recovered {
			if recoveredAt == nil {
				recoveredAt = make(map[[sha256.Size]byte]int)
			}
			recoveredAt[item.operation] = item.completed
		}
		if item.batch == latest {
			if at := recoveredAt[item.operation]; item.failed && !item.repeated && at > 0 && at < item.issued {
				p.RecurredFailures++
			}
			if previous != nil {
				e.parentBatch = previousKey
				e.revisited = revisit && previous.operation != item.operation
			}
			e.projectFailureProbe(previous, item)
			e.outcomes.feedback = true
			e.outcomes.partial = item.view.Outcome == "partial_verification"
			e.outcomes.verified = item.view.Outcome == "verified"
			e.outcomes.success = item.view.Outcome == "verified" || item.view.Outcome == "succeeded"
		}
		if previous != nil && previous.resultKey == item.resultKey {
			p.RepeatedToolResults++
			if item.batch == latest && item.review {
				e.review = []toolObservation{probeObservation(item)}
			}
		} else {
			p.RepeatedToolResults = 0
		}
		revisit = revisit || item.resultKey == calls[len(calls)-1].resultKey
		previous, previousKey = item, key
	}
	if p.BatchKey == "" || p.Incomplete {
		p.BatchKey = ""
		e.parentBatch, e.revisited, p.RecurredFailures = "", false, 0
		e.probe = nil
		p.RepeatedToolResults, p.RepairFailures, p.RecoveredFailures = 0, 0, 0
	} else if latest+2 == len(messages) {
		p.ToolArgumentSweep = toolArgumentSweep(calls[serialStart:])
		p.projectPatterns(calls[serialStart:])
	}
	if !p.Incomplete {
		e.replyRepeats = repeatedReplyRun(messages, p.RepeatedToolResults)
		p.RepeatedReplies = conversationBoolCount(e.replyRepeats > 0)
	}
	if p.Incomplete || p.NewFailures != 0 || p.RecoveredFailures != 0 {
		e.review = nil
	}
	p.FailureReview = len(e.review)
}

// IncludesBatch checks continuity without retaining any tool arguments or text
// in session memory.
func (e *ToolEvidence) IncludesBatch(key string) bool {
	return e != nil && e.progress.BatchKey != "" && e.batches[key].calls != 0
}

// RepetitionAt projects the current uninterrupted run back to a completed
// prefix. Negative means that prefix predates the run. Zero is the original
// result, before any repeat. A change in assistant text can break the reply
// run even when the same operation keeps returning the same result.
// The first result in a run might already be a failed retry of an earlier
// operation, or just its first failure. Only the former consumed a retry.
func (e *ToolEvidence) RepetitionAt(key string) (results int, reply, failedRetry bool) {
	if !e.IncludesBatch(key) {
		return -1, false, false
	}
	batch := e.batches[key]
	distance := e.progress.CompletedToolCalls - batch.calls
	return e.progress.RepeatedToolResults - distance, e.replyRepeats > distance, batch.failedRetry
}
