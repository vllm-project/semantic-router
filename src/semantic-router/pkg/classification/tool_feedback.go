package classification

import "crypto/sha256"

// Message positions are one-based so zero means no such observation. Only
// opaque prefix digests leave the request. Tool calls and results stay here.
type toolBatch struct {
	calls, message    int
	result            [sha256.Size]byte
	failedRetry       bool
	retryPending      bool
	operation, output [sha256.Size]byte
}

// Look up the opening operation in the same request-local failure ledger
// used for recovery. A generic error needs a retry after the window opened.
// A positive retry followed by a regression belongs to a new chain.
func (p toolFailures) confirmedFailure(start *completedCall) bool {
	if !start.failed || start.view.Timeout != nil {
		return false
	}
	last := p[start.operation]
	return last != nil && last.view.Timeout == nil && last.failedSince <= start.batch+1 &&
		(start.testFailed || last.batch > start.batch) &&
		!runsInBackground(start.call.Arguments)
}

// RetryPending reports whether this window's original failure still needs
// a retry. Never borrow an earlier error or extend on ambiguous feedback.
func (e *ToolEvidence) RetryPending(key string) bool {
	if !e.IncludesBatch(key) || !e.outcomes.feedback || e.progress.ToolTimeouts > 0 {
		return false
	}
	start := e.batches[key]
	if !start.retryPending || e.progress.NewFailures == 0 {
		return start.retryPending
	}
	// Fresh failure evidence must be eligible for the recipe's own retry
	// decision. Only an uninterrupted identical failure is already known.
	return e.progress.RepeatedToolResults > 0 && start.operation == e.batches[e.progress.BatchKey].operation
}

// SerialPredecessor identifies the immediately preceding complete foreground
// batch for diagnostics. Revisited indicates an exact return after a different
// operation. Neither observation is a routing condition.
func (e *ToolEvidence) SerialPredecessor() (string, bool) {
	return e.parentBatch, e.revisited
}

// For any starting prefix the most recent still-open failure in each class
// suffices. Outcomes already reflect all paired, ordered retries in this
// request. An old failed call with a matching success is marked recovered.
type toolOutcomeTimeline struct {
	failure, timeout, recovered int
	feedback, success           bool
	partial, verified           bool
}

func (t *toolOutcomeTimeline) observe(item *completedCall) {
	switch item.view.Outcome {
	case "failed", "test_failed":
		if item.requiresRetry {
			t.failure = item.batch + 1
		} else {
			t.timeout = item.batch + 1
		}
	case "recovered":
		t.recovered = item.batch + 1
	}
}

// ToolFeedback describes the operations observed from an inclusive prefix.
// Changed only means different visible feedback, not verified task progress.
type ToolFeedback struct {
	OpenFailure, OpenTimeout      bool
	Recovered, Changed, Succeeded bool
	NewObservation                bool
}

// FeedbackSince distinguishes still-open operations from those that merely
// aged out of the recent display. A parallel sibling, silent output or a
// background acknowledgement cannot establish a change in feedback.
func (e *ToolEvidence) FeedbackSince(key string) ToolFeedback {
	if !e.IncludesBatch(key) || key == e.progress.BatchKey {
		return ToolFeedback{}
	}
	start := e.batches[key]
	end := e.batches[e.progress.BatchKey]
	t := e.outcomes
	return ToolFeedback{
		OpenFailure: t.failure >= start.message,
		OpenTimeout: t.timeout >= start.message,
		Recovered:   t.recovered >= start.message,
		Changed:     t.feedback && start.result != end.result,
		Succeeded:   t.success,
		NewObservation: t.feedback && !t.partial && start.output != end.output &&
			(start.operation != end.operation || t.verified) && e.progress.RepeatedToolResults == 0,
	}
}
