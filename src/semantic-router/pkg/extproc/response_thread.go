package extproc

import (
	"encoding/json"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// A thread remembers a model and when it was last seen. It owns no session
// policy, switch counters, usage totals or cache receipts.
var responseThreads = newSessionMemo("response-threads", sessionMemoLimit, sessionMemoBytes)

const responseThreadTTL = 24 * time.Hour

type threadModel struct {
	Model      string `json:"model"`
	Seen       int64  `json:"seen"`
	ResponseID string `json:"response_id,omitempty"`
}

type responseThread struct {
	key        sessionMemoKey
	last       threadModel
	dispatched []byte
}

// openResponseThread reads once for the selector and cache affinity. The
// shared copy takes precedence: another Router may have served a later call.
func (r *OpenAIRouter) openResponseThread(ctx *RequestContext) *responseThread {
	key := r.resolveResponseThreadObservationKey(ctx)
	if key == "" {
		return nil
	}
	thread := &responseThread{key: sessionMemoKey{id: key}}
	now := time.Now()
	data, found := sessiontelemetry.GetSessionMemo(responseThreads.name, thread.key.shared(), responseThreadTTL)
	if !found {
		entry, ok := responseThreads.getLocal(thread.key, responseThreadTTL, now)
		if !ok {
			return thread
		}
		data = []byte(entry.value)
	}
	var last threadModel
	if json.Unmarshal(data, &last) == nil && now.Sub(time.Unix(0, last.Seen)) <= responseThreadTTL {
		thread.last = last
	}
	return thread
}

func (thread *responseThread) previous(now time.Time) (string, time.Duration, bool) {
	if thread.last.Model == "" {
		return "", 0, false
	}
	return thread.last.Model, max(0, now.Sub(time.Unix(0, thread.last.Seen))), true
}

// The Router generates a fresh response ID even when a tool continuation or
// rewritten history repeats the same user turn and the same model.
func (thread *responseThread) dispatch(responseID, model string, now time.Time) {
	data, err := json.Marshal(threadModel{ResponseID: responseID, Model: model, Seen: now.UnixNano()})
	if err != nil {
		return
	}
	thread.dispatched = data
	responseThreads.putLocal(thread.key, string(data), "", responseThreadTTL, now)
	sessiontelemetry.PutSessionMemo(responseThreads.name, thread.key.shared(), data, responseThreadTTL)
}

// A late answer cannot move a later dispatch to its fallback or refresh its
// idle time. The comparison and replacement are atomic in each store.
func (thread *responseThread) served(model string, now time.Time) {
	if len(thread.dispatched) == 0 {
		return
	}
	data, err := json.Marshal(threadModel{Model: model, Seen: now.UnixNano()})
	if err != nil {
		return
	}
	responseThreads.putLocalIfCurrent(thread.key, string(thread.dispatched), string(data), "", responseThreadTTL, now)
	sessiontelemetry.ReplaceSessionMemo(responseThreads.name, thread.key.shared(), thread.dispatched, data, responseThreadTTL)
	thread.dispatched = nil
}
