package sessionpolicy

import (
	"maps"
	"slices"
	"strconv"
	"strings"
	"time"
)

// The continuity labels the memory reads, as the continuity question of
// config/fragments/signal/systemone/continuity.yaml answers them.
const (
	ContinuityContinues = "continues"
	ContinuityRelated   = "related"
	ContinuityReturns   = "returns"
	ContinuityNew       = "new"
)

// The record sources. A turn the session policy recorded nothing for, such
// as one before the policy was on, is unrecorded rather than a fallback.
const (
	SourceSystemOne  = "system_one"
	SourceFallback   = "fallback"
	SourceUnrecorded = "unrecorded"
)

// Why an instruction's answers fell back: the decision model's call failed
// (timed out, refused or behind an open breaker), it left a question it was
// asked unanswered, or a session cue stood in where no question was asked.
const (
	FallbackUnavailable = "unavailable"
	FallbackUnanswered  = "unanswered"
	FallbackCue         = "cue"
)

// The test results an outcome records.
const (
	TestPass = "pass"
	TestFail = "fail"
)

// Answer is one of the decision model's answers and its probability. An empty
// label is no answer.
type Answer struct {
	Label       string
	Probability float64
}

// Instruction is what the Router read of a new user instruction.
type Instruction struct {
	At time.Time
	// Hash is the instruction's OpenerHasher hash.
	Hash       string
	Decision   string
	Role       string
	Pace       string
	Continuity Answer
	Feedback   Answer
	// Interrupted is whether the user stopped the previous answer, and
	// Repeated whether this instruction repeats the previous one.
	Interrupted bool
	Repeated    bool
	// Fallback is whether the decision model left out a continuity or
	// feedback answer it was asked for, which cues may then stand in for.
	Fallback bool
}

// Begin records a new instruction. It closes the previous record with what
// this instruction says about its answer, shifts every opener by one, and
// puts the instruction on a segment as its continuity answer says: continues
// and related keep the open segment, returns reopens the most recent other
// one, and new opens one. With no answer the open segment continues.
func (m *Memory) Begin(in Instruction) {
	now := in.At.Unix()
	if m.V != Version {
		*m = Memory{V: Version, StartedAt: now, limits: m.limits}
	}
	if previous := m.last(); previous != nil && !previous.Outcome.Closed {
		previous.Outcome.Closed = true
		previous.Outcome.Feedback, previous.Outcome.FeedbackP = in.Feedback.Label, in.Feedback.Probability
		previous.Outcome.Interrupted, previous.Outcome.Retried = in.Interrupted, in.Repeated
		if segment := m.segment(previous.Segment); segment != nil {
			switch {
			case negativeFeedback(in.Feedback.Label) || in.Interrupted || in.Repeated:
				segment.Negatives++
			case in.Feedback.Label == FeedbackPositive:
				segment.Positives++
			}
		}
	}
	m.Instructions++
	for index := range m.Segments {
		m.Segments[index].Opener.FromEnd++
	}
	source := SourceSystemOne
	if in.Fallback {
		source = SourceFallback
		m.Fallbacks++
	}
	segment := m.assign(in)
	m.Records = append(m.Records, Record{
		I: m.Instructions, T: now - m.StartedAt, Segment: segment.ID,
		Decision: in.Decision, Role: in.Role, Pace: in.Pace,
		Continuity: in.Continuity.Label, ContinuityP: in.Continuity.Probability,
		Feedback: in.Feedback.Label, FeedbackP: in.Feedback.Probability,
		Source: source,
	})
	if limit := m.maxRecords(); len(m.Records) > limit {
		m.Records = m.Records[len(m.Records)-limit:]
	}
	m.LastAt = now
}

// assign returns the segment the instruction works on.
func (m *Memory) assign(in Instruction) *Segment {
	open := m.openSegment()
	switch label := in.Continuity.Label; label {
	case ContinuityContinues, ContinuityRelated, "":
		if open != nil {
			open.Last = m.Instructions
			return open
		}
	default:
		index, returning := ReturnIndex(label)
		if earlier := m.earlierTask(index); returning && earlier != nil {
			if open != nil {
				open.Open = false
			}
			earlier.Open, earlier.Last = true, m.Instructions
			earlier.Returns++
			return earlier
		}
	}
	if open != nil {
		open.Open = false
	}
	m.Opened++
	m.Segments = append(m.Segments, Segment{
		ID: m.Opened, Opened: m.Instructions, Last: m.Instructions, Open: true,
		Decision: in.Decision, Role: in.Role, Opener: Opener{FromEnd: 1, Hash: in.Hash},
	})
	for len(m.Segments) > m.maxSegments() && m.dropClosedSegment() {
	}
	return &m.Segments[len(m.Segments)-1]
}

// ReturnIndex reads a continuity answer that returns to an earlier task: the
// task's position in the summary's list of earlier tasks, 1 to 3, or 0 for a
// return that names none, which goes back to the most recent. ok is false for
// an answer that is no return.
func ReturnIndex(label string) (index int, ok bool) {
	if label == ContinuityReturns {
		return 0, true
	}
	position, found := strings.CutPrefix(label, ContinuityReturns+":")
	if !found {
		return 0, false
	}
	if index, err := strconv.Atoi(position); err == nil && index >= 1 && index <= summaryEarlierTasks {
		return index, true
	}
	return 0, true
}

// ReturnAnswer is how likely a continuity answer is a return, and the
// earlier task its most likely return names, 0 for the most recent.
func ReturnAnswer(continuity map[string]float64) (float64, int) {
	mass, best, index := 0.0, 0.0, 0
	for _, label := range slices.Sorted(maps.Keys(continuity)) {
		position, returning := ReturnIndex(label)
		if !returning {
			continue
		}
		mass += continuity[label]
		if continuity[label] > best {
			best, index = continuity[label], position
		}
	}
	return mass, index
}

// earlierTasks are the tasks the summary lists as earlier ones, most recent
// first.
func (m *Memory) earlierTasks() []*Segment {
	earlier := m.closedByRecency()
	if len(earlier) > summaryEarlierTasks {
		earlier = earlier[:summaryEarlierTasks]
	}
	return earlier
}

// earlierTask is the index-th task of the summary's list of earlier tasks:
// the most recent for 0, or for a position the list does not have.
func (m *Memory) earlierTask(index int) *Segment {
	earlier := m.earlierTasks()
	if len(earlier) == 0 {
		return nil
	}
	if index >= 1 && index <= len(earlier) {
		return earlier[index-1]
	}
	return earlier[0]
}

// ReturnStep is the step that last served the earlier task a return names,
// by its position in the summary's list, 0 for the most recent: where an
// instruction that returns to it would go back to.
func (m *Memory) ReturnStep(index int) (Step, bool) {
	earlier := m.earlierTask(index)
	if earlier == nil {
		return Step{}, false
	}
	for index := len(m.Records) - 1; index >= 0; index-- {
		if record := m.Records[index]; record.Segment == earlier.ID && record.Model != "" {
			return Step{Model: record.Model, Effort: record.Effort}, true
		}
	}
	if earlier.LastModel != "" {
		return Step{Model: earlier.LastModel}, true
	}
	return Step{}, false
}

// Chose records the action the session policy chose for the instruction
// just recorded.
func (m *Memory) Chose(action string) {
	if record := m.last(); record != nil {
		record.Chosen = action
	}
}

func negativeFeedback(label string) bool {
	return strings.HasPrefix(label, "negative")
}

// Turn is what one request of the current instruction's loop shows of it, as
// the conversation the client resends reads: the turn's tool results so far,
// how many failed, and the last test run's result.
type Turn struct {
	ToolResults  int
	ToolFailures int
	Test         string
}

// Observe records a request of the current instruction: the instruction
// itself, or a turn of its tool loop. Each request shows the whole turn so
// far, so the counts only grow.
func (m *Memory) Observe(turn Turn) {
	record := m.last()
	if record == nil {
		return
	}
	record.Outcome.ToolResults = max(record.Outcome.ToolResults, turn.ToolResults)
	record.Outcome.ToolFailures = max(record.Outcome.ToolFailures, turn.ToolFailures)
	if turn.Test != "" {
		record.Outcome.Test = turn.Test
	}
}

// Usage is what a response's usage receipt says.
type Usage struct {
	At           time.Time
	Model        string
	Effort       string
	PromptTokens int
	// CachedTokens are the prompt's tokens read from the provider's cache, and
	// CacheWriteTokens those written to it, 0 where it reports none.
	CachedTokens     int
	CacheWriteTokens int
	OutputTokens     int
	CostMicroUSD     int64
	// FailedOver is whether a fallback after a server error served it.
	FailedOver bool
}

// Served records a response of the current instruction: its tokens and cost,
// the model that served it, and that model's warm prompt cache.
func (m *Memory) Served(usage Usage) {
	record := m.last()
	if record == nil || usage.Model == "" {
		return
	}
	now := usage.At.Unix()
	record.Requests++
	record.PromptTokens += usage.PromptTokens
	record.CachedTokens += usage.CachedTokens
	record.OutputTokens += usage.OutputTokens
	record.CostMicroUSD += usage.CostMicroUSD
	record.Model, record.Effort = usage.Model, usage.Effort
	if m.Current.Model != usage.Model || m.Current.Effort != usage.Effort {
		if m.Current.Model != "" {
			m.Switches++
		}
		m.Current = Current{Model: usage.Model, Effort: usage.Effort, Since: m.Instructions}
	}
	m.Current.How = ""
	if usage.FailedOver {
		m.Current.How = HowFailover
	}
	if segment := m.segment(record.Segment); segment != nil {
		if segment.FirstModel == "" {
			segment.FirstModel = usage.Model
		}
		segment.LastModel = usage.Model
	}
	m.warm(usage, now)
	m.LastAt = now
}

// surelyWarm is how long every provider keeps a prompt it last read.
const surelyWarm = 5 * time.Minute

// warm refreshes the model's warm entry, the most recently used last. The next
// request can read what this answer read and what it wrote, so a session's
// first answer leaves its prompt warm. A client whose answers read nothing
// while the last one's prompt was still there sends prompts that share none.
func (m *Memory) warm(usage Usage, now int64) {
	entry := Warm{Model: usage.Model, LastUsedAt: now, PrefixTokens: usage.PromptTokens + usage.OutputTokens}
	held := usage.CachedTokens + usage.CacheWriteTokens
	for _, last := range m.Warm {
		if last.Model == usage.Model && usage.CachedTokens == 0 && now-last.LastUsedAt < int64(surelyWarm.Seconds()) {
			held = 0
		}
	}
	if usage.PromptTokens > 0 {
		entry.ReadShare = min(float64(held)/float64(usage.PromptTokens), 1)
	}
	for index, warm := range m.Warm {
		if warm.Model == usage.Model {
			m.Warm = append(m.Warm[:index], m.Warm[index+1:]...)
			break
		}
	}
	m.Warm = append(m.Warm, entry)
	if limit := m.maxWarm(); len(m.Warm) > limit {
		m.Warm = m.Warm[len(m.Warm)-limit:]
	}
}

// ReadAgain dates the model's warm entry from a read of the session's prompt
// that served no request, and reports whether it did. A memory that went on
// after since holds a later prompt, which was not read.
func (m *Memory) ReadAgain(model string, since, at time.Time) bool {
	if m.LastAt > since.Unix() {
		return false
	}
	for index := range m.Warm {
		if m.Warm[index].Model == model {
			m.Warm[index].LastUsedAt = at.Unix()
			return true
		}
	}
	return false
}
