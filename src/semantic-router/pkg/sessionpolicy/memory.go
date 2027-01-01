// Package sessionpolicy keeps what the Router remembers of an agent session's
// routing: the tasks the session worked on, a record of each instruction and
// how its answer went, and the models whose prompt cache is warm. The memory
// holds labels, counts and hashes only, never what a user wrote.
package sessionpolicy

import (
	"encoding/json"
	"errors"
)

// Version is the memory's encoding version. A memory of another version reads
// as none: the session starts a new one.
const Version = 1

// The memory's default capacities, which Limits can change. Every update is
// O(1) in them, and none grows with the session.
const (
	MaxRecords  = 16
	MaxSegments = 8
	MaxWarm     = 8
	// DefaultMaxBytes bounds the encoded memory; the oldest records go first.
	DefaultMaxBytes = 4096
	// DefaultExcerptBytes bounds the part of an opening instruction a summary
	// quotes for one call.
	DefaultExcerptBytes = 120
)

// Memory is one session's routing memory, kept per protection key.
type Memory struct {
	V int `json:"v"`
	// Instructions counts the session's user instructions; tool turns do not
	// count.
	Instructions int   `json:"instr"`
	StartedAt    int64 `json:"t0,omitempty"` // unix seconds of the first instruction
	LastAt       int64 `json:"tl,omitempty"` // unix seconds of the last update
	// Current is the model the session's last answer came from.
	Current Current `json:"cur"`
	// Switches counts the answers that came from another model than the one
	// before.
	Switches int `json:"sw,omitempty"`
	// Fallbacks counts the instructions the decision model gave no
	// continuity or feedback answer for.
	Fallbacks int `json:"fallbacks,omitempty"`
	// Opened counts the segments the session ever opened, so a segment's ID
	// is never reused.
	Opened   int       `json:"opened,omitempty"`
	Segments []Segment `json:"seg,omitempty"`
	Records  []Record  `json:"ring,omitempty"` // oldest first
	Warm     []Warm    `json:"warm,omitempty"`
	// Avoids are the vendors the session keeps off after a server error,
	// each until its cool-down ends.
	Avoids []Avoid `json:"avoid,omitempty"`

	limits Limits
}

// Limits are a memory's capacities: the latest Records instructions, the
// Segments tasks and the Warm models it keeps. A field left zero keeps its
// default capacity.
type Limits struct {
	Records, Segments, Warm int
}

// Bound sets the capacities the memory's updates keep it within. A memory
// that is never bound keeps the default ones.
func (m *Memory) Bound(limits Limits) { m.limits = limits }

func (m *Memory) maxRecords() int  { return capacity(m.limits.Records, MaxRecords) }
func (m *Memory) maxSegments() int { return capacity(m.limits.Segments, MaxSegments) }
func (m *Memory) maxWarm() int     { return capacity(m.limits.Warm, MaxWarm) }

func capacity(limit, fallback int) int {
	if limit > 0 {
		return limit
	}
	return fallback
}

// Current is the model and effort that served the session's last answer, and
// the instruction it started serving. How is HowFailover when a fallback after
// a vendor's server error served that answer.
type Current struct {
	Model  string `json:"m,omitempty"`
	Effort string `json:"e,omitempty"`
	Since  int    `json:"since,omitempty"`
	How    string `json:"how,omitempty"`
}

// Segment is one task of the session: the instructions from the one that
// opened it, and every later one that continued it or returned to it.
type Segment struct {
	ID     int  `json:"id"`
	Opened int  `json:"opened"` // the instruction that opened it
	Last   int  `json:"last"`   // the last instruction that worked on it
	Open   bool `json:"open,omitempty"`
	// Decision and Role are the matched decision and the role answer of the
	// segment's first instruction.
	Decision string `json:"d,omitempty"`
	Role     string `json:"role,omitempty"`
	// Opener points at the segment's opening instruction in the conversation
	// the client resends; the instruction itself is never kept.
	Opener     Opener `json:"op"`
	FirstModel string `json:"m0,omitempty"`
	LastModel  string `json:"m1,omitempty"`
	Negatives  int    `json:"neg,omitempty"`
	Positives  int    `json:"pos,omitempty"`
	Returns    int    `json:"ret,omitempty"`
}

// Opener is a pointer to an instruction: its position among the session's
// instructions counted from the end (1 is the current one), and its hash
// under the session's OpenerHasher.
type Opener struct {
	FromEnd int    `json:"from_end"`
	Hash    string `json:"hash"`
}

// Record is one instruction: what the decision model read of it, the model
// that answered, and how the answer went.
type Record struct {
	I       int   `json:"i"`
	T       int64 `json:"t"` // seconds since the session's first instruction
	Segment int   `json:"seg"`
	// Decision is the matched decision; Role, Pace, Continuity and Feedback
	// are the decision model's answers, Feedback about the previous answer.
	Decision    string  `json:"d,omitempty"`
	Role        string  `json:"role,omitempty"`
	Pace        string  `json:"pace,omitempty"`
	Continuity  string  `json:"cont,omitempty"`
	ContinuityP float64 `json:"cont_p,omitempty"`
	Feedback    string  `json:"fb,omitempty"`
	FeedbackP   float64 `json:"fb_p,omitempty"`
	// Source is where the continuity and feedback labels came from:
	// system_one, or fallback when the decision model gave no answer.
	Source string `json:"src,omitempty"`
	Model  string `json:"m,omitempty"`
	Effort string `json:"e,omitempty"`
	// Chosen is the action the session policy chose for the instruction,
	// which observe mode records and does not take.
	Chosen       string  `json:"chosen,omitempty"`
	Requests     int     `json:"req,omitempty"`
	PromptTokens int     `json:"prompt,omitempty"`
	CachedTokens int     `json:"cached,omitempty"`
	OutputTokens int     `json:"out,omitempty"`
	CostMicroUSD int64   `json:"cost,omitempty"`
	Outcome      Outcome `json:"outcome"`
}

// Outcome is how a record's answer went: its tool and test results, and
// what the next instruction said or did about it.
type Outcome struct {
	ToolResults  int `json:"tools,omitempty"`
	ToolFailures int `json:"tool_fail,omitempty"`
	// Test is the last test run's result: pass, fail, or empty for none.
	Test string `json:"test,omitempty"`
	// Feedback is the next instruction's feedback answer about this answer.
	Feedback  string  `json:"fb,omitempty"`
	FeedbackP float64 `json:"fb_p,omitempty"`
	// Interrupted is whether the user stopped this answer, and Retried
	// whether the next instruction repeated this one.
	Interrupted bool `json:"interrupt,omitempty"`
	Retried     bool `json:"retry,omitempty"`
	// Closed is whether a next instruction arrived.
	Closed bool `json:"closed,omitempty"`
}

// Warm is a model the session's prompt cache was last written or read on.
type Warm struct {
	Model        string  `json:"m"`
	LastUsedAt   int64   `json:"at"`
	PrefixTokens int     `json:"prefix,omitempty"`
	ReadShare    float64 `json:"read,omitempty"` // the share of its last prompt the next request can read
}

// Encode returns the memory as JSON of at most maxBytes (DefaultMaxBytes when
// maxBytes is not positive). It drops the oldest records first, then the
// least recently used closed segments, then the coldest warm entries.
func (m *Memory) Encode(maxBytes int) ([]byte, error) {
	if maxBytes <= 0 {
		maxBytes = DefaultMaxBytes
	}
	for {
		data, err := json.Marshal(m)
		if err != nil || len(data) <= maxBytes {
			return data, err
		}
		if !m.shed() {
			return nil, errors.New("session routing memory does not fit its byte limit")
		}
	}
}

// shed drops one entry to make the memory smaller, and reports whether there
// was one to drop.
func (m *Memory) shed() bool {
	switch {
	case len(m.Records) > 1:
		m.Records = m.Records[1:]
	case m.dropClosedSegment():
	case len(m.Warm) > 1:
		m.Warm = m.Warm[1:]
	default:
		return false
	}
	return true
}

// Decode reads an encoded memory. A memory of another version, or none,
// reads as a new memory.
func Decode(data []byte) (*Memory, error) {
	memory := &Memory{}
	if len(data) == 0 {
		return memory, nil
	}
	if err := json.Unmarshal(data, memory); err != nil {
		return &Memory{}, err
	}
	if memory.V != Version {
		return &Memory{}, nil
	}
	return memory, nil
}

// Later reports whether m is a later state of the session's memory than
// other: it holds more instructions, or as many and more responses to the
// last one. Each update the Router stores begins an instruction or records a
// response, so of two copies of one session's memory the later is the one
// that more of its updates reached.
func (m *Memory) Later(other *Memory) bool {
	if m.Instructions != other.Instructions {
		return m.Instructions > other.Instructions
	}
	return m.lastRequests() > other.lastRequests()
}

func (m *Memory) lastRequests() int {
	if last := m.last(); last != nil {
		return last.Requests
	}
	return 0
}

func (m *Memory) last() *Record {
	if len(m.Records) == 0 {
		return nil
	}
	return &m.Records[len(m.Records)-1]
}

func (m *Memory) segment(id int) *Segment {
	for index := range m.Segments {
		if m.Segments[index].ID == id {
			return &m.Segments[index]
		}
	}
	return nil
}

func (m *Memory) openSegment() *Segment {
	for index := range m.Segments {
		if m.Segments[index].Open {
			return &m.Segments[index]
		}
	}
	return nil
}

// dropClosedSegment drops the least recently used closed segment.
func (m *Memory) dropClosedSegment() bool {
	oldest := -1
	for index, segment := range m.Segments {
		if !segment.Open && (oldest < 0 || segment.Last < m.Segments[oldest].Last) {
			oldest = index
		}
	}
	if oldest < 0 {
		return false
	}
	m.Segments = append(m.Segments[:oldest], m.Segments[oldest+1:]...)
	return true
}
