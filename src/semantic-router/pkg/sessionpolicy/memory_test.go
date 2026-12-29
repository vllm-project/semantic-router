package sessionpolicy

import (
	"fmt"
	"strings"
	"testing"
	"time"
)

var sessionStart = time.Unix(1_800_000_000, 0)

// session is an agent session as the Router reads it: the instructions it
// has sent so far, and the memory it keeps.
type session struct {
	hasher       OpenerHasher
	instructions []string
	memory       Memory
}

func newSession() *session {
	return &session{hasher: NewOpenerHasher("deployment-secret", "session-1")}
}

// instruct sends an instruction with the decision model's continuity and
// feedback answers.
func (s *session) instruct(text, continuity, feedback string) {
	s.instructions = append(s.instructions, text)
	s.memory.Begin(Instruction{
		At:   sessionStart.Add(time.Duration(len(s.instructions)) * time.Minute),
		Hash: s.hasher.Hash(text), Decision: "code", Role: "work",
		Continuity: Answer{Label: continuity, Probability: 0.9},
		Feedback:   Answer{Label: feedback, Probability: 0.8},
		Fallback:   continuity == "" || feedback == "",
	})
}

func (s *session) serve(model string, prompt, cached int) {
	s.memory.Served(Usage{
		At:    sessionStart.Add(time.Duration(len(s.instructions))*time.Minute + time.Second),
		Model: model, PromptTokens: prompt, CachedTokens: cached, OutputTokens: 100, CostMicroUSD: 1500,
	})
}

// The memory puts each instruction on a task as its continuity answer says,
// closes each record with what the next instruction says about its answer,
// and keeps every pointer on its opening instruction.
func TestTheMemoryFollowsTheSessionsTasks(t *testing.T) {
	s := newSession()
	s.instruct("Plan a TTL cache module.", ContinuityNew, "neutral")
	s.serve("planner", 4000, 0)
	s.instruct("Good. Continue with the tests.", ContinuityContinues, "positive")
	s.memory.Observe(Turn{ToolResults: 3, ToolFailures: 1})
	s.memory.Observe(Turn{ToolResults: 5, ToolFailures: 2, Test: TestFail})
	s.serve("planner", 9000, 8000)
	s.instruct("Unrelated quick question: what does HTTP 429 mean?", ContinuityNew, "neutral")
	s.serve("quick", 500, 0)
	s.instruct("Back to the cache module: add eviction.", ContinuityReturns, "neutral")

	m := s.memory
	if m.Instructions != 4 || len(m.Records) != 4 || len(m.Segments) != 2 {
		t.Fatalf("instructions %d, records %d, segments %d; want 4, 4, 2", m.Instructions, len(m.Records), len(m.Segments))
	}
	var segments []int
	for _, record := range m.Records {
		segments = append(segments, record.Segment)
	}
	if fmt.Sprint(segments) != "[1 1 2 1]" {
		t.Fatalf("records on segments %v, want [1 1 2 1]", segments)
	}
	cache, side := m.segment(1), m.segment(2)
	if !cache.Open || side.Open || cache.Returns != 1 || cache.Positives != 1 {
		t.Fatalf("cache task %+v, side question %+v", cache, side)
	}
	if cache.Opener.FromEnd != 4 || side.Opener.FromEnd != 2 {
		t.Fatalf("openers %d and %d from the end, want 4 and 2", cache.Opener.FromEnd, side.Opener.FromEnd)
	}
	tests := m.Records[1].Outcome
	if !tests.Closed || tests.ToolResults != 5 || tests.ToolFailures != 2 || tests.Test != TestFail || tests.Feedback != "neutral" {
		t.Fatalf("the tests instruction's outcome %+v", tests)
	}
	if m.Records[0].Outcome.Feedback != "positive" || m.Records[3].Outcome.Closed {
		t.Fatalf("first outcome %+v, last %+v", m.Records[0].Outcome, m.Records[3].Outcome)
	}
	if m.Switches != 1 || m.Current.Model != "quick" || len(m.Warm) != 2 || m.Warm[1].Model != "quick" {
		t.Fatalf("switches %d, current %+v, warm %+v", m.Switches, m.Current, m.Warm)
	}
	if share := m.Warm[0].ReadShare; share < 0.88 || share > 0.89 {
		t.Fatalf("planner read share %v, want 8000/9000", share)
	}
}

// An instruction the decision model gave no continuity answer for continues
// the open task, and the record says its labels came from the fallback.
func TestAnUnansweredInstructionContinuesTheOpenTask(t *testing.T) {
	s := newSession()
	s.instruct("Plan a TTL cache module.", ContinuityNew, "neutral")
	s.instruct("Now the tests.", "", "")
	if len(s.memory.Segments) != 1 || s.memory.Records[1].Segment != 1 || s.memory.Records[1].Source != SourceFallback || s.memory.Fallbacks != 1 {
		t.Fatalf("memory %+v", s.memory)
	}
}

// A negative answer, an interrupt and a repeat each count against the task
// whose answer they judge.
func TestNegativeEvidenceCountsAgainstTheTask(t *testing.T) {
	s := newSession()
	s.instruct("Fix the build.", ContinuityNew, "neutral")
	s.instruct("That is wrong.", ContinuityContinues, "negative-explicit")
	s.memory.Begin(Instruction{At: sessionStart.Add(time.Hour), Hash: s.hasher.Hash("That is wrong."), Continuity: Answer{Label: ContinuityContinues}, Feedback: Answer{Label: "neutral"}, Repeated: true})
	s.memory.Begin(Instruction{At: sessionStart.Add(2 * time.Hour), Hash: s.hasher.Hash("Use make."), Continuity: Answer{Label: ContinuityContinues}, Feedback: Answer{Label: "neutral"}, Interrupted: true})
	if negatives := s.memory.segment(1).Negatives; negatives != 3 {
		t.Fatalf("%d negatives, want 3", negatives)
	}
	if !s.memory.Records[1].Outcome.Retried || !s.memory.Records[2].Outcome.Interrupted {
		t.Fatalf("outcomes %+v and %+v", s.memory.Records[1].Outcome, s.memory.Records[2].Outcome)
	}
}

// However long the session, the memory keeps at most its capacities, and its
// encoding fits the byte limit by dropping the oldest records first.
func TestTheMemoryStaysBounded(t *testing.T) {
	s := newSession()
	for index := 0; index < 60; index++ {
		continuity := ContinuityContinues
		if index%3 == 0 {
			continuity = ContinuityNew
		}
		s.instruct(fmt.Sprintf("Instruction %d.", index), continuity, "neutral")
		s.memory.Observe(Turn{ToolResults: 4, ToolFailures: 1, Test: TestPass})
		s.serve(fmt.Sprintf("model-%d", index%11), 12000, 9000)
	}
	m := s.memory
	if len(m.Records) != MaxRecords || len(m.Segments) > MaxSegments || len(m.Warm) != MaxWarm {
		t.Fatalf("%d records, %d segments, %d warm entries", len(m.Records), len(m.Segments), len(m.Warm))
	}
	full, err := m.Encode(0)
	if err != nil || len(full) > DefaultMaxBytes {
		t.Fatalf("encoded %d bytes, err %v", len(full), err)
	}
	small := m
	small.Records = append([]Record(nil), m.Records...)
	small.Segments = append([]Segment(nil), m.Segments...)
	data, err := small.Encode(1500)
	if err != nil || len(data) > 1500 {
		t.Fatalf("encoded %d bytes into 1500, err %v", len(data), err)
	}
	decoded, err := Decode(data)
	if err != nil || decoded.Instructions != 60 || decoded.last().I != 60 || len(decoded.Records) >= MaxRecords {
		t.Fatalf("decoded %+v, err %v", decoded, err)
	}
}

// Of two copies of a session's memory, the later is the one more of its
// updates reached: more instructions, or as many and more responses to the
// last one, even once the oldest records are dropped.
func TestTheLaterMemoryIsTheOneMoreUpdatesReached(t *testing.T) {
	s := newSession()
	var copies []Memory
	keep := func() {
		kept := s.memory
		kept.Records = append([]Record(nil), s.memory.Records...)
		copies = append(copies, kept)
	}
	keep()
	for index := 0; index < MaxRecords+2; index++ {
		s.instruct(fmt.Sprintf("Instruction %d.", index), ContinuityContinues, "neutral")
		keep()
		s.serve("model", 12000, 9000)
		keep()
		s.memory.Observe(Turn{ToolResults: 2})
		s.serve("model", 13000, 12000)
		keep()
	}
	for i := range copies {
		for j := range copies {
			if got, want := copies[j].Later(&copies[i]), j > i; got != want {
				t.Fatalf("copy %d later than copy %d = %v, want %v", j, i, got, want)
			}
		}
	}
}

// A memory of another version, or no memory, reads as a new one.
func TestDecodeReadsAnotherVersionAsNew(t *testing.T) {
	for _, data := range []string{"", `{"v":2,"instr":9}`} {
		memory, err := Decode([]byte(data))
		if err != nil || memory.Instructions != 0 {
			t.Fatalf("Decode(%q) = %+v, %v", data, memory, err)
		}
	}
	if _, err := Decode([]byte("{")); err == nil {
		t.Fatal("broken JSON decoded without an error")
	}
}

// Resolve finds each opener in the request's instructions, moves a pointer
// that the memory let drift, and leaves a changed instruction unresolved.
func TestResolveFindsTheOpeners(t *testing.T) {
	s := newSession()
	s.instruct("Plan a TTL cache module.", ContinuityNew, "neutral")
	s.instruct("Unrelated: what is HTTP 429?", ContinuityNew, "neutral")
	s.instruct("Back to the cache.", ContinuityReturns, "neutral")
	// The client sent an instruction the memory never saw.
	request := []string{"Plan a TTL cache module.", "Unrelated: what is HTTP 429?", "Back to the cache.", "Add eviction."}
	resolved := s.memory.Resolve(request, s.hasher)
	if resolved[1] != request[0] || resolved[2] != request[1] {
		t.Fatalf("resolved %v", resolved)
	}
	if from := s.memory.segment(1).Opener.FromEnd; from != 4 {
		t.Fatalf("the cache task's pointer is %d from the end, want 4", from)
	}
	compacted := []string{"(summary of earlier work)", "Back to the cache.", "Add eviction."}
	if resolved := s.memory.Resolve(compacted, s.hasher); len(resolved) != 0 {
		t.Fatalf("resolved %v in a compacted conversation", resolved)
	}
	other := NewOpenerHasher("deployment-secret", "session-2")
	if resolved := s.memory.Resolve(request, other); len(resolved) != 0 {
		t.Fatalf("another session's hasher resolved %v", resolved)
	}
}

// A hash is bound to the deployment's secret and the session.
func TestTheOpenerHashIsBoundToTheSecretAndSession(t *testing.T) {
	text := "Plan a TTL cache module."
	hashes := map[string]bool{}
	for _, hasher := range []OpenerHasher{
		NewOpenerHasher("secret-a", "session-1"), NewOpenerHasher("secret-b", "session-1"),
		NewOpenerHasher("secret-a", "session-2"), NewOpenerHasher("", "session-1"),
	} {
		hash := hasher.Hash(text)
		if len(hash) != 16 || hashes[hash] {
			t.Fatalf("hash %q repeats or is not 64 bits", hash)
		}
		hashes[hash] = true
	}
	if NewOpenerHasher("secret-a", "session-1").Hash(text) != NewOpenerHasher("secret-a", "session-1").Hash("  "+text+"\n") {
		t.Fatal("surrounding space changed the hash")
	}
}

// The summary a new instruction's questions read, before the instruction is
// recorded, quotes each resolved opener's first sentence for that one call,
// says how the instruction it replies to went so far, and gives an
// unresolved task its labels only. The encoded memory holds no instruction
// text at all.
func TestTheSummaryQuotesOnlyWhatTheRequestHolds(t *testing.T) {
	s := newSession()
	s.instruct("Unrelated quick question: what does HTTP 429 mean?", ContinuityNew, "neutral")
	s.instruct("Plan a TTL cache module. Keep it small.", ContinuityNew, "neutral")
	s.serve("planner", 4000, 0)
	s.instruct("Add tests for the sliding expiry.", ContinuityContinues, "positive")
	s.memory.Observe(Turn{ToolResults: 5, ToolFailures: 2, Test: TestFail})
	// The next request's earlier instructions, the side question compacted
	// out of the conversation.
	earlier := []string{"(summary of the earlier conversation)", "Plan a TTL cache module. Keep it small.", "Add tests for the sliding expiry."}
	summary := s.memory.Summary(s.memory.Resolve(earlier, s.hasher), 0)
	want := strings.Join([]string{
		"Active task (2 instructions): decision=code role=work model=planner",
		`  opened with: "Plan a TTL cache module."`,
		"  last outcome: 2 of 5 tool results failed; tests fail",
		"Earlier tasks:",
		"  [1] decision=code role=work; its opening instruction is no longer in the conversation",
	}, "\n")
	if summary != want {
		t.Fatalf("summary:\n%s\nwant:\n%s", summary, want)
	}
	encoded, err := s.memory.Encode(0)
	if err != nil {
		t.Fatal(err)
	}
	for _, word := range []string{"TTL", "cache", "sliding", "HTTP", "eviction", "Plan"} {
		if strings.Contains(string(encoded), word) {
			t.Fatalf("the encoded memory holds %q: %s", word, encoded)
		}
	}
}

func TestFirstSentenceCutsOnARuneBoundary(t *testing.T) {
	for _, tc := range []struct{ text, want string }{
		{"Plan a TTL cache. Keep it small.", "Plan a TTL cache."},
		{"Version 1.2 of the cache\nthen tests", "Version 1.2 of the cache"},
		{"实现一个缓存。然后写测试。", "实现一个缓存。"},
		{strings.Repeat("缓存", 50), strings.Repeat("缓存", 6) + "缓…"},
	} {
		if got := firstSentence(tc.text, 40); got != tc.want {
			t.Errorf("firstSentence(%q) = %q, want %q", tc.text, got, tc.want)
		}
	}
}

// A return names its task by its number in the summary's list of earlier
// tasks, most recent first. A bare return, or a number the list does not
// have, goes back to the most recent.
func TestAReturnGoesToTheTaskItNames(t *testing.T) {
	s := newSession()
	s.instruct("Plan a TTL cache module.", ContinuityNew, "neutral")
	s.serve("planner", 4000, 0)
	s.instruct("Unrelated: what does HTTP 429 mean?", ContinuityNew, "neutral")
	s.serve("fast", 500, 0)
	s.instruct("Now write a CSV parser.", ContinuityNew, "neutral")
	if step, ok := s.memory.ReturnStep(2); !ok || step.Model != "planner" {
		t.Fatalf("returns:2 goes back to the planner's task, got %+v", step)
	}
	if step, ok := s.memory.ReturnStep(0); !ok || step.Model != "fast" {
		t.Fatalf("a bare return goes back to the most recent task, got %+v", step)
	}
	if summary := s.memory.Summary(nil, 0); !strings.Contains(summary, "Earlier tasks:\n  [1] decision=code role=work") ||
		!strings.Contains(summary, "\n  [2] decision=code role=work") || strings.Contains(summary, "[3]") {
		t.Fatalf("summary numbers the two earlier tasks:\n%s", summary)
	}
	s.instruct("Back to the cache module: add eviction.", "returns:2", "neutral")
	s.instruct("Back to the parser.", ContinuityReturns, "neutral")
	s.instruct("And the 429 question again.", "returns:3", "neutral")
	var segments []string
	for _, record := range s.memory.Records {
		segments = append(segments, fmt.Sprint(record.Segment))
	}
	if got := strings.Join(segments, " "); got != "1 2 3 1 3 1" {
		t.Fatalf("records on tasks %s, want 1 2 3 1 3 1", got)
	}
}

func TestReturnAnswersNameTheirTask(t *testing.T) {
	for label, want := range map[string][2]int{
		"returns": {0, 1}, "returns:1": {1, 1}, "returns:3": {3, 1}, "returns:9": {0, 1}, "new": {0, 0}, "continues": {0, 0},
	} {
		index, ok := ReturnIndex(label)
		if index != want[0] || ok != (want[1] == 1) {
			t.Fatalf("ReturnIndex(%q) = %d, %v", label, index, ok)
		}
	}
	mass, index := ReturnAnswer(map[string]float64{"returns:1": 0.2, "returns:2": 0.5, "continues": 0.3})
	if mass < 0.69 || mass > 0.71 || index != 2 {
		t.Fatalf("ReturnAnswer = %v, %d; want 0.7, 2", mass, index)
	}
	if mass, _ := ReturnAnswer(map[string]float64{"new": 1}); mass != 0 {
		t.Fatalf("a new task is no return: %v", mass)
	}
}

// A bound memory keeps its own capacities: fewer than the defaults, or more.
func TestABoundMemoryKeepsItsLimits(t *testing.T) {
	for _, limits := range []Limits{{Records: 4, Segments: 2, Warm: 2}, {Records: 32, Segments: 16, Warm: 16}} {
		s := newSession()
		s.memory.Bound(limits)
		for index := 0; index < 60; index++ {
			continuity := ContinuityContinues
			if index%3 == 0 {
				continuity = ContinuityNew
			}
			s.instruct(fmt.Sprintf("Instruction %d.", index), continuity, "neutral")
			s.serve(fmt.Sprintf("model-%d", index%20), 12000, 9000)
		}
		m := s.memory
		if len(m.Records) != limits.Records || len(m.Segments) > limits.Segments || len(m.Warm) != limits.Warm {
			t.Fatalf("limits %+v: %d records, %d segments, %d warm entries", limits, len(m.Records), len(m.Segments), len(m.Warm))
		}
		if m.last().I != 60 {
			t.Fatalf("limits %+v: the latest record is instruction %d", limits, m.last().I)
		}
	}
}
