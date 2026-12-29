package sessionpolicy

import (
	"os"
	"testing"
	"time"
)

// perMillion is a model's prices in USD per million tokens.
func perMillion(input, read, write, output float64) Prices {
	return Prices{Input: input / 1e6, CacheRead: read / 1e6, CacheWrite: write / 1e6, Output: output / 1e6}
}

// A ladder of one vendor's steps, cheapest first.
var (
	haiku      = Step{Model: "haiku", Rung: 0, Vendor: "a", Prices: perMillion(1, 0.1, 1.25, 5)}
	sonnetMed  = Step{Model: "sonnet", Effort: "medium", Rung: 1, Vendor: "a", Prices: perMillion(3, 0.3, 3.75, 15)}
	sonnetHigh = Step{Model: "sonnet", Effort: "high", Rung: 2, Vendor: "a", Prices: perMillion(3, 0.3, 3.75, 15)}
	opusHigh   = Step{Model: "opus", Effort: "high", Rung: 3, Vendor: "a", Prices: perMillion(5, 0.5, 6.25, 25)}
	fableHigh  = Step{Model: "fable", Effort: "high", Rung: 4, Vendor: "a", Prices: perMillion(15, 1.5, 18.75, 75)}
	ladder     = []Step{haiku, sonnetMed, sonnetHigh, opusHigh, fableHigh}
)

// heldSession is a memory whose session holds step, warm, on an open task
// of several instructions.
func heldSession(step Step, instructions int, now time.Time) *Memory {
	m := &Memory{V: Version}
	for index := 0; index < instructions; index++ {
		continuity := ContinuityContinues
		if index == 0 {
			continuity = ContinuityNew
		}
		m.Begin(Instruction{
			At: now.Add(time.Duration(index-instructions) * time.Minute), Hash: "h", Decision: "work",
			Continuity: Answer{Label: continuity, Probability: 0.9}, Feedback: Answer{Label: "neutral", Probability: 0.9},
		})
		m.Served(Usage{
			At: now.Add(time.Duration(index-instructions)*time.Minute + time.Second), Model: step.Model, Effort: step.Effort,
			PromptTokens: 30000, CachedTokens: 27000, OutputTokens: 800,
		})
	}
	return m
}

// around is the situation of an instruction from held: keep, and the
// ladder's steps one up, one down and the next model, with fresh.
func around(held Step, fresh Step, now time.Time) Situation {
	s := Situation{At: now, Held: held, TopRung: len(ladder) - 1, Complexity: "medium", StaticPrefix: 21800}
	s.Candidates = append(s.Candidates, Candidate{ActionKeep, held})
	for index, step := range ladder {
		if step.Model != held.Model || step.Effort != held.Effort {
			continue
		}
		if index+1 < len(ladder) {
			up := ladder[index+1]
			action := ActionModelUp
			if up.Model == held.Model {
				action = ActionEffortUp
			}
			s.Candidates = append(s.Candidates, Candidate{action, up})
		}
		if index > 0 {
			s.Candidates = append(s.Candidates, Candidate{ActionDown, ladder[index-1]})
		}
	}
	return appendFresh(s, fresh)
}

func appendFresh(s Situation, fresh Step) Situation {
	s.Candidates = append(s.Candidates, Candidate{ActionFresh, fresh})
	return s
}

func continuing(p float64) map[string]float64 {
	return map[string]float64{ContinuityContinues: p, ContinuityRelated: 0, ContinuityReturns: 0, ContinuityNew: 1 - p}
}

func negative(p float64) map[string]float64 {
	return map[string]float64{"negative-explicit": p, "negative-implicit": 0, "neutral": 1 - p, "positive": 0}
}

// The policy keeps a continuing task on its step, escalates a cheap step on
// the first confident negative, keeps on a negative it is not sure of, and
// at a low value for an instruction keeps even after a negative.
func TestThePolicyEscalatesOnConfidentNegativesOnly(t *testing.T) {
	now := time.Unix(1_800_000_000, 0)
	for _, tc := range []struct {
		name     string
		held     Step
		feedback map[string]float64
		value    float64
		want     string
	}{
		{"a continuing task keeps its step", sonnetHigh, negative(0.02), 1, ActionKeep},
		{"a confident negative on the cheapest step moves up", haiku, negative(0.9), 1, ActionModelUp},
		{"an unsure negative keeps the step", sonnetHigh, negative(0.3), 1, ActionKeep},
		{"a negative on an expensive step with a low value keeps", opusHigh, negative(0.9), 0.3, ActionKeep},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := heldSession(tc.held, 3, now)
			params := DefaultParams()
			params.ValueUSD = tc.value
			s := around(tc.held, sonnetHigh, now)
			s.Continuity, s.Feedback = continuing(0.95), tc.feedback
			trace := m.Decide(s, params, DefaultPriors())
			if trace.Chosen != tc.want {
				t.Fatalf("chose %s (rule %q), want %s: %+v", trace.Chosen, trace.Rule, tc.want, trace.Actions)
			}
		})
	}
}

// Failed tool results and tests count against the held step even when the
// user says nothing, and an interrupt counts as a negative answer.
func TestToolFailuresAndInterruptsCountAsEvidence(t *testing.T) {
	now := time.Unix(1_800_000_000, 0)
	m := heldSession(haiku, 3, now)
	m.Observe(Turn{ToolResults: 6, ToolFailures: 3, Test: TestFail})
	s := around(haiku, sonnetHigh, now)
	s.Continuity, s.Feedback = continuing(0.95), negative(0)
	quiet := heldSession(haiku, 3, now).Decide(s, DefaultParams(), DefaultPriors())
	failing := m.Decide(s, DefaultParams(), DefaultPriors())
	if failing.Evidence.GapOdds <= quiet.Evidence.GapOdds || failing.Actions[ActionKeep].P >= quiet.Actions[ActionKeep].P {
		t.Fatalf("tool failures did not count: quiet %+v, failing %+v", quiet.Evidence, failing.Evidence)
	}
	s.Interrupted = true
	interrupted := heldSession(haiku, 3, now).Decide(s, DefaultParams(), DefaultPriors())
	if interrupted.Chosen != ActionModelUp {
		t.Fatalf("an interrupt on the cheapest step chose %s: %+v", interrupted.Chosen, interrupted.Actions)
	}
}

// A new task is chosen afresh, which may move down; mid-task a down move
// needs an explicit ask for speed.
func TestDownMovesNeedANewTaskOrAnAsk(t *testing.T) {
	now := time.Unix(1_800_000_000, 0)
	easy := func(continuity map[string]float64, pace string) Trace {
		m := heldSession(opusHigh, 3, now)
		s := around(opusHigh, haiku, now)
		s.Complexity, s.Continuity, s.Feedback, s.Pace = "easy", continuity, negative(0), pace
		return m.Decide(s, DefaultParams(), DefaultPriors())
	}
	if trace := easy(continuing(0.05), ""); trace.Chosen != ActionFresh {
		t.Fatalf("a new easy task chose %s: %+v", trace.Chosen, trace.Actions)
	}
	if trace := easy(continuing(0.95), ""); trace.Chosen != ActionKeep || trace.Actions[ActionFresh].U <= trace.Actions[ActionKeep].U {
		t.Fatalf("mid-task, a cheaper step must be the better utility and still not be chosen: %s %+v", trace.Chosen, trace.Actions)
	} else if trace.Rule == "" {
		t.Fatalf("the trace does not say which rule kept the step: %+v", trace)
	}
	if trace := easy(continuing(0.95), "faster"); trace.Chosen != ActionDown && trace.Chosen != ActionFresh {
		t.Fatalf("an explicit ask for speed chose %s", trace.Chosen)
	}
}

// Right after a switch, a step is held for the minimum dwell unless new
// evidence arrives, and no more than two switches go into four instructions.
func TestHysteresisHoldsAFreshSwitch(t *testing.T) {
	now := time.Unix(1_800_000_000, 0)
	m := heldSession(haiku, 3, now)
	// The last instruction switched to Sonnet.
	m.Served(Usage{At: now.Add(-30 * time.Second), Model: sonnetHigh.Model, Effort: sonnetHigh.Effort, PromptTokens: 30000, CachedTokens: 0, OutputTokens: 800})
	s := around(sonnetHigh, haiku, now)
	s.Continuity, s.Feedback = continuing(0.95), negative(0.5)
	trace := m.Decide(s, DefaultParams(), DefaultPriors())
	for action, step := range trace.Steps {
		if action == trace.Chosen && step.Model != sonnetHigh.Model {
			t.Fatalf("a switch right after a switch: %s (%+v)", trace.Chosen, trace.Actions)
		}
	}
}

// Where the held model's provider renders the effort into the prompt, a step
// of that model at another effort writes the conversation again after the
// static prefix, relative to keep, and its first byte waits for that part;
// elsewhere it reads the held model's cache. The other actions cost the same
// either way.
func TestAnEffortChangeIsColdWhereTheEffortIsInThePrompt(t *testing.T) {
	now := time.Unix(1_800_000_000, 0)
	m := heldSession(sonnetMed, 3, now)
	s := around(sonnetMed, opusHigh, now)
	s.Continuity, s.Feedback = continuing(0.95), negative(0.9)
	elsewhere := m.Decide(s, DefaultParams(), DefaultPriors())
	s.EffortInPrompt = true
	inPrompt := m.Decide(s, DefaultParams(), DefaultPriors())

	if got := elsewhere.Actions[ActionEffortUp].Cache; got != 0 {
		t.Fatalf("an effort change elsewhere costs %v in cache, want 0", got)
	}
	// The held memory's prompt is 30,800 tokens, 90% read from cache: keep
	// writes 3,080 of them, the effort change all 9,000 after the static
	// prefix.
	prefix, warm := float64(inPrompt.Evidence.Prefix), float64(s.StaticPrefix)
	if prefix != 30800 || inPrompt.Evidence.PWarm != 0.9 {
		t.Fatalf("evidence %+v", inPrompt.Evidence)
	}
	want := round((prefix - warm - 0.1*prefix) * (sonnetHigh.Prices.CacheWrite - sonnetHigh.Prices.CacheRead))
	if got := inPrompt.Actions[ActionEffortUp].Cache; got != want || want <= 0 {
		t.Fatalf("an effort change in the prompt costs %v in cache, want %v", got, want)
	}
	if got, want := inPrompt.Actions[ActionEffortUp].Latency, round(DefaultParams().LatencyUSDPerSec*(prefix-warm)/DefaultParams().PrefillTokensPerS); got != want {
		t.Fatalf("its first byte costs %v, want %v", got, want)
	}
	for _, action := range []string{ActionKeep, ActionDown, ActionFresh} {
		if inPrompt.Actions[action] != elsewhere.Actions[action] {
			t.Fatalf("%s: %+v in the prompt, %+v elsewhere", action, inPrompt.Actions[action], elsewhere.Actions[action])
		}
	}
}

// Once the held model's cache has gone cold, keeping it writes the prompt
// again as well, so a step that writes it for less costs less than nothing to
// move to. While the cache is warm the same move pays for the whole write.
func TestAMoveIsCheapestOnceTheCacheIsCold(t *testing.T) {
	now := time.Unix(1_800_000_000, 0)
	s := around(opusHigh, sonnetHigh, now)
	s.Continuity, s.Feedback = continuing(0.05), negative(0)
	warm := heldSession(opusHigh, 3, now).Decide(s, DefaultParams(), DefaultPriors())
	s.At = now.Add(10 * time.Minute)
	cold := heldSession(opusHigh, 3, now).Decide(s, DefaultParams(), DefaultPriors())

	// The prompt is 30,800 tokens, of which the 21,800 of the harness stay
	// warm on both models.
	after := float64(cold.Evidence.Prefix - s.StaticPrefix)
	write := func(step Step) float64 { return step.Prices.CacheWrite - step.Prices.CacheRead }
	if warm.Evidence.PWarm != 0.9 || cold.Evidence.PWarm != 0 || after != 9000 {
		t.Fatalf("warm %+v, cold %+v", warm.Evidence, cold.Evidence)
	}
	if got, want := warm.Actions[ActionFresh].Cache, round(after*write(sonnetHigh)-0.1*30800*write(opusHigh)); got != want || got <= 0 {
		t.Fatalf("leaving a warm cache costs %v, want %v", got, want)
	}
	if got, want := cold.Actions[ActionFresh].Cache, round(after*(write(sonnetHigh)-write(opusHigh))); got != want || got >= 0 {
		t.Fatalf("leaving a cold cache costs %v, want %v", got, want)
	}
	if got := cold.Actions[ActionModelUp].Cache; got <= 0 {
		t.Fatalf("a model that writes the prompt for more costs %v", got)
	}
}

// What an answer wrote is there for the next request to read, so a session is
// warm from its first answer on, and again after one that wrote its prompt
// anew. One whose answers never read what the last one wrote shares no prompt.
func TestAnAnswerLeavesWhatItWroteWarm(t *testing.T) {
	now := time.Unix(1_800_000_000, 0)
	for _, tc := range []struct {
		name string
		// each answer: minutes before now, tokens read and tokens written of
		// 30,000.
		answers [][3]int
		want    float64
	}{
		{"a first answer that wrote its prompt", [][3]int{{1, 0, 29900}}, 0.996667},
		{"a first answer of a provider that reports no writes", [][3]int{{1, 0, 0}}, 0},
		{"an answer that read and wrote", [][3]int{{3, 0, 29900}, {1, 27000, 2900}}, 0.996667},
		{"an answer that wrote it anew after an hour", [][3]int{{61, 0, 29900}, {1, 0, 29900}}, 0.996667},
		{"answers that never read the last one's prompt", [][3]int{{3, 0, 29900}, {2, 0, 29900}, {1, 0, 29900}}, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := &Memory{V: Version}
			for _, answer := range tc.answers {
				at := now.Add(-time.Duration(answer[0]) * time.Minute)
				m.Begin(Instruction{At: at, Hash: "h", Decision: "work"})
				m.Served(Usage{
					At: at, Model: sonnetHigh.Model, Effort: sonnetHigh.Effort,
					PromptTokens: 30000, CachedTokens: answer[1], CacheWriteTokens: answer[2], OutputTokens: 800,
				})
			}
			s := around(sonnetHigh, haiku, now)
			if got := m.Decide(s, DefaultParams(), DefaultPriors()).Evidence.PWarm; got != tc.want {
				t.Fatalf("p_warm = %v, want %v", got, tc.want)
			}
		})
	}
}

// A provider that keeps prompts for longer than five minutes still holds the
// session's after ten.
func TestAStepsOwnCacheLifetimeDecidesWhatIsWarm(t *testing.T) {
	now := time.Unix(1_800_000_000, 0)
	held, other := sonnetHigh, opusHigh
	m := heldSession(held, 3, now)
	m.Warm = append(m.Warm, Warm{Model: other.Model, LastUsedAt: now.Add(-time.Minute).Unix(), PrefixTokens: 30800, ReadShare: 0.9})
	s := around(held, other, now.Add(10*time.Minute))
	s.StaticPrefix = 0
	if trace := m.Decide(s, DefaultParams(), DefaultPriors()); trace.Evidence.PWarm != 0 || trace.Actions[ActionFresh].Cache <= 0 {
		t.Fatalf("after ten minutes a five-minute cache is still warm: %+v", trace)
	}
	for index := range s.Candidates {
		s.Candidates[index].Step.CacheTTL = 30 * time.Minute
	}
	s.Held.CacheTTL = 30 * time.Minute
	if trace := m.Decide(s, DefaultParams(), DefaultPriors()); trace.Evidence.PWarm != 0.9 || trace.Actions[ActionFresh].Cache >= 0 {
		t.Fatalf("after ten minutes a thirty-minute cache is cold: %+v", trace)
	}
}

// The session's own tool loops say how many requests an instruction takes,
// drawn towards the default while there are few of them, and a long loop pays
// a dearer step's prices many times over.
func TestTheSessionsLoopsSetWhatAStepCosts(t *testing.T) {
	now := time.Unix(1_800_000_000, 0)
	loops := func(requests ...int) *Memory {
		m := heldSession(sonnetHigh, 0, now)
		for index, count := range requests {
			m.Begin(Instruction{At: now.Add(time.Duration(index-len(requests)) * time.Minute), Hash: "h", Decision: "work"})
			for range count {
				m.Served(Usage{
					At: now.Add(time.Duration(index-len(requests))*time.Minute + time.Second), Model: sonnetHigh.Model, Effort: sonnetHigh.Effort,
					PromptTokens: 30000, CachedTokens: 27000, OutputTokens: 800,
				})
			}
		}
		return m
	}
	s := around(sonnetHigh, haiku, now)
	s.Continuity, s.Feedback = continuing(0.95), negative(0)
	for _, tc := range []struct {
		requests []int
		want     float64
	}{
		{nil, 5},
		{[]int{40}, 12},        // (4*5 + 40) / 5
		{[]int{1, 1, 1, 1}, 3}, // (4*5 + 4) / 8
		{[]int{90, 90, 2, 2, 2, 2, 2, 2, 2, 2}, 3}, // the last eight: (4*5 + 16) / 12
	} {
		if got := loops(tc.requests...).Decide(s, DefaultParams(), DefaultPriors()).Evidence.Requests; got != tc.want {
			t.Errorf("after loops of %v requests the next is expected to take %v, want %v", tc.requests, got, tc.want)
		}
	}
	short := loops(1, 1, 1, 1).Decide(s, DefaultParams(), DefaultPriors())
	long := loops(40, 40, 40, 40).Decide(s, DefaultParams(), DefaultPriors())
	gap := func(trace Trace) float64 {
		return trace.Actions[ActionModelUp].Tokens - trace.Actions[ActionKeep].Tokens
	}
	if ratio := gap(long) / gap(short); ratio < 7 || ratio > 8 {
		t.Fatalf("a dearer model costs %.1f times as much more in loops of 40 requests as in single answers, want 7.5", ratio)
	}
}

// A read the Router makes while the client's tools run keeps the prompt in the
// provider's cache, so leaving the held step afterwards still costs a rewrite.
func TestAReadKeepsTheHeldStepWarm(t *testing.T) {
	now := time.Unix(1_800_000_000, 0)
	m := heldSession(opusHigh, 3, now)
	s := around(opusHigh, haiku, now.Add(20*time.Minute))
	s.Continuity, s.Feedback = continuing(0.95), negative(0)
	expired := m.Decide(s, DefaultParams(), DefaultPriors())
	if expired.Evidence.PWarm != 0 {
		t.Fatalf("a prompt last read 20 minutes ago is %v warm, want 0", expired.Evidence.PWarm)
	}

	at := now.Add(18 * time.Minute)
	if m.ReadAgain("sonnet", now, at) || m.ReadAgain("opus", now.Add(-time.Hour), at) {
		t.Fatal("a read of another model, or of a prompt from before the last answer, changed the memory")
	}
	if !m.ReadAgain("opus", now, at) {
		t.Fatal("the read did not reach the held model's entry")
	}
	read := m.Decide(s, DefaultParams(), DefaultPriors())
	if read.Evidence.PWarm != 0.9 {
		t.Fatalf("a prompt read 2 minutes ago is %v warm, want 0.9", read.Evidence.PWarm)
	}
	if got, was := read.Actions[ActionDown].Cache, expired.Actions[ActionDown].Cache; got <= was || got <= 0 {
		t.Fatalf("a step down costs %v in cache, was %v with the cache expired", got, was)
	}
}

// An action whose gain over keep is inside the margin is not taken.
func TestTheMarginKeepsCloseCalls(t *testing.T) {
	now := time.Unix(1_800_000_000, 0)
	m := heldSession(sonnetHigh, 3, now)
	params := DefaultParams()
	params.MarginUSD = 10
	s := around(sonnetHigh, sonnetHigh, now)
	s.Continuity, s.Feedback = continuing(0.95), negative(0.95)
	trace := m.Decide(s, params, DefaultPriors())
	if trace.Chosen != ActionKeep || trace.Rule != "margin" {
		t.Fatalf("chose %s with rule %q inside a $10 margin", trace.Chosen, trace.Rule)
	}
}

// A priors file names its calibration; another one, or a rate out of range,
// is refused.
func TestPriorsFilesNameTheirCalibration(t *testing.T) {
	path := t.TempDir() + "/priors.json"
	write := func(body string) {
		t.Helper()
		if err := writeFile(path, body); err != nil {
			t.Fatal(err)
		}
	}
	write(`{"calibration_id":"bench@1","success":{"bottom":{"easy":0.9,"medium":0.7,"hard":0.4},"middle":{"easy":0.95,"medium":0.85,"hard":0.6},"top":{"easy":0.97,"medium":0.92,"hard":0.8}}}`)
	if _, err := LoadPriors(path, "bench@1"); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadPriors(path, "bench@2"); err == nil {
		t.Fatal("a file of another calibration loaded")
	}
	write(`{"calibration_id":"bench@1","success":{"bottom":{"easy":1.2}}}`)
	if _, err := LoadPriors(path, "bench@1"); err == nil {
		t.Fatal("a rate out of range loaded")
	}
}

func writeFile(path, body string) error { return os.WriteFile(path, []byte(body), 0o600) }
