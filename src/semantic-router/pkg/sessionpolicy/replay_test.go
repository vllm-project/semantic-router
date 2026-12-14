package sessionpolicy

import (
	"encoding/csv"
	"fmt"
	"io"
	"os"
	"slices"
	"strconv"
	"testing"
	"time"
)

// replayRow is one instruction of a recorded session, as labels and numbers:
//
//	session,seq,continuity,feedback,tool_results,tool_failures,test,model,prompt_tokens,cached_tokens,output_tokens
//
// continuity and feedback are the labels the questions would give, empty for
// none; test is pass, fail or empty.
type replayRow struct {
	session                  string
	seq                      int
	continuity, feedback     string
	toolResults, toolFailure int
	test, model              string
	prompt, cached, output   int
}

func readReplayRows(t *testing.T, path string) []replayRow {
	t.Helper()
	file, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	reader := csv.NewReader(file)
	if _, err := reader.Read(); err != nil {
		t.Fatalf("%s has no header: %v", path, err)
	}
	var rows []replayRow
	for {
		record, err := reader.Read()
		if err == io.EOF {
			break
		}
		if err != nil || len(record) != 11 {
			t.Fatalf("%s: row %v: %v", path, record, err)
		}
		number := func(field string) int {
			value, _ := strconv.Atoi(field)
			return value
		}
		rows = append(rows, replayRow{
			session: record[0], seq: number(record[1]), continuity: record[2], feedback: record[3],
			toolResults: number(record[4]), toolFailure: number(record[5]), test: record[6], model: record[7],
			prompt: number(record[8]), cached: number(record[9]), output: number(record[10]),
		})
	}
	return rows
}

// replayReport is what replaying the sessions shows of the memory.
type replayReport struct {
	sessions, instructions, updates int
	maxBytes, maxRecords, maxTasks  int
	fullRings, returns, fallbacks   int
	sizes                           []int
	elapsed                         time.Duration
}

func (r replayReport) String() string {
	slices.Sort(r.sizes)
	quantile := func(q float64) int { return r.sizes[int(q*float64(len(r.sizes)-1))] }
	return fmt.Sprintf("%d sessions, %d instructions, %d updates; encoded bytes p50 %d, p95 %d, max %d; at most %d records and %d tasks; %d sessions filled the ring; %d returns; %d instructions without an answer; %.1f µs per update",
		r.sessions, r.instructions, r.updates, quantile(0.5), quantile(0.95), r.maxBytes, r.maxRecords, r.maxTasks,
		r.fullRings, r.returns, r.fallbacks, float64(r.elapsed.Microseconds())/float64(max(r.updates, 1)))
}

// replay runs each session's instructions through the memory, a tool turn
// per tool result and a response per turn, encoding after each instruction
// as the Router stores it. It fails when a memory leaves its bounds or does
// not decode.
func replay(t *testing.T, rows []replayRow) replayReport {
	t.Helper()
	bySession := map[string][]replayRow{}
	var order []string
	for _, row := range rows {
		if _, seen := bySession[row.session]; !seen {
			order = append(order, row.session)
		}
		bySession[row.session] = append(bySession[row.session], row)
	}
	report := replayReport{sessions: len(order)}
	start := time.Now()
	for _, session := range order {
		turns := bySession[session]
		slices.SortFunc(turns, func(a, b replayRow) int { return a.seq - b.seq })
		hasher := NewOpenerHasher("replay-secret", session)
		var memory Memory
		at := time.Unix(1_800_000_000, 0)
		for _, turn := range turns {
			at = at.Add(time.Minute)
			memory.Begin(Instruction{
				At: at, Hash: hasher.Hash(fmt.Sprintf("%s/%d", session, turn.seq)), Decision: "replayed",
				Continuity: Answer{Label: turn.continuity, Probability: 0.8}, Feedback: Answer{Label: turn.feedback, Probability: 0.8},
				Fallback: turn.continuity == "" || turn.feedback == "",
			})
			report.updates++
			for result := 1; result <= turn.toolResults; result++ {
				test := ""
				if result == turn.toolResults {
					test = turn.test
				}
				memory.Observe(Turn{ToolResults: result, ToolFailures: min(result, turn.toolFailure), Test: test})
				memory.Served(Usage{At: at, Model: turn.model, PromptTokens: turn.prompt, CachedTokens: turn.cached, OutputTokens: turn.output})
				report.updates += 2
			}
			memory.Served(Usage{At: at, Model: turn.model, PromptTokens: turn.prompt, CachedTokens: turn.cached, OutputTokens: turn.output})
			report.updates++
			encoded, err := memory.Encode(DefaultMaxBytes)
			if err != nil || len(encoded) > DefaultMaxBytes {
				t.Fatalf("session %s instruction %d: %d bytes, %v", session, turn.seq, len(encoded), err)
			}
			decoded, err := Decode(encoded)
			if err != nil || decoded.Instructions != memory.Instructions {
				t.Fatalf("session %s instruction %d does not decode: %v", session, turn.seq, err)
			}
			memory = *decoded
			report.sizes = append(report.sizes, len(encoded))
			report.maxBytes = max(report.maxBytes, len(encoded))
			report.maxRecords = max(report.maxRecords, len(memory.Records))
			report.maxTasks = max(report.maxTasks, len(memory.Segments))
			if turn.continuity == ContinuityReturns {
				report.returns++
			}
		}
		report.instructions += memory.Instructions
		report.fallbacks += memory.Fallbacks
		if memory.Instructions > MaxRecords {
			report.fullRings++
		}
		if len(memory.Records) > MaxRecords || len(memory.Segments) > MaxSegments || len(memory.Warm) > MaxWarm {
			t.Fatalf("session %s: %d records, %d tasks, %d warm models", session, len(memory.Records), len(memory.Segments), len(memory.Warm))
		}
	}
	report.elapsed = time.Since(start)
	return report
}

// Replaying recorded sessions, long ones and ones with many tool turns
// included, every memory stays within its records, tasks, warm models and
// bytes, and decodes after every instruction. SESSION_POLICY_REPLAY_CSV
// replays a file of recorded sessions in the same columns instead, such as
// metadata exported from Router Replay, and reports what the memory keeps.
func TestReplayKeepsEverySessionBounded(t *testing.T) {
	if path := os.Getenv("SESSION_POLICY_REPLAY_CSV"); path != "" {
		t.Log(replay(t, readReplayRows(t, path)))
		return
	}
	report := replay(t, readReplayRows(t, "testdata/replay_sessions.csv"))
	t.Log(report)
	if report.fullRings == 0 || report.returns == 0 || report.fallbacks == 0 {
		t.Fatalf("the fixture does not exercise a full ring, a return and a missing answer: %s", report)
	}
}
