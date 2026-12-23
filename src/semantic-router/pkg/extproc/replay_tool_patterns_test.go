package extproc

import (
	"strconv"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
)

func patternReplay(t *testing.T, source string, reserve int) func(string, string) *routerreplay.ToolWindowDiagnostics {
	t.Helper()
	cfg := strings.Replace(toolTurnWindowConfig(1, "progress"), "repeated_tool_result", source, 1)
	if reserve > 0 {
		cfg = strings.Replace(cfg, "steps: 1", "steps: 1\n          retry_steps: "+strconv.Itoa(reserve), 1)
	}
	r := toolTurnWindowRouterFromConfig(t, cfg)
	messages := []map[string]any{{"role": "user", "content": "check the resource"}}
	return func(target, result string) *routerreplay.ToolWindowDiagnostics {
		t.Helper()
		id := strconv.Itoa(len(messages))
		call := map[string]any{"id": id, "type": "function", "function": map[string]any{
			"name": "lookup", "arguments": `{"query":"` + target + `"}`,
		}}
		messages = append(messages,
			map[string]any{"role": "assistant", "tool_calls": []any{call}},
			map[string]any{"role": "tool", "tool_call_id": id, "content": result})
		body := mustToolLoopJSON(t, map[string]any{"model": "vllm-sr/auto", "messages": messages})
		req, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.OpenAIChatV1, body)
		if err != nil {
			t.Fatal(err)
		}
		_, model, d, err := r.ReplayToolTurn(req.Model, "pattern", id, &req)
		if err != nil || d == nil || !d.Committed || (model == "premium") != (d.Action != "evaluate") {
			t.Fatalf("dispatch %s: model=%s trace=%+v err=%v", id, model, d, err)
		}
		return d
	}
}

func TestReplayToolRevisitRunConsumesOnlyOneEpisode(t *testing.T) {
	for _, distinct := range []bool{false, true} {
		checkRevisitExit(t, distinct)
	}
}

func checkRevisitExit(t *testing.T, distinct bool) {
	t.Helper()
	step := patternReplay(t, "tool_revisit_run", 0)
	for i, key := range []string{"a", "b", "c", "b", "a", "c", "a", "b", "a", "b"} {
		output := "pending"
		if distinct {
			output = key
		}
		if i == 7 || i == 9 {
			output = "new"
		}
		d := step(key, output)
		want := "evaluate"
		switch i {
		case 3, 9:
			want = "open"
		case 4:
			// The existing progress exit compares adjacent visible output.
			// Leaving early must not cause another opening in the same run.
			if !distinct {
				want = "hold"
			} else if d.Exit != "changed_feedback" {
				t.Fatalf("expected progress exit: %+v", d)
			}
		}
		if d.Action != want {
			t.Fatalf("step %d: want %s, got %+v", i, want, d)
		}
	}
}

func TestReplayToolPatternsConsumeOnlyCurrentRun(t *testing.T) {
	for _, source := range []string{"tool_feedback_plateau", "tool_result_cycle"} {
		step := patternReplay(t, source, 0)
		call := func(i int, output string) *routerreplay.ToolWindowDiagnostics {
			if source == "tool_result_cycle" {
				return step(strconv.Itoa(i%2), output)
			}
			return step("list all jobs"+strings.Repeat(" more", i), output)
		}
		start := 1
		if source == "tool_result_cycle" {
			start = 3
		}
		for i := 0; i < start; i++ {
			if d := call(i, "pending"); d.Action != "evaluate" {
				t.Fatalf("%s fired too early: %+v", source, d)
			}
		}
		for i, action := range []string{"open", "hold", "evaluate", "evaluate"} {
			if d := call(start+i, "pending"); d.Action != action {
				t.Fatalf("%s step %d: %+v", source, i, d)
			}
		}
		for i := 0; i <= start; i++ {
			if d := call(start+4+i, "changed"); (d.Action == "open") != (i == start) {
				t.Fatalf("%s new run at %d: %+v", source, i, d)
			}
		}
	}
}

func TestReplayOperationCycleWaitsForTwoCopiesAndConsumesOnce(t *testing.T) {
	step := patternReplay(t, "tool_operation_cycle", 0)
	for i, op := range []string{"a", "b", "a", "b", "a", "b", "a", "c", "a", "c"} {
		d := step(op, "sample-"+strconv.Itoa(i))
		if (d.Action == "open") != (i == 3 || i == 9) {
			t.Fatalf("step %d: %+v", i, d)
		}
	}
}
