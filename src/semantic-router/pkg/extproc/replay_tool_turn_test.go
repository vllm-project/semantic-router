package extproc

import (
	"strconv"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

func TestRoutingClassHints(t *testing.T) {
	r := &OpenAIRouter{Config: &config.RouterConfig{}}
	for _, tc := range []struct{ header, metadata, want string }{
		{" COMPACTION ", "main", "compaction"},
		{"other", "auxiliary", "auxiliary"},
		{"", "unknown", ""},
		{strings.Repeat("x", 512), "", ""},
		{"main", "compaction", "main"},
		{" RECOVERY ", "compaction", "recovery"},
		{"compaction", "recovery", "compaction"},
		{"", "Recovery", "recovery"},
		{" Finalization ", "main", "finalization"},
		{"", "Finalization", "finalization"},
	} {
		ctx := &RequestContext{
			Headers:         map[string]string{"x-purpose": tc.header},
			SemanticRequest: &llmprotocol.Request{Metadata: map[string]string{"purpose": tc.metadata}},
		}
		r.Config.RoutingInput = config.RoutingInputConfig{}
		r.captureRequestClass(ctx)
		if ctx.requestClassHint != "" {
			t.Fatal("class hints must be opt-in")
		}
		r.Config.RoutingInput = config.RoutingInputConfig{RequestClassHeader: "x-purpose", RequestClassMetadataKey: "purpose"}
		r.captureRequestClass(ctx)
		if got := agentFacts(ctx, config.RouterLearningProtectionConfig{}).RequestClass; got != tc.want {
			t.Fatalf("got %q, want %q", got, tc.want)
		}
	}
}

func TestSideRequestKeepsMainToolWindow(t *testing.T) {
	doc := strings.Replace(toolTurnWindowConfig(1, "progress"), "    signals:", `    signals:
      agent:
        - name: side
          request_classes: [compaction, auxiliary, finalization]
        - name: correction
          request_classes: [recovery]`, 1)
	doc = strings.Replace(doc, "    decisions:", `    decisions:
      - name: summarize
        priority: 300
        rules: {type: agent, name: side}
        modelRefs: [{model: worker}]
      - name: recover
        priority: 250
        rules: {type: agent, name: correction}
        modelRefs: [{model: premium}]`, 1)
	r := toolTurnWindowRouterFromConfig(t, doc+`
global:
  router:
    routing_input:
      request_class_header: x-purpose
      request_class_metadata_key: purpose
    allow_request_extension_fields: [client_data]
`)
	codec, err := r.ToolReplayCodec()
	if err != nil {
		t.Fatal(err)
	}
	messages := []map[string]any{{"role": "user", "content": "review the artifact"}}
	for i := range 4 {
		id := "call-" + strconv.Itoa(i)
		call := map[string]any{"id": id, "type": "function", "function": map[string]any{"name": "read", "arguments": `{"path":"note"}`}}
		messages = append(messages,
			map[string]any{"role": "assistant", "tool_calls": []any{call}},
			map[string]any{"role": "tool", "tool_call_id": id, "content": "same result"},
		)
	}
	for i, tc := range []struct {
		n                          int
		header, meta, name, action string
		sequence                   int
	}{
		{2, "", "", "escalate", "open", 1},
		{3, "compaction", "main", "summarize", "evaluate", 1},
		{3, "", "auxiliary", "summarize", "evaluate", 1},
		{3, "", "compaction", "summarize", "evaluate", 2},
		{3, "recovery", "", "recover", "evaluate", 1},
		{3, "", "recovery", "recover", "evaluate", 2},
		{3, "finalization", "", "summarize", "evaluate", 1},
		{3, "", "finalization", "summarize", "evaluate", 2},
		{3, "", "", "escalate", "hold", 2},
		{4, "", "", "work", "evaluate", 3},
	} {
		body := mustToolLoopJSON(t, map[string]any{
			"model": "vllm-sr/auto", "max_tokens": 64, "messages": messages[:1+2*tc.n],
			"metadata": map[string]string{"purpose": tc.meta}, "client_data": map[string]any{"opaque": true},
		})
		req, _, _, err := codec.DecodeRequestForMutation(llmprotocol.OpenAIChatV1, body)
		if err != nil {
			t.Fatal(err)
		}
		name, _, d, err := r.ReplayToolTurnWithClass(req.Model, "single", strconv.Itoa(i), &req, tc.header)
		if err != nil || name != tc.name || d == nil || d.Action != tc.action || d.Sequence != tc.sequence || d.RequestClassHeader != tc.header {
			t.Fatalf("turn %d: decision=%q trace=%+v err=%v", i, name, d, err)
		}
	}
}

func TestReplayRecoveryIsOptInAndLocalToOneRequest(t *testing.T) {
	const line = "The service is waiting for another sample."
	ordinary := toolTurnWindowConfig(1, "progress")
	doc := strings.Replace(ordinary, "    signals:", `    signals:
      agent:
        - name: correction
          request_classes: [recovery]`, 1)
	doc = strings.Replace(doc, "    decisions:", `    decisions:
      - name: recover
        priority: 300
        rules: {type: agent, name: correction}
        modelRefs: [{model: premium}]`, 1)
	input := `
global:
  router:
    routing_input:
      request_class_header: x-purpose
`
	call := map[string]any{"id": "lookup", "type": "function", "function": map[string]any{"name": "lookup", "arguments": "{}"}}
	messages := []map[string]any{
		{"role": "user", "content": "Find the latest sample."},
		{"role": "assistant", "tool_calls": []any{call}},
		{"role": "tool", "tool_call_id": "lookup", "content": "ready"},
		{"role": "assistant", "content": strings.Repeat(line+"\n", 4)},
		{"role": "user", "content": "Stop repeating " + line},
		{"role": "assistant", "content": "Found the sample."},
		{"role": "user", "content": "Explain it."},
	}
	checkRecoveryWithNativeClasses(t, toolTurnWindowRouterFromConfig(t, doc+input), messages[:5])
	for _, tc := range []struct{ session, policy, header, first string }{
		{"legacy", ordinary, "", "worker"},
		{"quoted repetition", doc, "", "worker"},
		{"correction", doc, "recovery", "premium"},
		{"explicit", doc, "main", "worker"},
	} {
		r := toolTurnWindowRouterFromConfig(t, tc.policy+input)
		for i, want := range []string{tc.first, "worker"} {
			body := mustToolLoopJSON(t, map[string]any{"model": "vllm-sr/auto", "messages": messages[:5+2*i]})
			req, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.OpenAIChatV1, body)
			if err != nil {
				t.Fatal(err)
			}
			header := tc.header
			if i != 0 {
				header = ""
			}
			_, model, trace, err := r.ReplayToolTurnWithClass(req.Model, tc.session, strconv.Itoa(i), &req, header)
			if err != nil || model != want || trace == nil || trace.RequestClassHeader != header || trace.Action != "evaluate" {
				t.Fatalf("%s step %d: model=%s trace=%+v err=%v", tc.session, i, model, trace, err)
			}
		}
	}
}

func checkRecoveryWithNativeClasses(t *testing.T, r *OpenAIRouter, messages []map[string]any) {
	t.Helper()
	body := mustToolLoopJSON(t, map[string]any{"model": "vllm-sr/auto", "messages": messages})
	req, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.OpenAIChatV1, body)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		headers map[string]string
		source  string
		want    string
	}{
		{map[string]string{"session-id": "session"}, "", "main"},
		{map[string]string{"session-id": "session"}, codexThreadSourceTitle, "auxiliary"},
		{map[string]string{"x-claude-code-session-id": "session", "x-claude-code-request-class": "main"}, "", "main"},
	} {
		ctx := &RequestContext{Headers: tc.headers, SemanticRequest: &req}
		ctx.AgentTurn.ThreadSource = tc.source
		r.resolveEntrypointForRequest(req.Model, ctx)
		r.captureRequestClass(ctx)
		if got := agentFacts(ctx, r.Config.RouterLearning.Protection).RequestClass; got != tc.want {
			t.Errorf("request class = %q, want %q", got, tc.want)
		}
	}
}

func TestReplayArgumentSweepBoundedHandback(t *testing.T) {
	doc := strings.Replace(toolTurnWindowConfig(1, "progress"), "repeated_tool_result", "tool_argument_sweep", 1)
	r := toolTurnWindowRouterFromConfig(t, strings.Replace(doc, "gte: 1", "gte: 3", 1))
	messages := []map[string]any{{"role": "user", "content": "check availability"}}
	for i, want := range []string{
		"evaluate", "evaluate", "evaluate", "open", "hold", "evaluate", "evaluate",
		"evaluate", "evaluate", "evaluate", "open", "evaluate",
	} {
		id := strconv.Itoa(i)
		result := "pending"
		if i >= 7 {
			result = "processing"
		}
		if i == 11 {
			result = "ready"
		}
		call := map[string]any{"id": id, "type": "function", "function": map[string]any{
			"name": "lookup", "arguments": `{"category":"books","range":` + id + `}`,
		}}
		messages = append(messages,
			map[string]any{"role": "assistant", "tool_calls": []any{call}},
			map[string]any{"role": "tool", "tool_call_id": id, "content": result})
		body := mustToolLoopJSON(t, map[string]any{"model": "vllm-sr/auto", "messages": messages})
		req, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.OpenAIChatV1, body)
		if err != nil {
			t.Fatal(err)
		}
		_, model, d, err := r.ReplayToolTurn(req.Model, "sweep", id, &req)
		if err != nil || d == nil || d.Action != want || (model == "premium") != (want != "evaluate") {
			t.Fatalf("step %d: model=%s trace=%+v err=%v", i, model, d, err)
		}
		if i == 5 && d.Suppressed["conversation:repeated_reads"] != "same_run" {
			t.Fatalf("run rearmed after the bound: %+v", d)
		}
		if i == 11 && d.Exit != "changed_feedback" {
			t.Fatalf("fresh feedback failed to release: %+v", d)
		}
	}
}

func TestReplayArgumentSweepOverlappingHistoryWithoutHold(t *testing.T) {
	doc := strings.Replace(toolTurnWindowConfig(1, "progress"), "repeated_tool_result", "tool_argument_sweep", 1)
	doc = strings.Replace(doc, "gte: 1", "gte: 2\n            lte: 2", 1)
	doc = strings.Replace(doc, "        tool_turn_hold:\n          steps: 1\n          exit: progress\n", "", 1)
	r := toolTurnWindowRouterFromConfig(t, doc)
	run := func(session, user string, first int, want string) {
		t.Helper()
		messages := []map[string]any{{"role": "user", "content": user}}
		for i := first; i < first+3; i++ {
			id := strconv.Itoa(i)
			call := map[string]any{"id": id, "type": "function", "function": map[string]any{
				"name": "query", "arguments": `{"q":"docs","offset":` + id + `}`,
			}}
			messages = append(messages,
				map[string]any{"role": "assistant", "tool_calls": []any{call}},
				map[string]any{"role": "tool", "tool_call_id": id, "content": "unchanged"})
		}
		body := mustToolLoopJSON(t, map[string]any{"model": "vllm-sr/auto", "messages": messages})
		req, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.OpenAIChatV1, body)
		if err != nil {
			t.Fatal(err)
		}
		_, model, d, err := r.ReplayToolTurn(req.Model, session, user+strconv.Itoa(first), &req)
		if err != nil || d != nil || model != want {
			t.Fatalf("%s at %d: model=%s trace=%+v err=%v", session, first, model, d, err)
		}
	}
	run("one", "scan", 0, "premium")
	run("one", "scan", 1, "worker")
	run("one", "scan", 2, "worker")
	run("two", "scan", 2, "premium")
	run("one", "new instruction", 3, "premium")
	run("one", "new instruction", 9, "premium")
}

func TestReplayResumedToolRepeatAndBoundedHandback(t *testing.T) {
	cfg := strings.Replace(toolTurnWindowConfig(1, "repair"), "repeated_tool_result", "resumed_tool_repeat", 1)
	r := toolTurnWindowRouterFromConfig(t, strings.Replace(cfg, "gte: 1", "gte: 2", 1))
	user := map[string]any{"role": "user", "content": "check the resource"}
	messages := []map[string]any{user}
	for i, tc := range []struct {
		interrupt             bool
		result, model, action string
	}{
		{false, "pending", "worker", "evaluate"},
		{true, "pending", "worker", "evaluate"},
		{true, "pending", "premium", "open"},
		{false, "new information", "premium", "hold"},
		{false, "more information", "worker", "evaluate"},
		{true, "unrelated", "worker", "evaluate"},
	} {
		if tc.interrupt {
			messages = append(messages, map[string]any{"role": "user", "content": "additional context " + strconv.Itoa(i)})
		}
		id := strconv.Itoa(i)
		call := map[string]any{"id": id, "type": "function", "function": map[string]any{"name": "lookup", "arguments": `{"id":5}`}}
		messages = append(messages,
			map[string]any{"role": "assistant", "tool_calls": []any{call}},
			map[string]any{"role": "tool", "tool_call_id": id, "content": tc.result},
		)
		body := mustToolLoopJSON(t, map[string]any{"model": "vllm-sr/auto", "messages": messages})
		req, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.OpenAIChatV1, body)
		if err != nil {
			t.Fatal(err)
		}
		_, model, d, err := r.ReplayToolTurn(req.Model, "interrupted", id, &req)
		if err != nil || model != tc.model || d == nil || d.Action != tc.action || !d.Committed {
			t.Fatalf("step %d: model=%s trace=%+v err=%v", i, model, d, err)
		}
	}
}

func TestReplayToolTurnIsolatesPolicyHistories(t *testing.T) {
	progress := toolTurnWindowRouter(t, 2, "progress")
	repair := toolTurnWindowRouter(t, 1, "repair")
	steps := []claudeCodeStep{readPassed, readPassed, editApplied, readPassed}
	for i := range steps {
		body := mustToolLoopJSON(t, map[string]any{
			"model": "vllm-sr/auto", "max_tokens": 64, "messages": claudeCodeMessages(steps[:i+1]),
		})
		req, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.AnthropicMessagesV1, body)
		if err != nil {
			t.Fatal(err)
		}
		for _, tc := range []struct {
			name    string
			router  *OpenAIRouter
			models  []string
			actions []string
		}{
			{"progress", progress, []string{"worker", "premium", "worker", "worker"}, []string{"evaluate", "open", "evaluate", "evaluate"}},
			{"repair", repair, []string{"worker", "premium", "premium", "worker"}, []string{"evaluate", "open", "hold", "evaluate"}},
		} {
			_, model, d, err := tc.router.ReplayToolTurn(req.Model, tc.name, tc.name+strconv.Itoa(i), &req)
			if err != nil || d == nil || !d.Committed || d.Sequence != i+1 || model != tc.models[i] || d.Action != tc.actions[i] {
				t.Fatalf("%s turn %d: model=%s state=%+v err=%v", tc.name, i+1, model, d, err)
			}
			if tc.name == "progress" && i == 2 && d.Exit != "changed_feedback" {
				t.Fatalf("early release was lost: %+v", d)
			}
		}
	}
}
