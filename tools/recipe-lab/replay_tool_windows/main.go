// Command replay_tool_windows runs a restricted set of local tool policies on
// identical serial development prefixes. The first JSON line contains the
// isolated routing configurations. Subsequent lines are full request bodies
// with an opaque session index and sequence. No provider receives a request.
package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"os"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/extproc"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

type header struct {
	Public  string
	Configs []json.RawMessage
}

type prefix struct {
	Session            int
	Sequence           int
	Protocol           string
	Request            json.RawMessage
	RequestClassHeader string `json:"request_class_header"`
}

type route struct {
	Batch        string `json:"batch,omitempty"`
	Turn         int    `json:"turn,omitempty"`
	Limit        int    `json:"limit,omitempty"`
	Decision     string `json:"decision"`
	Model        string `json:"model"`
	Action       string `json:"action"`
	Step         int    `json:"step,omitempty"`
	Exit         string `json:"exit,omitempty"`
	RetryPending bool   `json:"retry_pending,omitempty"`
}

type policy struct {
	router *extproc.OpenAIRouter
	window bool
	// A candidate can introduce the first hold. A windowless parent numbers
	// all calls together, but the Router commits them per scoped session.
	sequences map[string]int
}

func newPolicy(raw json.RawMessage, public string) (policy, error) {
	cfg, err := config.ParseYAMLBytes(raw)
	if err != nil {
		return policy{}, err
	}
	c, err := classification.NewClassifier(cfg)
	if err != nil {
		return policy{}, err
	}
	recipe, ok := cfg.RecipeForRoutingModel(public)
	if !ok || recipe == nil {
		return policy{}, fmt.Errorf("missing replay entrypoint")
	}
	p := policy{router: &extproc.OpenAIRouter{Config: cfg, Classifier: c}}
	for _, decision := range recipe.Profile.Decisions {
		p.window = p.window || decision.ToolTurnHold != nil
	}
	return p, nil
}

func (p policy) evaluate(public string, index int, row prefix, request llmprotocol.Request) (route, error) {
	session := fmt.Sprintf("offline-%d-%d", index, row.Session)
	id := fmt.Sprintf("%s-%d", session, row.Sequence)
	decision, model, d, err := p.router.ReplayToolTurnWithClass(public, session, id, &request, row.RequestClassHeader)
	if err != nil {
		return route{}, err
	}
	out := route{Decision: decision, Model: model, Action: "evaluate"}
	expected := row.Sequence
	if d != nil && p.sequences != nil {
		p.sequences[d.Session]++
		expected = p.sequences[d.Session]
	}
	if p.window != (d != nil) || d != nil && (!d.Committed || d.Sequence != expected) {
		return route{}, fmt.Errorf("missing or non-contiguous dispatch")
	}
	if d != nil {
		out.Action, out.Step, out.Exit = d.Action, d.Step, d.Exit
		out.Batch, out.Turn, out.Limit = d.Batch, d.Turn, d.Limit
		out.RetryPending = d.RetryPending
	}
	return out, nil
}

func run(output *json.Encoder) error {
	sc := bufio.NewScanner(os.Stdin)
	sc.Buffer(make([]byte, 64<<10), 32<<20)
	var h header
	if !sc.Scan() || json.Unmarshal(sc.Bytes(), &h) != nil || len(h.Configs) == 0 || h.Public == "" {
		return fmt.Errorf("invalid replay header")
	}
	policies := make([]policy, len(h.Configs))
	for i, raw := range h.Configs {
		p, err := newPolicy(raw, h.Public)
		if err != nil {
			return fmt.Errorf("config %d: %w", i, err)
		}
		if i > 0 && !policies[0].window && p.window {
			p.sequences = make(map[string]int)
		}
		policies[i] = p
	}
	// All candidates inherit the parent's ingress policy. Decode each prefix once.
	engine, err := policies[0].router.ToolReplayCodec()
	if err != nil {
		return err
	}
	for n := 1; sc.Scan(); n++ {
		var row prefix
		if json.Unmarshal(sc.Bytes(), &row) != nil {
			return fmt.Errorf("invalid prefix %d", n)
		}
		format := llmprotocol.OpenAIChatV1
		switch row.Protocol {
		case "anthropic":
			format = llmprotocol.AnthropicMessagesV1
		case "openai":
		default:
			return fmt.Errorf("unsupported protocol on prefix %d", n)
		}
		request, _, _, err := engine.DecodeRequestForMutation(format, row.Request)
		if err != nil || llmprotocol.RefuseUnansweredToolCalls(request) != nil {
			return fmt.Errorf("invalid request on prefix %d", n)
		}
		results := make([]route, len(policies))
		for i, p := range policies {
			result, err := p.evaluate(h.Public, i, row, request)
			if err != nil {
				return fmt.Errorf("prefix %d policy %d: %w", n, i, err)
			}
			results[i] = result
		}
		progress := classification.RequestToolEvidence(&request)().Progress()
		if err := output.Encode(map[string]any{
			"routes":              results,
			"repeated":            progress.RepeatedToolResults > 0 || progress.ResumedToolRepeats > 0,
			"tool_argument_sweep": progress.ToolArgumentSweep,
		}); err != nil {
			return err
		}
	}
	return sc.Err()
}

func main() {
	path := flag.String("output", "", "new JSONL result file")
	flag.Parse()
	f, err := os.OpenFile(*path, os.O_CREATE|os.O_WRONLY|os.O_EXCL, 0o600)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	err = run(json.NewEncoder(f))
	if closeErr := f.Close(); err == nil {
		err = closeErr
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
