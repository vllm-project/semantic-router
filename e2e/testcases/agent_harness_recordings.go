package testcases

import (
	"bytes"
	"context"
	"embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"path"
	"slices"
	"sort"
	"strings"
	"time"

	"k8s.io/client-go/kubernetes"

	"github.com/vllm-project/semantic-router/e2e/pkg/fixtures"
	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

// Sessions recorded from official installs of agent harnesses, one per
// harness and version. Each request carries what the Router must read from
// it; see testdata/agent_clients/sessions/README.md.
//
//go:embed testdata/agent_clients/sessions/*.json
var agentHarnessRecordingFiles embed.FS

type agentHarnessRecording struct {
	Name     string             `json:"-"`
	Client   string             `json:"client"`
	Version  string             `json:"version"`
	Path     string             `json:"path"`
	Requests []agentHarnessCall `json:"requests"`
}

type agentHarnessCall struct {
	Headers map[string]string  `json:"headers"`
	Body    json.RawMessage    `json:"body"`
	Expect  agentHarnessExpect `json:"expect"`
}

// agentHarnessExpect is what the Router reads from a recorded request: its
// harness, role and request class, its newest turn's kind (empty for a
// housekeeping call), labels its session and agent share with the other
// requests of the recording, and the hold that keeps it on its instruction's
// step: tool_loop, harness_turn, compaction, or none.
type agentHarnessExpect struct {
	Harness      string `json:"harness"`
	Role         string `json:"role"`
	RequestClass string `json:"request_class"`
	TurnKind     string `json:"turn_kind"`
	Session      string `json:"session"`
	Agent        string `json:"agent"`
	Hold         string `json:"hold"`
}

// agentHarnessLadderMoves is the ladder move a held request reports.
var agentHarnessLadderMoves = map[string]string{"tool_loop": "hold", "harness_turn": "hold", "compaction": "keep"}

// agentHarnessEndpoints are the APIs a recording can replay through, without
// a query such as Claude Code's ?beta=true.
var agentHarnessEndpoints = []string{"/v1/chat/completions", "/v1/messages", "/v1/responses"}

func init() {
	pkgtestcases.Register("agent-harness-recordings", pkgtestcases.TestCase{
		Description: "Sessions recorded from official installs of Claude Code, Codex CLI, OpenCode, OpenClaw, Antigravity, DeepSeek Harness, Pi and Copilot CLI are routed by harness, subagent and housekeeping class, name each turn's kind, and hold their tool turns, the turns their harness wrote and the first request after a compaction on the instruction's step",
		Tags:        []string{"agents", "session", "learning", "harness", "functional"},
		Fn:          testAgentHarnessRecordings,
	})
}

func testAgentHarnessRecordings(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	session, err := fixtures.OpenServiceSession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer session.Close()
	results, err := runAgentHarnessRecordings(ctx, session.BaseURL(), session.HTTPClient(time.Minute))
	if opts.SetDetails != nil {
		opts.SetDetails(map[string]interface{}{"recordings": results})
	}
	return err
}

func loadAgentHarnessRecordings() ([]agentHarnessRecording, error) {
	names, err := fs.Glob(agentHarnessRecordingFiles, "testdata/agent_clients/sessions/*.json")
	if err != nil {
		return nil, err
	}
	sort.Strings(names)
	recordings := make([]agentHarnessRecording, 0, len(names))
	for _, name := range names {
		data, err := agentHarnessRecordingFiles.ReadFile(name)
		if err != nil {
			return nil, err
		}
		decoder := json.NewDecoder(bytes.NewReader(data))
		decoder.DisallowUnknownFields()
		var recording agentHarnessRecording
		if err := decoder.Decode(&recording); err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		recording.Name = strings.TrimSuffix(path.Base(name), ".json")
		endpoint, _, _ := strings.Cut(recording.Path, "?")
		if recording.Client == "" || recording.Version == "" || !slices.Contains(agentHarnessEndpoints, endpoint) || len(recording.Requests) == 0 {
			return nil, fmt.Errorf("%s: want a client, a version, a Chat Completions, Messages or Responses path and requests", name)
		}
		recordings = append(recordings, recording)
	}
	if len(recordings) == 0 {
		return nil, errors.New("no recorded agent harness sessions")
	}
	return recordings, nil
}

// runAgentHarnessRecordings replays every recording in order against a
// gateway at baseURL and checks each response. The ids each recording names
// get a prefix of this run, so a rerun starts sessions of its own.
func runAgentHarnessRecordings(ctx context.Context, baseURL string, client *http.Client) (map[string]string, error) {
	recordings, err := loadAgentHarnessRecordings()
	if err != nil {
		return nil, err
	}
	run := fmt.Sprintf("%08x", time.Now().UnixNano()&0xffffffff)
	results := make(map[string]string, len(recordings))
	var failures []error
	for _, recording := range recordings {
		if err := replayAgentHarnessRecording(ctx, baseURL, client, recording, run); err != nil {
			results[recording.Name] = "failed"
			failures = append(failures, fmt.Errorf("%s: %w", recording.Name, err))
			continue
		}
		results[recording.Name] = fmt.Sprintf("passed %d requests", len(recording.Requests))
	}
	return results, errors.Join(failures...)
}

func replayAgentHarnessRecording(ctx context.Context, baseURL string, client *http.Client, recording agentHarnessRecording, run string) error {
	for index, call := range recording.Requests {
		body, err := agentHarnessReplayBody(call.Body, run)
		if err != nil {
			return fmt.Errorf("request %d: %w", index, err)
		}
		request, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimSuffix(baseURL, "/")+recording.Path, bytes.NewReader(body))
		if err != nil {
			return err
		}
		request.Header.Set("Content-Type", "application/json")
		for name, value := range call.Headers {
			request.Header.Set(name, agentHarnessRunScoped(value, run))
		}
		response, err := client.Do(request)
		if err != nil {
			return fmt.Errorf("request %d: %w", index, err)
		}
		answer, _ := io.ReadAll(io.LimitReader(response.Body, 4096))
		_ = response.Body.Close()
		if response.StatusCode != http.StatusOK {
			return fmt.Errorf("request %d: HTTP %d: %s", index, response.StatusCode, truncateString(string(answer), 300))
		}
		if err := checkAgentHarnessResponse(call.Expect, response.Header); err != nil {
			return fmt.Errorf("request %d: %w (trace: %s)", index, err, truncateString(response.Header.Get("x-vsr-trace"), 300))
		}
	}
	return nil
}

// agentHarnessDecision is the decision of the agent-harnesses profile a
// request with these facts gets: its harness's housekeeping decision for a
// title or compaction, its subagent decision for a subagent's call, and its
// harness's decision for any other call.
func agentHarnessDecision(expect agentHarnessExpect) string {
	switch {
	case expect.RequestClass == "compaction" || expect.RequestClass == "auxiliary":
		return expect.Harness + "-housekeeping"
	case expect.Role == "subagent":
		return expect.Harness + "-subagent"
	}
	return expect.Harness + "-call"
}

func checkAgentHarnessResponse(expect agentHarnessExpect, header http.Header) error {
	if decision, want := header.Get("x-vsr-selected-decision"), agentHarnessDecision(expect); decision != want {
		return fmt.Errorf("decision %q, want %q", decision, want)
	}
	if kind := header.Get("x-vsr-turn-kind"); expect.TurnKind != "" && kind != expect.TurnKind {
		return fmt.Errorf("turn kind %q, want %q", kind, expect.TurnKind)
	}
	if want, held := agentHarnessLadderMoves[expect.Hold]; held {
		if move := header.Get("x-vsr-ladder-move"); move != want {
			return fmt.Errorf("ladder move %q, want %q for a %s hold", move, want, expect.Hold)
		}
	}
	return nil
}

// agentHarnessReplayBody is a recorded body sent buffered, with the run's
// ids.
func agentHarnessReplayBody(raw json.RawMessage, run string) ([]byte, error) {
	var body map[string]any
	if err := json.Unmarshal([]byte(agentHarnessRunScoped(string(raw), run)), &body); err != nil {
		return nil, err
	}
	body["stream"] = false
	delete(body, "stream_options")
	return json.Marshal(body)
}

// agentHarnessRunScoped gives the ids a recording names, its fixed
// placeholders, the run's prefix.
func agentHarnessRunScoped(text, run string) string {
	return strings.NewReplacer(
		"00000000-0000-4000-8000-", run+"-0000-4000-8000-",
		"ses_fixture", "ses_"+run+"x",
		"openclaw-00000000", "openclaw-"+run,
	).Replace(text)
}
