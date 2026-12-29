package extproc

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

// The sessions in harnessRecordingsDir were recorded from official installs of
// Claude Code, Codex CLI, OpenCode, OpenClaw, Antigravity, DeepSeek Harness and
// Pi, with every request labelled with what the Router must read from it.
// These tests replay them in process; the e2e case agent-harness-recordings
// replays its identical copies through Envoy.
const harnessRecordingsDir = "testdata/harness_sessions"

// recordedWireFormats are the APIs a recording's path can name.
var recordedWireFormats = map[string]llmprotocol.WireFormat{
	"/v1/chat/completions": llmprotocol.OpenAIChatV1,
	"/v1/messages":         llmprotocol.AnthropicMessagesV1,
	"/v1/responses":        llmprotocol.OpenAIResponsesV1,
}

// harnessRecording is one recorded session, named by its file.
type harnessRecording struct {
	name     string
	Client   string                `json:"client"`
	Version  string                `json:"version"`
	Path     string                `json:"path"`
	Requests []recordedHarnessCall `json:"requests"`
}

// recordedHarnessCall is a request as the harness sent it and what the Router
// must read from it: its harness, role and class, its newest turn's kind,
// labels shared by the requests that share a session or an agent, and whether
// protection holds it (tool_loop, harness_turn or compaction).
type recordedHarnessCall struct {
	Headers map[string]string `json:"headers"`
	Body    json.RawMessage   `json:"body"`
	Expect  struct {
		Harness      string `json:"harness"`
		Role         string `json:"role"`
		RequestClass string `json:"request_class"`
		TurnKind     string `json:"turn_kind"`
		Session      string `json:"session"`
		Agent        string `json:"agent"`
		Hold         string `json:"hold"`
	} `json:"expect"`
}

func loadHarnessRecordings(t *testing.T) []harnessRecording {
	t.Helper()
	paths, err := filepath.Glob(filepath.Join(harnessRecordingsDir, "*.json"))
	require.NoError(t, err)
	require.NotEmpty(t, paths, "no recorded harness sessions")
	recordings := make([]harnessRecording, 0, len(paths))
	for _, path := range paths {
		raw, err := os.ReadFile(path)
		require.NoError(t, err)
		decoder := json.NewDecoder(bytes.NewReader(raw))
		decoder.DisallowUnknownFields()
		var recording harnessRecording
		require.NoError(t, decoder.Decode(&recording), path)
		require.Contains(t, recordedWireFormats, recording.endpoint(), path)
		recording.name = strings.TrimSuffix(filepath.Base(path), ".json")
		recordings = append(recordings, recording)
	}
	return recordings
}

// endpoint is the recording's path without its query, such as Claude Code's
// ?beta=true.
func (recording harnessRecording) endpoint() string {
	endpoint, _, _ := strings.Cut(recording.Path, "?")
	return endpoint
}

func (call recordedHarnessCall) context(t *testing.T, format llmprotocol.WireFormat) *RequestContext {
	t.Helper()
	request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(format, call.Body)
	require.NoError(t, err)
	values := make(map[string]string, len(call.Headers))
	for name, value := range call.Headers {
		values[strings.ToLower(name)] = value
	}
	return &RequestContext{TraceContext: context.Background(), Headers: values, SemanticRequest: &request}
}

// requireSameIdentity checks that requests with one label share one id, that
// different labels never share one, and that a request without a label has
// none.
func requireSameIdentity(t *testing.T, seen map[string]string, label, id, at string) {
	t.Helper()
	if label == "" {
		require.Empty(t, id, at)
		return
	}
	require.NotEmpty(t, id, at)
	if known, ok := seen[label]; ok {
		require.Equal(t, known, id, at)
		return
	}
	for other, otherID := range seen {
		require.NotEqual(t, otherID, id, "%s: %s has %s's id", at, label, other)
	}
	seen[label] = id
}

// Every recorded request is named by its harness, with its role, its class
// and its newest turn's kind, and keyed on the session and agent its harness
// names.
func TestRecordedHarnessSessionsAreRecognized(t *testing.T) {
	for _, recording := range loadHarnessRecordings(t) {
		t.Run(recording.name, func(t *testing.T) {
			sessions, agents := map[string]string{}, map[string]string{}
			format := recordedWireFormats[recording.endpoint()]
			for index, call := range recording.Requests {
				at, want, ctx := fmt.Sprintf("request %d", index), call.Expect, call.context(t, format)
				require.Equal(t, want.Harness, requestHarness(ctx), at)
				facts := agentFacts(ctx, config.RouterLearningProtectionConfig{})
				require.Equal(t, want.Role, facts.Role, at)
				require.Equal(t, want.RequestClass, facts.RequestClass, at)
				if want.TurnKind != "" {
					require.Equal(t, want.TurnKind, ctx.turnKind(), at)
				}
				session, _ := namedSession(ctx, config.RouterLearningProtectionConfig{})
				requireSameIdentity(t, sessions, want.Session, session, at+" session")
				agent, _ := protectionAgentID(ctx, config.RouterLearningProtectionConfig{})
				requireSameIdentity(t, agents, want.Agent, agent, at+" agent")
			}
		})
	}
}

// harnessHoldReasons are the protection reasons of the holds a recording
// labels.
var harnessHoldReasons = map[string]string{
	"tool_loop":    toolTurnHoldReason,
	"harness_turn": harnessTurnHoldReason,
	"compaction":   compactionContinuationReason,
}

// Routed in order under scope conversation with tool turns held, a recorded
// session holds its tool turns, the turns its harness wrote and the first
// request after a compaction on its instruction's step, and decides every
// other request.
func TestRecordedHarnessSessionsHoldTheirSteps(t *testing.T) {
	requireHoldsOfRecordings(t, func(*testing.T, *OpenAIRouter, *RequestContext) {})
}

// The tools between a session's requests may run for hours.
func TestRecordedHarnessSessionsHoldTheirStepsAfterLongTools(t *testing.T) {
	requireHoldsOfRecordings(t, func(t *testing.T, router *OpenAIRouter, ctx *RequestContext) {
		router.recordLoopCalls(ctx, replyWithACall("call_1"))
		hoursLater(t, ctx)
	})
}

// requireHoldsOfRecordings routes each recorded session, with after what comes
// between a request and the next.
func requireHoldsOfRecordings(t *testing.T, after func(t *testing.T, router *OpenAIRouter, ctx *RequestContext)) {
	t.Helper()
	for _, recording := range loadHarnessRecordings(t) {
		t.Run(recording.name, func(t *testing.T) {
			starts := slices.Repeat([]string{"start"}, 4*len(recording.Requests))
			router, _ := compactionRouter(t, starts...)
			format := recordedWireFormats[recording.endpoint()]
			for index, call := range recording.Requests {
				ctx := call.context(t, format)
				_, _, _, _, err := router.performDecisionEvaluation("vllm-sr/auto", extractSignalConversationHistory(ctx.SemanticRequest), ctx)
				require.NoError(t, err)
				require.NoError(t, commitAgenticSessionDecision(ctx))
				after(t, router, ctx)
				policy, _ := ctx.VSRLearningPolicies.Policy(routerLearningMethodProtection)
				at := fmt.Sprintf("request %d (reason %q)", index, policy.Reason)
				if want, held := harnessHoldReasons[call.Expect.Hold]; held {
					require.Equal(t, want, policy.Reason, at)
					continue
				}
				for _, reason := range harnessHoldReasons {
					require.NotEqual(t, reason, policy.Reason, at)
				}
			}
		})
	}
}
