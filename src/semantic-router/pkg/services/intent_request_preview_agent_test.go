package services

import (
	"errors"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func TestPreviewAgentReachesTheAgentSignalFacts(t *testing.T) {
	for name, req := range map[string]IntentRequest{
		"text": {Text: "Name this session in five words.", PreviewContext: &PreviewContext{
			Agent: &PreviewAgent{Harness: config.AgentHarnessOpenCode, Role: config.AgentRoleMain, RequestClass: config.AgentRequestClassAuxiliary},
		}},
		"messages": {
			Messages: []IntentMessage{{Role: "user", Content: mustMessageContent(t, "Summarize the session so far.")}},
			PreviewContext: &PreviewContext{
				SessionID: "s1",
				Agent: &PreviewAgent{
					Harness: config.AgentHarnessClaudeCode, Role: config.AgentRoleSubagent, Type: "Explore",
					RequestClass: config.AgentRequestClassCompaction,
				},
			},
		},
	} {
		t.Run(name, func(t *testing.T) {
			input, err := req.resolveSignalInputWith(nil)
			require.NoError(t, err)
			want := req.PreviewContext.Agent
			assert.Equal(t, classification.AgentFacts{
				Harness: want.Harness, Role: want.Role, Type: want.Type,
				RequestClass: want.RequestClass,
			}, input.requestFacts.Agent)
		})
	}
}

func TestPreviewWithoutAnAgentHasNoAgentFacts(t *testing.T) {
	input, err := IntentRequest{Text: "hello", PreviewContext: &PreviewContext{SessionID: "s1"}}.resolveSignalInputWith(nil)
	require.NoError(t, err)
	assert.Equal(t, classification.AgentFacts{}, input.requestFacts.Agent)
}

func TestPreviewAgentRefusesWhatTheAgentSignalCannotName(t *testing.T) {
	for name, agent := range map[string]PreviewAgent{
		"harness":       {Harness: "notepad"},
		"role":          {Role: "lead"},
		"request class": {RequestClass: "title"},
		"long type":     {Type: strings.Repeat("x", maxPreviewAgentBytes+1)},
		"padded type":   {Type: " Explore"},
		"type newline":  {Type: "Explore\nx"},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := IntentRequest{Text: "hello", PreviewContext: &PreviewContext{Agent: &agent}}.resolveSignalInputWith(nil)
			require.Error(t, err)
			assert.True(t, errors.Is(err, ErrInvalidRequestFacts), err)
		})
	}
}
