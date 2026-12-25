package recipe

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/require"
)

const agentProbeManifest = `schema_version: v1
name: agent-facts
routing_assets: {yaml: config.yaml, dsl: recipe.dsl}
coverage: {}
decisions:
  - id: titles
    expected_decision: titles
    agent: {harness: claude_code, request_class: auxiliary}
    variants:
      - id: inherited
        query: Write a title for this conversation.
      - id: replaced
        query: Summarize the conversation so far.
        agent: {harness: codex, request_class: compaction}
  - id: plain
    expected_decision: implement
    variants:
      - id: none
        query: Add a unit test.
`

func TestProbeAgentFactsReachPreviewContext(t *testing.T) {
	manifest, err := decodeProbes([]byte(agentProbeManifest))
	require.NoError(t, err)
	probes, _ := flattenProbes(manifest)
	require.Equal(t, &ProbeAgent{Harness: "claude_code", RequestClass: "auxiliary"}, probes[0].Agent)
	require.Equal(t, &ProbeAgent{Harness: "codex", RequestClass: "compaction"}, probes[1].Agent)
	require.Nil(t, probes[2].Agent)

	want := []string{
		`"preview_context":{"agent":{"harness":"claude_code","request_class":"auxiliary"}}`,
		`"preview_context":{"agent":{"harness":"codex","request_class":"compaction"}}`,
	}
	for index, probe := range probes {
		request, err := materializeEvalRequest(probe)
		require.NoError(t, err)
		encoded, err := json.Marshal(request)
		require.NoError(t, err)
		if index < len(want) {
			require.Contains(t, string(encoded), want[index])
		} else {
			require.NotContains(t, string(encoded), "preview_context")
		}
	}
}
