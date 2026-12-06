package extproc

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestCloneSemanticRequestForReplayPreservesAbsentRawFields(t *testing.T) {
	request := testNeutralRequest("model-primary", "hello")
	request.Tools = []llmprotocol.Tool{{Name: "lookup"}}

	cloned, err := cloneSemanticRequestForReplay(request)
	require.NoError(t, err)
	require.Nil(t, cloned.OutputFormat.Schema)
	require.Nil(t, cloned.ChatTemplateKwargs)
	require.Nil(t, cloned.ContextManagement)
	require.Nil(t, cloned.Tools[0].InputSchema)
	require.Nil(t, cloned.ToolNameOrigins)
}

func TestCloneSemanticRequestForReplayDetachesToolNameOrigins(t *testing.T) {
	request := testNeutralRequest("model-primary", "hello")
	const flat = "mcp__echo__echo"
	require.NoError(t, llmprotocol.ClaimToolName(request, flat, "mcp__echo", "echo"))

	cloned, err := cloneSemanticRequestForReplay(request)
	require.NoError(t, err)
	namespace, name := cloned.ToolNameOrigins.Origin(flat)
	require.Equal(t, "mcp__echo", namespace)
	require.Equal(t, "echo", name)

	delete(cloned.ToolNameOrigins, flat)
	require.Contains(t, request.ToolNameOrigins, flat)
}
