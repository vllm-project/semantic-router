package extproc

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// Without top-level instructions, leading developer and system items are input
// only: the stored response must not repeat them as its instructions.
func TestSnapshotResponseObjectRequestLeadingInputInstructions(t *testing.T) {
	for _, role := range []llmprotocol.Role{llmprotocol.RoleDeveloper, llmprotocol.RoleSystem} {
		for name, field := range map[string]string{"omitted": "", "null": `"instructions":null,`} {
			t.Run(string(role)+"_"+name, func(t *testing.T) {
				source := []byte(`{` + field + `"input":[{"role":"` + string(role) + `","content":"Be brief."},{"role":"user","content":"Hello"}]}`)
				request := llmprotocol.Request{Instructions: []llmprotocol.InstructionBlock{{
					Role:    role,
					Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Be brief."}},
				}}}

				items, instructions, hasTopLevel := snapshotResponseObjectRequest(source, request, true)

				require.Empty(t, instructions)
				require.False(t, hasTopLevel)
				require.Len(t, items, 2)
				require.Equal(t, string(role), items[0].Role)
				require.Equal(t, "user", items[1].Role)
			})
		}
	}
}
