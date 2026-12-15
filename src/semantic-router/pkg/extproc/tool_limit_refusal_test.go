package extproc

import (
	"context"
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// A request that declares more tools than the Router accepts is refused
// before routing, and the client reads the count and the limit.
func TestATooManyToolsRefusalNamesTheCountAndTheLimit(t *testing.T) {
	limit := llmprotocol.DefaultPolicy().Limits.Tools
	for _, path := range []string{"/v1/chat/completions", "/v1/messages"} {
		t.Run(path, func(t *testing.T) {
			tools := make([]string, 0, limit+1)
			for index := range limit + 1 {
				if path == "/v1/messages" {
					tools = append(tools, fmt.Sprintf(`{"name":"tool_%d","input_schema":{"type":"object"}}`, index))
				} else {
					tools = append(tools, fmt.Sprintf(`{"type":"function","function":{"name":"tool_%d","parameters":{"type":"object"}}}`, index))
				}
			}
			record := runClientErrorCase(t, context.Background(), path,
				`{"model":"vllm-sr/auto","max_tokens":16,"messages":[{"role":"user","content":"hi"}],"tools":[`+strings.Join(tools, ",")+`]}`, nil)
			require.Nil(t, record.Upstream)
			require.Equal(t, http.StatusBadRequest, record.Response.Status)
			require.Contains(t, string(record.Response.Body),
				fmt.Sprintf("tool limit exceeded: the request declares %d tools, and the Router accepts at most %d", limit+1, limit))
		})
	}
}
