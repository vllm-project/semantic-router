package extproc

import (
	"encoding/json"
	"fmt"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// cloneSemanticRequestForReplay detaches every mutable field before a request is
// retained for a later provider attempt.
func cloneSemanticRequestForReplay(request *llmprotocol.Request) (*llmprotocol.Request, error) {
	if request == nil {
		return nil, fmt.Errorf("semantic request is unavailable")
	}
	return request.Clone(), nil
}

func cloneSemanticResponseForCommit(response *llmprotocol.Response) (*llmprotocol.Response, error) {
	if response == nil {
		return nil, fmt.Errorf("semantic response is unavailable")
	}
	encoded, err := json.Marshal(response)
	if err != nil {
		return nil, fmt.Errorf("clone semantic response: %w", err)
	}
	var cloned llmprotocol.Response
	if err := json.Unmarshal(encoded, &cloned); err != nil {
		return nil, fmt.Errorf("clone semantic response: %w", err)
	}
	return &cloned, nil
}
