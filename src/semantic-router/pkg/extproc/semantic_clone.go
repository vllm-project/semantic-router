package extproc

import (
	"bytes"
	"encoding/json"
	"fmt"
	"maps"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// cloneSemanticRequestForReplay detaches every mutable field before a request is
// retained for a later provider attempt. JSON round-tripping deliberately uses
// the protocol-neutral type itself, so new exported fields are copied without a
// second hand-maintained clone implementation.
func cloneSemanticRequestForReplay(request *llmprotocol.Request) (*llmprotocol.Request, error) {
	if request == nil {
		return nil, fmt.Errorf("semantic request is unavailable")
	}
	encoded, err := json.Marshal(request)
	if err != nil {
		return nil, fmt.Errorf("clone semantic request: %w", err)
	}
	var cloned llmprotocol.Request
	if err := json.Unmarshal(encoded, &cloned); err != nil {
		return nil, fmt.Errorf("clone semantic request: %w", err)
	}
	// A nil json.RawMessage marshals as JSON null, then unmarshals as the
	// non-nil byte slice "null". Preserve absence explicitly: protocol
	// validation treats a present raw field as caller-provided data.
	if request.OutputFormat.Schema == nil {
		cloned.OutputFormat.Schema = nil
	}
	if request.ChatTemplateKwargs == nil {
		cloned.ChatTemplateKwargs = nil
	}
	if request.ContextManagement == nil {
		cloned.ContextManagement = nil
	}
	if request.Safeguards == nil {
		cloned.Safeguards = nil
	}
	// JSON drops ToolNameOrigins' unexported fields, so copy the map itself.
	cloned.ToolNameOrigins = maps.Clone(request.ToolNameOrigins)
	// Nor does it carry extra_content, which another candidate needs.
	for i, message := range request.Messages {
		cloned.Messages[i].ExtraContent = bytes.Clone(message.ExtraContent)
		for j, content := range message.Content {
			if content.ToolCall != nil {
				cloned.Messages[i].Content[j].ToolCall.ExtraContent = bytes.Clone(content.ToolCall.ExtraContent)
			}
		}
	}
	for i := range request.Tools {
		if request.Tools[i].InputSchema == nil {
			cloned.Tools[i].InputSchema = nil
		}
	}
	return &cloned, nil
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
