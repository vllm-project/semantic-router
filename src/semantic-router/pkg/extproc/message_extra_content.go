package extproc

import (
	"slices"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// projectMessageExtraContent leaves out the extra_content of each assistant
// message unless model is a Gemini model, which signs its text answers there.
// Unlike a tool call, a message has no id by which the Router could remember
// the model that wrote it. Gemini recommends sending this signature back but
// does not require it, so one the client dropped is not restored.
func (r *OpenAIRouter) projectMessageExtraContent(
	request llmprotocol.Request,
	model string,
	target llmprotocol.WireFormat,
) (llmprotocol.Request, llmprotocol.Diagnostics) {
	hasExtraContent := func(message llmprotocol.Message) bool { return len(message.ExtraContent) > 0 }
	if !slices.ContainsFunc(request.Messages, hasExtraContent) {
		return request, nil
	}
	if target == llmprotocol.OpenAIChatV1 && r != nil && r.Config != nil && r.Config.ModelConfig[model].ThoughtSignatures {
		return request, nil
	}
	request.Messages = slices.Clone(request.Messages)
	for index := range request.Messages {
		request.Messages[index].ExtraContent = nil
	}
	request.Generation++ // The source envelope still carries the client's messages.
	return request, llmprotocol.Diagnostics{{
		Source: request.Trusted.SourceFormat, Target: target, Field: "messages.extra_content",
		Action: llmprotocol.DiagnosticDropped, Reason: "only Gemini receives the extra_content of a message",
	}}
}
