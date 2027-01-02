package extproc

import (
	"slices"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func isOpenRouterProfile(profile *config.ProviderProfile) bool {
	return profile != nil && strings.EqualFold(strings.TrimSpace(profile.Type), openRouterProviderType)
}

// A fallback has its own pool, independent of the primary's provider. Envoy
// may choose any member. A shadow names one concrete destination instead.
func (r *OpenAIRouter) openRouterDestination(model string, shadows []*shadowTarget) bool {
	if len(shadows) > 0 {
		shadow := shadows[0]
		return shadow != nil && isOpenRouterProfile(shadow.profile)
	}
	if r == nil || r.Config == nil {
		return false
	}
	endpoints := r.Config.GetEndpointsForModel(model)
	for _, endpoint := range endpoints {
		profile, err := r.Config.GetProviderProfileForEndpoint(endpoint.Name)
		if err != nil || !isOpenRouterProfile(profile) {
			return false
		}
	}
	return len(endpoints) > 0
}

// Rebuild only what Messages carries. It has no OpenRouter id or index, so
// preserve the order without inventing identifiers. The normal signer pass
// still sees the signature or data on each typed detail.
func (r *OpenAIRouter) projectOpenRouterThinking(request llmprotocol.Request, model string, target llmprotocol.WireFormat, shadows []*shadowTarget) llmprotocol.Request {
	if request.Trusted.SourceFormat != llmprotocol.AnthropicMessagesV1 || target != llmprotocol.OpenAIChatV1 || !r.openRouterDestination(model, shadows) {
		return request
	}
	var messages []llmprotocol.Message
	for i, message := range request.Messages {
		if message.Role != llmprotocol.RoleAssistant {
			continue
		}
		content := openRouterThinkingDetails(message.Content)
		if content != nil {
			if messages == nil {
				messages = slices.Clone(request.Messages)
			}
			messages[i].Content = content
		}
	}
	if messages != nil {
		request.Messages = messages
		request.Generation++
	}
	return request
}

func openRouterThinkingDetails(blocks []llmprotocol.Content) []llmprotocol.Content {
	var content []llmprotocol.Content
	for i, block := range blocks {
		if block.Kind != llmprotocol.ContentReasoning || block.Signature == "" || isSealed(block.Signature) {
			continue
		}
		if content == nil {
			content = slices.Clone(blocks)
		}
		detail := &llmprotocol.ReasoningDetail{
			Format: llmprotocol.OptionalString{Present: true, Value: llmprotocol.ReasoningFormatAnthropicClaude},
		}
		opaque := llmprotocol.OptionalString{Present: true, Value: block.Signature}
		if llmprotocol.IsRedactedReasoning(block) {
			detail.Type, detail.Data = llmprotocol.ReasoningDetailEncrypted, opaque
		} else {
			detail.Type, detail.Signature = llmprotocol.ReasoningDetailText, opaque
			// An empty Messages thinking block can be signature-only.
			if block.Text != "" {
				detail.Text = llmprotocol.OptionalString{Present: true, Value: block.Text}
			}
		}
		content[i] = llmprotocol.Content{Kind: llmprotocol.ContentReasoning, ReasoningDetail: detail}
	}
	return content
}
