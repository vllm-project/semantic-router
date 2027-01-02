package contextcompression

import "github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"

func (request *RequestIR) initializeTransformMetadata(provenance Provenance) {
	request.attachOriginalHistory(provenance)
	turn := -1
	for _, message := range request.Messages {
		message.Source = messageSource(message, provenance)
		message.Protection = provenance.ProtectedMessages[message.Index]
		if message.Role == "system" || message.Role == "developer" {
			message.Protection |= ProtectInstructions
		}
		if request.messageStartsTurn(message) && message.Source == SourceHistory {
			turn = message.Index
		}
		message.TurnID = turn
		if request.messageHasNonText(message) {
			message.Protection |= ProtectMultimodal
		}
	}
	request.protectCurrentTurn(turn)
	request.labelToolExchanges()
	for _, message := range request.Messages {
		if message.Source == SourceHistory && message.Protection == 0 {
			message.Eligibility = EligibleHistoryRemoval
		}
	}
}

func messageSource(message *MessageIR, provenance Provenance) ContentSource {
	rag, memory, history := false, false, false
	ids := append(messageResultIDs(message), messageToolCallIDs(message)...)
	for _, id := range ids {
		_, injectedRAG := provenance.RAGToolCallIDs[id]
		_, injectedMemory := provenance.MemoryToolCallIDs[id]
		switch {
		case id != "" && injectedRAG:
			rag = true
		case id != "" && injectedMemory:
			memory = true
		default:
			history = true
		}
	}
	for _, block := range message.Blocks {
		if block.ToolCallID == "" {
			history = true
		}
	}

	switch {
	case (rag || memory) && history, rag && memory:
		return SourceMixed
	case rag:
		return SourceRAG
	case memory:
		return SourceMemory
	}
	return SourceHistory
}

func (request *RequestIR) messagePosition(message *MessageIR) int {
	if message == nil {
		return -1
	}
	if message.Index >= 0 && message.Index < len(request.Messages) && request.Messages[message.Index] == message {
		return message.Index
	}
	for index, candidate := range request.Messages {
		if candidate == message {
			return index
		}
	}
	return -1
}

func (request *RequestIR) messageStartsTurn(message *MessageIR) bool {
	if message.Role != "user" {
		return false
	}
	// Anthropic represents tool results as user messages; these continue the
	// existing turn rather than opening a new one.
	if request.Semantic != nil {
		position := request.messagePosition(message)
		if position < 0 || position >= len(request.Semantic.Messages) {
			return false
		}
		return llmprotocol.StartsConversationTurn(request.Semantic.Messages[position])
	}
	content, array := message.Raw["content"].([]interface{})
	if !array {
		return true
	}
	for _, raw := range content {
		block, ok := raw.(map[string]interface{})
		if !ok || block["type"] != "tool_result" {
			return true
		}
	}
	return false
}

func (request *RequestIR) messageHasNonText(message *MessageIR) bool {
	if request.Semantic != nil {
		return semanticHasProtectedBlocks(request.Semantic.Messages[message.Index].Content)
	}
	return rawHasProtectedBlocks(message.Raw["content"])
}

func semanticHasProtectedBlocks(blocks []llmprotocol.Content) bool {
	for _, block := range blocks {
		switch block.Kind {
		case llmprotocol.ContentText, llmprotocol.ContentToolCall:
		case llmprotocol.ContentToolResult:
			if block.ToolResult == nil || semanticHasProtectedBlocks(block.ToolResult.Content) {
				return true
			}
		default:
			return true
		}
	}
	return false
}

func rawHasProtectedBlocks(content interface{}) bool {
	blocks, ok := content.([]interface{})
	if !ok {
		return false
	}
	for _, raw := range blocks {
		block, ok := raw.(map[string]interface{})
		if !ok {
			return true
		}
		switch block["type"] {
		case "text", "input_text", "tool_use":
		case "tool_result":
			if rawHasProtectedBlocks(block["content"]) {
				return true
			}
		default:
			return true
		}
	}
	return false
}

func (request *RequestIR) protectCurrentTurn(turn int) {
	for _, message := range request.Messages {
		if turn >= 0 && message.TurnID == turn {
			message.Protection |= ProtectLiveTurn
		}
		if message.Protected && message.TurnID == turn {
			message.Protection |= ProtectContinuation
		}
		if message.TurnID < 0 {
			message.Protection |= ProtectUnknown
		}
	}
}

func (request *RequestIR) attachOriginalHistory(provenance Provenance) {
	request.originalHistory = provenance.OriginalHistory
	if request.originalHistory == nil && len(provenance.RAGToolCallIDs) == 0 && len(provenance.MemoryToolCallIDs) == 0 {
		request.originalHistory = CaptureHistory(request.Semantic)
	}
}
