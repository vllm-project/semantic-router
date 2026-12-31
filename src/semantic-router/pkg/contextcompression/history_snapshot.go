package contextcompression

import (
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// HistorySnapshot owns an immutable copy captured before RAG and Memory, nested tool and
// media blocks included.
type HistorySnapshot struct {
	history ConversationHistory
}

type ConversationHistory struct {
	Instructions []llmprotocol.InstructionBlock
	Messages     []llmprotocol.Message
}

func CaptureHistory(request *llmprotocol.Request) *HistorySnapshot {
	if request == nil {
		return nil
	}
	snapshot := &HistorySnapshot{}
	snapshot.history.Instructions, snapshot.history.Messages = llmprotocol.CloneConversation(request.Instructions, request.Messages)
	return snapshot
}

// Conversation is the conversation as it was captured. Every reader gets the same one, so
// none may change it: OriginalHistory gives a copy.
func (snapshot *HistorySnapshot) Conversation() ConversationHistory {
	if snapshot == nil {
		return ConversationHistory{}
	}
	return snapshot.history
}

func (request *RequestIR) OriginalHistory() ConversationHistory {
	history := request.originalHistory.Conversation()
	history.Instructions, history.Messages = llmprotocol.CloneConversation(history.Instructions, history.Messages)
	return history
}
