package selection

import (
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelpricing"
)

// AgenticPhase describes where the request sits in a tool-using conversation.
type AgenticPhase string

const (
	AgenticPhaseUnknown       AgenticPhase = ""
	AgenticPhaseUserTurn      AgenticPhase = "user_turn"
	AgenticPhaseToolLoop      AgenticPhase = "tool_loop"
	AgenticPhaseProviderState AgenticPhase = "provider_state"
)

// AgenticSessionContext is the selector-owned view of a multi-turn session.
// It is derived at request time by extproc and intentionally contains facts,
// not policy decisions.
type AgenticSessionContext struct {
	ID                string
	UserID            string
	TurnIndex         int
	PreviousCandidate *config.ModelRef
	PreviousModel     string
	// PreviousListed reports whether the request's decision lists the previous
	// candidate, whether or not it can serve this request.
	PreviousListed     bool
	PreviousResponseID string

	MemoryPresent               bool
	MemoryTurnCount             int
	MemorySwitchCount           int
	MemoryModelTurnCnts         map[string]int
	MemoryPromptTokens          int64
	MemoryCachedTokens          int64
	MemoryEstimatedCachedTokens int64
	MemoryOutputTokens          int64
	MemoryCost                  float64
	MemoryEstimatedCacheSavings float64
	MemoryCacheAccountingSource string
	MemoryUserTurnCount         int
	MemoryLastReleaseUserTurn   int
	LastDecisionName            string
	LastDecisionReason          string

	// ReleaseHonored marks a client release that protection has accepted;
	// the selector treats it as a continuity boundary.
	ReleaseHonored bool

	HistoryTokens int
	ContextTokens int

	IdleFor   time.Duration
	IdleKnown bool

	CacheWarmth   float64
	CacheWarmthOK bool

	// CacheReceipt is the session's last response usage and CacheReceiptAge
	// how long ago it arrived; ModelRates are the candidates' configured
	// prices. Together they price the cache a switch would throw away.
	CacheReceipt    *modelpricing.Receipt
	CacheReceiptAge time.Duration
	ModelRates      map[string]modelpricing.Rates

	Phase          AgenticPhase
	ActiveToolLoop bool

	HasNonPortableContext    bool
	NonPortableContextReason string

	ToolCallCount     int
	ToolResultCount   int
	ToolDefinitionCnt int

	ModelContextWindows map[string]int
}

func (s *AgenticSessionContext) idleExpired(timeout time.Duration) bool {
	if s == nil || timeout <= 0 || !s.IdleKnown {
		return false
	}
	return s.IdleFor >= timeout
}
