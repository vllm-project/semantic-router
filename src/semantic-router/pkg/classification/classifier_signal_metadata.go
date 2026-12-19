package classification

import (
	"context"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routinginput"
)

// RequestFacts carries untrusted request-envelope facts used by signal
// extraction. Trusted identity remains owned by the authz header path.
type RequestFacts struct {
	CurrentUserImages []string // Bounded list of current-turn inline image candidates.
	Metadata          map[string]string
	Context           context.Context

	// Agent is the agent the request belongs to, read from its harness's
	// headers for the agent signal.
	Agent AgentFacts

	// JailbreakInput, when present, supplies role-scoped Guard content separately
	// from the general routing text. Nil preserves flat-text classifier callers.
	JailbreakInput *JailbreakInput

	// RoutingInput is what routing_input removed from the routing text. The
	// safety signals still scan the removed text.
	RoutingInput routinginput.Outcome

	// ContextTokenFloor and the related scalar fields carry the content-free,
	// request-envelope estimate used by the context signal. They account for
	// prompt-bearing request components that are intentionally absent from the
	// semantic signal text, such as prior user turns, tool schemas/results, and
	// image reserves. ContextTextBytes remains separate so non-text equivalent
	// bytes can never train the prose token calibrator.
	ContextTokenFloor      int
	ContextTextBytes       int
	ContextEquivalentBytes int
	ContextHasNonText      bool
	ContextReserveTokens   int

	// InputModality carries structural input-modality presence counts for the
	// input_modality signal family.
	InputModality InputModalityFacts

	// Turns are the user and assistant turns before the current user turn,
	// Images every image the request carries, earlier turns and tool results
	// included, and Videos the current user turn's, all as inline (base64
	// data URL) media; systemone rules read them as their input asks. Remote
	// media are never fetched: an image that is not inline is an empty entry,
	// which a rule that reads images leaves out, and a coverage: full one
	// resolves as its on_unscanned says.
	Turns  []ConversationTurn
	Images []string
	Videos []string

	// SessionMemory is the summary of the session's tasks the Router
	// remembers, rendered for this request only; systemone rules that read
	// input.session_memory read it.
	SessionMemory string

	// ToolEvidence projects the neutral request only when a rule asks for it.
	ToolEvidence func() *ToolEvidence `json:"-"`
}

// InputModalityFacts counts content parts per input modality across the
// request's user messages. Counting is purely structural: no classifier or
// embedding model runs, and media payloads are never inspected or retained.
type InputModalityFacts struct {
	TextContentCount  int
	ImageContentCount int
	AudioContentCount int
	VideoContentCount int
	FileContentCount  int
}

func (c *Classifier) evaluateMetadataSignal(
	results *SignalResults,
	mu *sync.Mutex,
	facts RequestFacts,
	usedSignals map[string]bool,
) {
	start := time.Now()
	bestConfidence := 0.0
	for _, rule := range c.Config.MetadataRules {
		if !signalRuleUsed(usedSignals, config.SignalTypeMetadata, rule.Name) {
			continue
		}
		if !metadataRuleMatches(rule, facts.Metadata) {
			continue
		}
		mu.Lock()
		results.MatchedMetadataRules = append(results.MatchedMetadataRules, rule.Name)
		results.SignalConfidences[signalConfidenceKey(config.SignalTypeMetadata, rule.Name)] = 1.0
		mu.Unlock()
		bestConfidence = 1.0
		c.recordSignalMatch(config.SignalTypeMetadata, rule.Name)
	}
	elapsed := time.Since(start)
	results.Metrics.Metadata.ExecutionTimeMs = float64(elapsed.Microseconds()) / 1000.0
	results.Metrics.Metadata.Confidence = bestConfidence
}

func signalRuleUsed(usedSignals map[string]bool, signalType string, name string) bool {
	return usedSignals[strings.ToLower(signalConfidenceKey(signalType, name))]
}

func metadataRuleMatches(rule config.MetadataRule, metadata map[string]string) bool {
	value, exists := metadata[rule.Key]
	switch {
	case rule.Predicate.Equals != nil:
		return exists && value == *rule.Predicate.Equals
	case len(rule.Predicate.In) > 0:
		return exists && slices.Contains(rule.Predicate.In, value)
	case rule.Predicate.Exists != nil:
		return exists == *rule.Predicate.Exists
	default:
		return false
	}
}
