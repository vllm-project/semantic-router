package looper

import (
	"context"
	"fmt"
	"sort"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

// Grounding-aware fusion scores each panel response for faithfulness before the
// judge synthesizes, then ranks/filters the panel so the judge works from the
// most-grounded responses. It makes NO extra LLM calls — it uses the router's
// hallucination (groundedness) detector.
//
// Reference selection (config.FusionGroundingReference*):
//   - context: score answers against explicitly trusted context.
//   - panel:   score answers against each other: every peer answer is the
//     context the detector reads a response against (the panel acts as its
//     own mutual reference).
//   - hybrid:  use trusted context when available, otherwise the panel.
//
// Honest framing: grounding measures faithfulness/consistency, not truth. With no
// authoritative source we can only down-weight the least-supported responses, not
// certify correctness.

// GroundingEvidence separates an unsupported-answer verdict from optional
// localization. A model can flag an answer without identifying token spans.
// Probability, when present, is the probability of unsupported content.
type GroundingEvidence struct {
	Unsupported bool
	Spans       []string
	Probability *float32
}

// HallucinationDetectFunc evaluates the answer against the supplied context.
// Missing or unknown evidence is an error, never an empty successful verdict.
type HallucinationDetectFunc func(ctx context.Context, contextText, question, answer string) (GroundingEvidence, error)

// GroundingBackends belongs to the request's prepared recipe and generation.
// Its model handles remain protected by the router's existing generation lease.
type GroundingBackends struct {
	Detect HallucinationDetectFunc
}

// groundingScore captures the per-response groundedness outcome (parallel to the
// panel slice it was computed from, before ranking).
type groundingScore struct {
	Model        string   `json:"model"`
	Score        float64  `json:"score"`
	FlaggedSpans []string `json:"flagged_spans,omitempty"`
	Dropped      bool     `json:"dropped,omitempty"`
}

// FusionGroundingTrace is attached to FusionTrace for observability.
type FusionGroundingTrace struct {
	ReferenceMode string           `json:"reference_mode,omitempty"`
	Policy        string           `json:"policy,omitempty"`
	Scores        []groundingScore `json:"scores,omitempty"`
}

// applyGrounding scores, ranks and filters the panel. It returns the (possibly
// reordered/filtered) panel that the judge should use, the per-response scores,
// the reference mode actually used, and an error only when on_error=fail.
// When grounding is disabled or unavailable (and on_error=skip), it returns the
// panel unchanged so Fusion behaves exactly as before.
func (l *FusionLooper) applyGrounding(
	ctx context.Context,
	req *Request,
	cfg fusionExecutionConfig,
	panel []*ModelResponse,
) (kept []*ModelResponse, scores []groundingScore, referenceMode string, err error) {
	if !cfg.GroundingEnabled || len(panel) == 0 {
		return panel, nil, "", nil
	}

	backends := req.Grounding
	if backends == nil {
		backends = l.grounding
	}
	if backends == nil {
		backends = &GroundingBackends{}
	}
	question := extractOriginalContent(req.OriginalRequest)
	contextText := req.TrustedContext
	useContext := resolveGroundingReference(cfg.GroundingReference, contextText)

	if useContext {
		scores, err = scoreByContext(ctx, contextText, question, panel, backends.Detect)
		referenceMode = config.FusionGroundingReferenceContext
	} else {
		scores, err = scoreByPanel(ctx, question, panel, cfg, backends.Detect)
		referenceMode = config.FusionGroundingReferencePanel
	}
	if err != nil {
		if cfg.GroundingOnError == config.FusionOnErrorFail {
			return nil, nil, "", fmt.Errorf("fusion grounding failed: %w", err)
		}
		logging.ComponentWarnEvent("looper", "fusion_grounding_skipped", map[string]interface{}{
			"reference_mode": referenceMode,
			"error":          err.Error(),
		})
		return panel, nil, "", nil
	}

	// Policy decides what we do with the scores. Only `filter` drops responses;
	// `weight`/`annotate` keep the full panel and let the judge soft-weight from
	// the groundedness notes (the synthesis prompt is annotated in runFusionFinal).
	// Hard-dropping the least mutually-consistent response regresses quality on
	// contested factual items (see bench/grounded_fusion/FINDINGS.md), so it is no
	// longer the default.
	if cfg.GroundingPolicy == config.FusionGroundingPolicyFilter {
		kept = filterPanelByScore(panel, scores, cfg)
	} else {
		kept = panel
	}
	logging.ComponentEvent("looper", "fusion_grounding_applied", map[string]interface{}{
		"reference_mode": referenceMode,
		"policy":         cfg.GroundingPolicy,
		"panel_in":       len(panel),
		"panel_kept":     len(kept),
	})
	return kept, scores, referenceMode, nil
}

func resolveGroundingReference(mode, contextText string) (useContext bool) {
	switch strings.TrimSpace(mode) {
	case config.FusionGroundingReferenceContext:
		return true
	case config.FusionGroundingReferencePanel:
		return false
	default: // hybrid (and empty)
		return strings.TrimSpace(contextText) != ""
	}
}

// scoreByPanel scores each response by how well its peers support it — the
// panel as its own mutual reference. It routes through the shared
// peer-consistency verifier contract (issue #2857).
func scoreByPanel(ctx context.Context, question string, panel []*ModelResponse, cfg fusionExecutionConfig, detect HallucinationDetectFunc) ([]groundingScore, error) {
	return scoreGrounding(ctx, NewPeerConsistencyVerifier(detect, cfg.GroundingContradictionPenalty), question, "", panel)
}

func scoreByContext(ctx context.Context, contextText, question string, panel []*ModelResponse, detect HallucinationDetectFunc) ([]groundingScore, error) {
	return scoreGrounding(ctx, NewFaithfulnessVerifier(detect), question, contextText, panel)
}

func scoreGrounding(ctx context.Context, verifier Verifier, task, trustedContext string, panel []*ModelResponse) ([]groundingScore, error) {
	req, index := blindVerifierRequest(verifier.Kind(), task, trustedContext, panel)
	res, err := verifier.Verify(ctx, req)
	if err != nil {
		return nil, err
	}
	if res == nil || res.Kind != verifier.Kind() {
		return nil, NewVerifierError(VerifierFailureMalformed, fmt.Errorf("unexpected grounding result"))
	}
	return groundingScoresFromVerifier(res, panel, index)
}

// Grounding needs exactly one score per presented answer. Only peer flags
// refer to other candidates. Faithfulness flags are literal text spans, even
// when a span happens to equal a candidate ID.
func groundingScoresFromVerifier(res *VerifierResult, panel []*ModelResponse, index map[string]int) ([]groundingScore, error) {
	if len(res.Scores) != len(index) {
		return nil, NewVerifierError(VerifierFailureMalformed, fmt.Errorf("incomplete grounding scores"))
	}
	scores := make([]groundingScore, len(panel))
	seen := make([]bool, len(panel))
	for _, score := range res.Scores {
		i, ok := index[score.CandidateID]
		if !ok || seen[i] {
			return nil, NewVerifierError(VerifierFailureMalformed, fmt.Errorf("unknown or duplicate grounding candidate"))
		}
		seen[i] = true
		flags := score.Flags
		if res.Kind == VerifierKindPeerConsistency && len(flags) > 0 {
			// Restore panel order in synthesis notes, independent of the shuffle.
			peers := make([]int, len(flags))
			for k, id := range flags {
				j, found := index[id]
				if !found || j == i {
					return nil, NewVerifierError(VerifierFailureMalformed, fmt.Errorf("invalid grounding peer"))
				}
				peers[k] = j
			}
			sort.Ints(peers)
			flags = make([]string, len(peers))
			for k, j := range peers {
				flags[k] = panel[j].Model
			}
		}
		scores[i] = groundingScore{Model: panel[i].Model, Score: score.Confidence, FlaggedSpans: flags}
	}
	return scores, nil
}

// filterPanelByScore returns the panel ranked by score (desc), dropping responses
// below min_score while always keeping at least min_keep of the highest-scoring
// responses. It mutates scores[i].Dropped to record what was filtered out.
func filterPanelByScore(panel []*ModelResponse, scores []groundingScore, cfg fusionExecutionConfig) []*ModelResponse {
	minKeep := cfg.GroundingMinKeep
	if minKeep <= 0 {
		minKeep = 1
	}
	if minKeep > len(panel) {
		minKeep = len(panel)
	}

	order := make([]int, len(panel))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool {
		return scores[order[a]].Score > scores[order[b]].Score
	})

	kept := make([]*ModelResponse, 0, len(panel))
	for rank, idx := range order {
		if rank < minKeep || scores[idx].Score >= cfg.GroundingMinScore {
			kept = append(kept, panel[idx])
		} else {
			scores[idx].Dropped = true
		}
	}
	return kept
}

// formatGroundingNotes renders a concise groundedness summary for the judge
// prompt so synthesis is told which responses were corroborated vs flagged.
func formatGroundingNotes(scores []groundingScore) string {
	if len(scores) == 0 {
		return ""
	}
	var b strings.Builder
	b.WriteString("Groundedness notes (higher score = better supported; flagged = contradicted/unsupported):\n")
	for _, s := range scores {
		fmt.Fprintf(&b, "- %s: score %.2f", s.Model, s.Score)
		if s.Dropped {
			b.WriteString(" [dropped]")
		}
		if len(s.FlaggedSpans) > 0 {
			fmt.Fprintf(&b, " [flagged: %s]", strings.Join(s.FlaggedSpans, "; "))
		}
		b.WriteString("\n")
	}
	return strings.TrimSpace(b.String())
}

// groundingSynthesisNotes renders the groundedness notes for the final synthesis
// prompt. For the `weight` policy it prepends an explicit instruction to weight
// each panel answer by its score (while protecting a correct lone dissenter);
// `annotate` emits the notes without that instruction. `filter` returns empty —
// the panel was already pruned, so the judge needs no per-response weighting.
func groundingSynthesisNotes(scores []groundingScore, policy string) string {
	if policy == config.FusionGroundingPolicyFilter {
		return ""
	}
	notes := formatGroundingNotes(scores)
	if notes == "" {
		return ""
	}
	if policy == config.FusionGroundingPolicyWeight {
		return "Weight each panel answer by its groundedness score below: prefer better-supported answers and treat flagged/contradicted claims with extra skepticism. Do not discard a lower-scoring answer if it is the only one that is correct — consistency is not the same as correctness.\n\n" + notes
	}
	return notes
}

func clamp01(v float64) float64 {
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}
