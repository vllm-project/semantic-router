package selection

import (
	"math"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

// CacheAffinityContext carries the request-time session signals used by the
// pre-dispatch cache-affinity estimator.
type CacheAffinityContext struct {
	// TurnIndex is the number of prior turns in this session (0 = first turn).
	TurnIndex int

	// PreviousModel is the model used in the immediately preceding turn, or the
	// model that last served PromptCacheKey when the session has none.
	// Empty means either first turn or unavailable history.
	PreviousModel string

	// PreviousResponseID is the Response API previous_response_id field.
	// It provides an explicit continuation signal for server-side conversation
	// chains and inline-history requests alike.
	PreviousResponseID string

	// PromptCacheKey is the client's prompt_cache_key. Like PreviousResponseID,
	// it is an explicit continuation signal from the client.
	PromptCacheKey string

	// WarmModels maps every model that served this session or PromptCacheKey
	// within the cache TTL to its idle age. A model here finds the prefix it
	// served still warm, so it earns the same-model signal even when another
	// model served the latest call (an agent's side call to a smaller model).
	// PreviousModel keeps naming the latest one.
	WarmModels map[string]time.Duration

	// HistoryTokens estimates the token count of prior conversation state,
	// excluding the current user turn.
	HistoryTokens int

	// ContextTokens is the total token count for the current request context.
	ContextTokens int

	// ModelContextWindows maps model name -> ContextWindowSize from ModelParams.
	// Entries that are absent contribute a neutral window-fit score.
	ModelContextWindows map[string]int
}

const (
	// affinityMaxLambda bounds the maximum absolute score adjustment.
	// This keeps cache-affinity as a tie-breaker layered on top of the base
	// hybrid score instead of letting it override strong quality/cost signals.
	affinityMaxLambda = 0.14

	// affinityGapThreshold is the top-2 base-score margin at which ambiguity
	// collapses to zero. Clear base-score separation keeps the hybrid result
	// anchored on the base scorer alone.
	affinityGapThreshold = 0.20

	// historyMassNorm and turnDepthNorm normalize request-time continuity signals
	// into [0,1] before they are combined into W_req.
	historyMassNorm = 4096.0

	turnDepthNorm = 4.0
)

const (
	// W_req weights combine request-level continuation evidence. They should sum
	// to 1.0 so the normalized signal remains easy to reason about.
	wrReuse = 0.45
	wrMass  = 0.30
	wrTurn  = 0.25

	// wrPreviousResponseFloor keeps a small continuation signal for Response API
	// chains that rely on server-side history instead of resending messages.
	wrPreviousResponseFloor = 0.15

	// wrPromptCacheKeyFloor gives the same floor to a client prompt_cache_key.
	wrPromptCacheKeyFloor = 0.15

	// E_m weights shape per-candidate signed affinity before tanh squashing.
	// same_model terms reward staying on the previous model for continuation-
	// heavy requests; emDiffPenalty pushes against switching when W_req is high;
	// emFit introduces a small context-window fit correction.
	emSameBase    = 0.50
	emSameReuse   = 0.35
	emSameTurn    = 0.15
	emDiffPenalty = 0.35
	emFit         = 0.15

	// C_m weights shape evidence confidence. This gates how much trust to place
	// in A_m before applying the bounded lambda-scaled adjustment.
	cmBase        = 0.15
	cmReuse       = 0.35
	cmMass        = 0.20
	cmTurn        = 0.15
	cmFit         = 0.15
	cmHasPrev     = 0.15
	cmNoPrevScale = 0.60
)

// CacheAffinityResult returns both the per-model score deltas and the
// request-level diagnostics that produced them.
type CacheAffinityResult struct {
	// Adjustments maps model name -> additive score delta.
	Adjustments map[string]float64

	// WReq is the request-level continuation sensitivity in [0,1].
	WReq float64

	// LambdaReq is the ambiguity-gated multiplier applied to all candidates for
	// this request. A zero value leaves the base scores unchanged.
	LambdaReq float64
}

// ComputeCacheAffinityAdjustments returns per-model score adjustments for
// pre-dispatch cache-affinity bias during hybrid model selection.
//
// Each adjustment is an additive delta the caller applies to the base score:
//
//	Adjustments[m] = lambda_req * C_m * A_m
//
// where A_m is a signed affinity effect in (-1,1), C_m is evidence confidence,
// and lambda_req is an ambiguity-gated multiplier. |Adjustments[m]| is bounded
// by affinityMaxLambda, keeping cache-affinity as a tie-breaker that cannot
// override strong quality or cost signals.
func ComputeCacheAffinityAdjustments(
	ctx *CacheAffinityContext,
	candidates []config.ModelRef,
	baseScores map[string]float64,
) CacheAffinityResult {
	if ctx == nil || len(candidates) < 2 {
		return CacheAffinityResult{}
	}

	// Requests without prior context do not benefit from cache affinity.
	hasContinuation := ctx.TurnIndex > 0 ||
		ctx.HistoryTokens > 0 ||
		ctx.PreviousResponseID != "" ||
		ctx.PromptCacheKey != ""
	if !hasContinuation {
		return CacheAffinityResult{}
	}

	result := CacheAffinityResult{}

	// W_req: request-level continuation sensitivity in [0,1].
	contextTokens := math.Max(float64(ctx.ContextTokens), 1)
	reuseRatio := clampF(float64(ctx.HistoryTokens)/contextTokens, 0, 1)
	historyMass := clampF(float64(ctx.HistoryTokens)/historyMassNorm, 0, 1)
	turnDepth := clampF(float64(ctx.TurnIndex)/turnDepthNorm, 0, 1)

	wReq := clampF(wrReuse*reuseRatio+wrMass*historyMass+wrTurn*turnDepth, 0, 1)
	if ctx.PreviousResponseID != "" {
		wReq = math.Max(wReq, wrPreviousResponseFloor)
	}
	if ctx.PromptCacheKey != "" {
		wReq = math.Max(wReq, wrPromptCacheKeyFloor)
	}
	result.WReq = wReq

	// lambda_req: ambiguity-gated multiplier. Computed before the per-candidate
	// loop so a clear base winner can exit without allocating per-candidate state.
	gap12 := computeGap12(baseScores, candidates)
	ambiguity := clampF(1.0-gap12/affinityGapThreshold, 0, 1)
	lambdaReq := affinityMaxLambda * wReq * ambiguity
	result.LambdaReq = lambdaReq

	if lambdaReq == 0 {
		return result
	}

	// Per-candidate: signed affinity A_m, evidence confidence C_m, and the
	// bounded additive adjustment.
	result.Adjustments = make(map[string]float64, len(candidates))
	hasPrevious := ctx.PreviousModel != "" || len(ctx.WarmModels) > 0
	hasPrev := boolToFloat64(hasPrevious)

	for _, candidate := range candidates {
		name := candidate.Model

		sameModel := boolToFloat64(ctx.isWarm(name))
		windowSize := ctx.ModelContextWindows[name]
		fitM := computeFitM(ctx.ContextTokens, windowSize)

		// A_m: signed effect size capturing the direction and strength of
		// cache-affinity for this candidate.
		eM := emSameBase*sameModel +
			emSameReuse*sameModel*reuseRatio +
			emSameTurn*sameModel*turnDepth -
			emDiffPenalty*(1-sameModel)*wReq +
			emFit*(fitM-0.5)
		aM := math.Tanh(eM)

		// C_m: evidence confidence gating how much to trust the affinity signal.
		cRaw := clampF(
			cmBase+
				cmReuse*reuseRatio+
				cmMass*historyMass+
				cmTurn*turnDepth+
				cmFit*fitM+
				cmHasPrev*hasPrev,
			0, 1,
		)
		cM := cRaw
		if !hasPrevious {
			cM = cmNoPrevScale * cRaw
		}

		result.Adjustments[name] = lambdaReq * cM * aM
	}

	logging.Debugf(
		"[CacheAffinity] W_req=%.3f gap12=%.4f ambiguity=%.3f lambda=%.4f "+
			"(turn=%d history=%d ctx=%d prev=%q warm=%d)",
		wReq, gap12, ambiguity, lambdaReq,
		ctx.TurnIndex, ctx.HistoryTokens, ctx.ContextTokens, ctx.PreviousModel, len(ctx.WarmModels),
	)

	return result
}

// isWarm reports whether model served this session or prompt cache key within
// the cache TTL: it is the latest model, or among the warm ones.
func (ctx *CacheAffinityContext) isWarm(model string) bool {
	if model == "" {
		return false
	}
	if model == ctx.PreviousModel {
		return true
	}
	_, ok := ctx.WarmModels[model]
	return ok
}

// computeFitM returns a per-candidate context-window fit in {0.0, 0.3, 0.7, 1.0}.
// A missing or zero window size returns the neutral score of 0.5.
func computeFitM(contextTokens, windowSize int) float64 {
	if windowSize <= 0 {
		return 0.5
	}
	w := float64(windowSize)
	c := float64(contextTokens)
	switch {
	case c <= 0.50*w:
		return 1.0
	case c <= 0.75*w:
		return 0.7
	case c <= 1.00*w:
		return 0.3
	default:
		return 0.0
	}
}

// computeGap12 returns best_score - second_best_score over the candidate set.
// A large gap means the base scorer already has a clear winner and cache-affinity
// should not interfere.
func computeGap12(baseScores map[string]float64, candidates []config.ModelRef) float64 {
	best := -math.MaxFloat64
	second := -math.MaxFloat64
	for _, c := range candidates {
		s := baseScores[c.Model]
		if s > best {
			second = best
			best = s
		} else if s > second {
			second = s
		}
	}
	if second == -math.MaxFloat64 {
		return 0
	}
	return best - second
}

// boolToFloat64 converts a bool to a 0/1 float64 for use in scoring formulas.
func boolToFloat64(b bool) float64 {
	if b {
		return 1.0
	}
	return 0.0
}

// clampF restricts a float to the closed interval [lo, hi].
func clampF(v, lo, hi float64) float64 {
	return math.Max(lo, math.Min(v, hi))
}

// applyCacheAffinity adds the cache-affinity adjustments to candidate scores.
// Cache observations remain model-level: each model's best score projects to
// the estimator, and its adjustment applies to all of that model's exact
// candidates.
func applyCacheAffinity(scores CandidateScores, affinityCtx *CacheAffinityContext) {
	modelScores := make(map[string]float64)
	var refs []config.ModelRef
	for _, row := range scores {
		previous, exists := modelScores[row.Candidate.Model]
		if !exists {
			refs = append(refs, row.Candidate)
		}
		if !exists || row.Score > previous {
			modelScores[row.Candidate.Model] = row.Score
		}
	}
	affinity := ComputeCacheAffinityAdjustments(affinityCtx, refs, modelScores)
	for i := range scores {
		scores[i].Score += affinity.Adjustments[scores[i].Candidate.Model]
	}
}
