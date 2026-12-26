package selection

import "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"

// ContextTierCandidates is the part of candidates, in their order, whose
// context windows are at least tier tokens: for a session served on a window
// of tier tokens, keeping to them never moves the session to a smaller
// window, while wider windows and other models of the same window stay open.
// windows maps a candidate's model to its window; a candidate whose window is
// unknown does not reach a tier. It returns nil when tier is not positive or
// no candidate reaches it.
func ContextTierCandidates(candidates []config.ModelRef, windows map[string]int, tier int) []config.ModelRef {
	if tier <= 0 {
		return nil
	}
	var held []config.ModelRef
	for _, ref := range candidates {
		if windows[ref.Model] >= tier {
			held = append(held, ref)
		}
	}
	return held
}
