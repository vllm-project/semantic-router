package promptcompression

import (
	"slices"
	"sync"
	"testing"
)

func TestTextRankScoresSurviveSubsequentCalls(t *testing.T) {
	// The middle sentence connects the two others, so the scores keep
	// changing through both the first and second iterations.
	tokens := [][]string{{"x"}, {"x", "y"}, {"y"}}
	uniform := []map[string]float64{{"z": 1}, {"z": 1}, {"z": 1}}
	for _, iterations := range []int{1, 2} {
		scorer := NewTextRankScorer()
		scorer.maxIterations = iterations
		// Give the pool several chances to reuse a slice without requiring it to.
		for range 16 {
			scores := scorer.ScoreSentences(tokens)
			want := slices.Clone(scores)
			NewTextRankScorer().ScoreSentencesWithTF(uniform)
			if !slices.Equal(scores, want) {
				t.Fatalf("maxIterations=%d: a later call changed scores from %v to %v", iterations, want, scores)
			}
		}
	}
}

func TestConcurrentCompressionKeepsTextRankSelection(t *testing.T) {
	cfg := Config{MaxTokens: 6, TextRankWeight: 1}
	texts := []string{
		"Apple pear. Apple pear. Apple pear. Apple pear. Apple pear. Apple pear.",
		"Orange fruit. Orange fruit banana tree. Banana tree.",
	}
	want := make([][]int, len(texts))
	for i, text := range texts {
		want[i] = Compress(text, cfg).KeptIndices
	}

	var wg sync.WaitGroup
	for i, text := range texts {
		wg.Go(func() {
			for range 100 {
				if got := Compress(text, cfg).KeptIndices; !slices.Equal(got, want[i]) {
					t.Errorf("concurrent compression kept %v, want %v for %q", got, want[i], text)
					return
				}
			}
		})
	}
	wg.Wait()
}
