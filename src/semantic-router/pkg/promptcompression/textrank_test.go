package promptcompression

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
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

// referenceScoreSentencesWithTF mirrors the previous pairwise scorer for
// differential verification against the inverted-index implementation.
func referenceScoreSentencesWithTF(tr *TextRankScorer, tfVecs []map[string]float64) []float64 {
	n := len(tfVecs)
	if n <= 1 {
		return [2][]float64{nil, {1.0}}[n]
	}
	weights, outSum := make([]float64, n*n), make([]float64, n)
	for i := range n {
		for j := i + 1; j < n; j++ {
			sim := cosineSimilarityFromTF(tfVecs[i], tfVecs[j])
			weights[i*n+j], weights[j*n+i] = sim, sim
			outSum[i], outSum[j] = outSum[i]+sim, outSum[j]+sim
		}
	}
	for i := range n {
		for j := range n {
			if outSum[j] != 0 {
				weights[i*n+j] /= outSum[j]
			}
		}
	}
	scores, next := make([]float64, n), make([]float64, n)
	for i := range scores {
		scores[i] = 1.0 / float64(n)
	}
	d, base := tr.dampingFactor, (1.0-tr.dampingFactor)/float64(n)
	for range tr.maxIterations {
		maxDelta := 0.0
		for i := 0; i < n; i++ {
			sum := 0.0
			for j := 0; j < n; j++ {
				sum += weights[i*n+j] * scores[j]
			}
			next[i] = base + d*sum
			maxDelta = max(maxDelta, math.Abs(next[i]-scores[i]))
		}
		scores, next = next, scores
		if maxDelta < tr.convergence {
			break
		}
	}
	if maxScore := slices.Max(scores); maxScore > 0 {
		for i := range scores {
			scores[i] /= maxScore
		}
	}
	return scores
}

func buildTextRankCorpus(n int, dense bool) string {
	common := [8]string{"the", "system", "processes", "request", "data", "with", "low", "latency"}
	topics := [5][8]string{
		{"router", "envoy", "filter", "header", "stream", "grpc", "upstream", "proxy"},
		{"cache", "vector", "embedding", "similarity", "cosine", "index", "bucket", "lookup"},
		{"model", "token", "budget", "prompt", "sentence", "ranking", "scoring", "window"},
		{"policy", "safety", "guard", "signal", "classifier", "intent", "domain", "route"},
		{"metric", "trace", "span", "histogram", "memory", "pool", "worker", "queue"},
	}
	parts := make([]string, n)
	for i := range parts {
		if dense {
			parts[i] = fmt.Sprintf("The distributed router evaluates semantic signals for request %d using shared model configuration and routing policy %d.", i, i%5)
		} else {
			t := topics[i%len(topics)]
			parts[i] = fmt.Sprintf("%s %s %s %s %s %s %s %s %s %s %s unique_%d pair_%d cluster_%d.",
				common[i%8], common[(i+3)%8], t[i%8], t[(i+1)%8], t[(i+2)%8], t[(i+4)%8], t[(i+5)%8],
				common[(i+5)%8], t[(i+6)%8], t[(i+7)%8], common[(i+7)%8], i, i/2, i%17)
		}
	}
	return strings.Join(parts, " ")
}

func textToTFVecs(text string) []map[string]float64 {
	s := SplitSentences(text)
	out := make([]map[string]float64, len(s))
	for i, sent := range s {
		out[i] = termFrequency(TokenizeWords(sent))
	}
	return out
}

func TestTextRankMatchesPairwiseReference(t *testing.T) {
	cases := []struct {
		name   string
		tfVecs []map[string]float64
	}{
		{"nil", nil},
		{"empty", []map[string]float64{}},
		{"single", []map[string]float64{{"alpha": 1.0}}},
		{"two_identical", []map[string]float64{{"a": 0.5, "b": 0.5}, {"a": 0.5, "b": 0.5}}},
		{"two_disjoint", []map[string]float64{{"a": 1.0}, {"b": 1.0}}},
		{"zero_and_empty", []map[string]float64{{}, {"zero": 0.0}, {"a": 0.6, "b": 0.4, "z": 0.0}, {"b": 0.5, "c": 0.5}, {"a": 0.25, "c": 0.75}, {}}},
		// The shared coordinate in the first row swamps the other two.
		// Summing all postings and subtracting self would give it degree zero.
		{"weak_edges", []map[string]float64{{"a": 1}, {"a": 1e-18, "b": 1}, {"a": 2e-18, "c": 1}, {}}},
		{"all_singletons", []map[string]float64{{"u0": 1}, {"u1": 1}, {"u2": 1}, {"u3": 1}}},
		{"disconnected", []map[string]float64{{"a": 0.5, "b": 0.5}, {"b": 0.5, "c": 0.5}, {"a": 0.5, "c": 0.5}, {"x": 0.5, "y": 0.5}, {"y": 0.5, "z": 0.5}}},
		{"cjk_mixed", textToTFVecs("机器学习算法高效处理训练数据。深度学习神经网络处理大规模训练数据。今天天气很好适合散步。机器学习和深度学习都依赖训练数据。")},
		{"bench_40", textToTFVecs(buildBenchText(40))},
		{"diverse_128", textToTFVecs(buildTextRankCorpus(128, false))},
		{"dense_128", textToTFVecs(buildTextRankCorpus(128, true))},
	}

	for _, tc := range cases {
		for _, maxIter := range []int{0, 1, 2, 100} {
			t.Run(fmt.Sprintf("%s/iter=%d", tc.name, maxIter), func(t *testing.T) {
				scorer := &TextRankScorer{dampingFactor: 0.85, maxIterations: maxIter, convergence: 1e-5}
				got, want := scorer.ScoreSentencesWithTF(tc.tfVecs), referenceScoreSentencesWithTF(scorer, tc.tfVecs)
				if len(got) != len(want) {
					t.Fatalf("len %d != %d", len(got), len(want))
				}
				for i := range want {
					if diff := math.Abs(got[i] - want[i]); diff > 1e-12 || math.IsNaN(got[i]) {
						t.Fatalf("idx %d: got %.15g, want %.15g (diff=%.3e)", i, got[i], want[i], diff)
					}
				}
			})
		}
	}
}

func TestTextRankRandomizedReference(t *testing.T) {
	rng := rand.New(rand.NewPCG(2992, 9752))
	for trial := range 64 {
		n := 2 + rng.IntN(48)
		vocab := 1 + rng.IntN(2*n)
		tokens := make([][]string, n)
		tf := make([]map[string]float64, n)
		for i := range tokens {
			for range rng.IntN(20) {
				tokens[i] = append(tokens[i], fmt.Sprintf("word%d", rng.IntN(vocab)))
			}
			tf[i] = termFrequency(tokens[i])
		}
		tr := NewTextRankScorer()
		tr.maxIterations = []int{1, 2, 7, 100}[trial%4]
		want := referenceScoreSentencesWithTF(tr, tf)
		for _, got := range [][]float64{tr.ScoreSentences(tokens), tr.ScoreSentencesWithTF(tf)} {
			if len(got) != n {
				t.Fatalf("trial %d: got %d scores, want %d", trial, len(got), n)
			}
			for i, score := range got {
				if !(score >= 0 && score <= 1 && math.Abs(score-want[i]) <= 1e-12) {
					t.Fatalf("trial %d sentence %d: got %.17g, want %.17g", trial, i, score, want[i])
				}
			}
		}
	}
}

func TestTextRankCompressionSelection(t *testing.T) {
	const text = "Apple apple pear. Apple orange. Pear peach. Plum. Apple pear peach. Kiwi banana. Banana pear."
	for _, tc := range []struct {
		cfg  Config
		kept []int
		text string
	}{
		{Config{MaxTokens: 6, TextRankWeight: 1}, []int{0, 4}, "Apple apple pear. Apple pear peach."},
		{DefaultConfig(10), []int{0, 1, 2, 3, 5}, "Apple apple pear. Apple orange. Pear peach. Plum. Kiwi banana."},
	} {
		got := Compress(text, tc.cfg)
		if !slices.Equal(got.KeptIndices, tc.kept) || got.Compressed != tc.text {
			t.Fatalf("budget %d: kept %v, text %q", tc.cfg.MaxTokens, got.KeptIndices, got.Compressed)
		}
	}
}

// Use a fixed number of iterations and a fixed number of terms per sentence
// to expose scaling independently of convergence and tokenization.
func BenchmarkTextRankIterations(b *testing.B) {
	for _, n := range []int{128, 500, 2000} {
		tf := make([]map[string]float64, n)
		for i := range tf {
			tf[i] = map[string]float64{"common": 1, fmt.Sprintf("group%d", i%8): 1, fmt.Sprintf("id%d", i): 1}
		}
		tr := NewTextRankScorer()
		tr.maxIterations, tr.convergence = 10, 0
		b.Run(fmt.Sprint(n), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				tr.ScoreSentencesWithTF(tf)
			}
		})
	}
}

func BenchmarkTextRankScoreSentences(b *testing.B) {
	scorer := NewTextRankScorer()
	for _, tc := range []struct {
		name  string
		n     int
		dense bool
	}{{"Small16", 16, false}, {"DiverseProse200", 200, false}, {"DiverseProse500", 500, false}, {"DenseOverlap500", 500, true}} {
		tfVecs := textToTFVecs(buildTextRankCorpus(tc.n, tc.dense))
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			b.ResetTimer()
			for range b.N {
				scorer.ScoreSentencesWithTF(tfVecs)
			}
		})
	}
}

func BenchmarkCompressWorkloads(b *testing.B) {
	cfg := DefaultConfig(512)
	for _, dense := range []bool{false, true} {
		name, text := "DiverseProse500", buildTextRankCorpus(500, dense)
		if dense {
			name = "DenseOverlap500"
		}
		b.Run(name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				Compress(text, cfg)
			}
		})
	}
}

func TestTextRankBudgetTie(t *testing.T) {
	// Sentences 0 and 4 have the same mathematical score. The original
	// sentence-order sums put 4 just ahead of 0.
	const text = "Apple berry. Berry cherry. Berry cherry. Apple. Apple cherry."
	got := Compress(text, Config{MaxTokens: 2, TextRankWeight: 1})
	if !slices.Equal(got.KeptIndices, []int{4}) || got.Compressed != "Apple cherry." {
		t.Fatalf("kept %v, text %q", got.KeptIndices, got.Compressed)
	}
}

func TestTextRankBudgetBoundary(t *testing.T) {
	scored := []ScoredSentence{{Composite: 1}, {Composite: 1 - 1e-15}, {Composite: 0.5}}
	for _, tc := range []struct {
		budget    int
		ambiguous bool
	}{{1, false}, {2, false}, {3, true}, {4, true}, {5, false}, {6, false}} {
		_, got := selectSentences(scored, []int{2, 3, 1}, Config{MaxTokens: tc.budget, TextRankWeight: 1})
		if got != tc.ambiguous {
			t.Fatalf("budget %d: ambiguous=%v, want %v", tc.budget, got, tc.ambiguous)
		}
	}
}

// The first maximum delta rounds to opposite sides of 1e-5 when the
// multiplication is factored. One extra update changes the score by 1.2e-5.
func TestTextRankConvergenceBoundary(t *testing.T) {
	tf := []map[string]float64{
		{"shared": 1, "private": 0.013284985225007033},
		{"shared": 1},
		{"shared": 1},
		{"shared": 1},
		{"shared": 1},
		{"shared": 1},
	}
	got := NewTextRankScorer().ScoreSentencesWithTF(tf)
	const want = 0.9999280008639897 // sentence-order accumulation
	if !(math.Abs(got[0]-want) <= 1e-12) {
		t.Fatalf("score %.17g, want %.17g", got[0], want)
	}
}
