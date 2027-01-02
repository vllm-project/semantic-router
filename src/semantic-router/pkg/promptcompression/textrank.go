package promptcompression

import (
	"math"
	"slices"
	"sync"
)

// TextRankScorer implements the TextRank algorithm for sentence importance scoring.
//
// Reference: Mihalcea, R. and Tarau, P. (2004). "TextRank: Bringing Order into
// Text." Proceedings of EMNLP 2004. ACL Anthology W04-3252.
//
// The algorithm models the document as a graph where sentences are nodes and
// edges are weighted by lexical similarity (cosine of TF vectors). It then
// runs a PageRank-style iterative computation to propagate importance scores
// through the graph. Sentences that are similar to many other important
// sentences receive higher scores — capturing the centrality intuition that
// the most "representative" sentences are the most important.
type TextRankScorer struct {
	dampingFactor float64
	maxIterations int
	convergence   float64
}

// NewTextRankScorer creates a TextRank scorer with standard parameters.
// The damping factor of 0.85 follows the original PageRank paper
// (Brin & Page, 1998) and is the value used in Mihalcea & Tarau (2004).
func NewTextRankScorer() *TextRankScorer {
	return &TextRankScorer{
		dampingFactor: 0.85,
		maxIterations: 100,
		convergence:   1e-5,
	}
}

const (
	maxPooledPostings = 65536
	// Bound the size of the string-keyed map retained for ordinary prompts.
	maxPooledTerms = 1024
)

type rawTermPosting struct {
	termID, sentIdx int
	weight          float64
}

type termPosting struct {
	sentIdx int
	weight  float64
}

type postingScratch struct {
	termIDs         map[string]int
	counts, offsets []int
	entries         []rawTermPosting
	postings        []termPosting
	work            []float64
}

var postingScratchPool = sync.Pool{
	New: func() interface{} { return &postingScratch{} },
}

// ScoreSentences computes TextRank importance scores for each sentence.
// Input: a slice of token lists (one per sentence). Output: normalized scores in [0, 1].
// This is the backward-compatible entry point that builds TF vectors internally.
func (tr *TextRankScorer) ScoreSentences(sentenceTokens [][]string) []float64 {
	n := len(sentenceTokens)
	if n == 0 {
		return nil
	}
	if n == 1 {
		return []float64{1.0}
	}
	tfVecs := make([]map[string]float64, n)
	for i, tokens := range sentenceTokens {
		tfVecs[i] = termFrequency(tokens)
	}
	return tr.scoreSentencesFromTF(n, tfVecs)
}

// ScoreSentencesWithTF computes TextRank scores using pre-computed TF vectors,
// avoiding duplicate map allocations when the caller already has TF data.
func (tr *TextRankScorer) ScoreSentencesWithTF(tfVecs []map[string]float64) []float64 {
	n := len(tfVecs)
	if n == 0 {
		return nil
	}
	if n == 1 {
		return []float64{1.0}
	}
	return tr.scoreSentencesFromTF(n, tfVecs)
}

// scoreSentencesFromTF runs PageRank on the implicit cosine graph.
func (tr *TextRankScorer) scoreSentencesFromTF(n int, tfVecs []map[string]float64) []float64 {
	sc := buildTextRankGraph(tfVecs)
	defer sc.release()
	scores, _ := tr.iterate(n, sc, false)
	return scores
}

// iterate reports whether it used sentence-order sums, so a budget tie
// never triggers a second replay.
func (tr *TextRankScorer) iterate(n int, sc *postingScratch, ordered bool) ([]float64, bool) {
	multiply := sc.multiply
	if ordered {
		multiply = sc.orderedProduct(n)
	}

	// A * 1 gives the weighted degrees. Isolated sentences contribute
	// nothing to their neighbors and receive only the teleport term.
	sc.work = slices.Grow(sc.work[:0], 3*n)[:3*n]
	invDegree, scaled, sums := sc.work[:n], sc.work[n:2*n], sc.work[2*n:]
	for i := range scaled {
		scaled[i] = 1
	}
	multiply(invDegree, scaled)

	// The result is never part of pooled scratch, regardless of iteration parity.
	scores := make([]float64, n)
	for i, degree := range invDegree {
		if degree != 0 {
			invDegree[i] = 1 / degree
		}
		scores[i] = 1.0 / float64(n)
	}

	d := tr.dampingFactor
	base := (1.0 - d) / float64(n)
	for range tr.maxIterations {
		for i := range scaled {
			scaled[i] = scores[i] * invDegree[i]
		}
		multiply(sums, scaled)

		maxDelta := 0.0
		for i, sum := range sums {
			score := base + d*sum
			maxDelta = max(maxDelta, math.Abs(score-scores[i]))
			scores[i] = score
		}
		// A rounding difference at the stopping threshold can change the
		// iteration count. Replay once from the uniform vector in the old
		// order, keeping the original strict comparison and threshold.
		if !ordered && tr.convergence > 0 && math.Abs(maxDelta-tr.convergence) <= 1e-12 {
			return tr.iterate(n, sc, true)
		}
		if maxDelta < tr.convergence {
			break
		}
	}
	if maxScore := slices.Max(scores); maxScore > 0 {
		for i := range scores {
			scores[i] /= maxScore
		}
	}
	return scores, ordered
}

func (sc *postingScratch) release() {
	if cap(sc.entries) > maxPooledPostings || cap(sc.postings) > maxPooledPostings ||
		cap(sc.counts) > maxPooledPostings || cap(sc.offsets) > maxPooledPostings ||
		cap(sc.work) > maxPooledPostings {
		return
	}
	// Keys can be substrings of the caller's prompt. Never pool those references.
	if len(sc.termIDs) > maxPooledTerms {
		sc.termIDs = nil
	} else {
		clear(sc.termIDs)
	}
	postingScratchPool.Put(sc)
}

// buildTextRankGraph stores the shared terms of the row-normalized sentence-term
// matrix X in posting lists. Singletons affect the norm but add no edges.
func buildTextRankGraph(tfVecs []map[string]float64) *postingScratch {
	sc := postingScratchPool.Get().(*postingScratch)
	totalTerms := 0
	for _, tf := range tfVecs {
		totalTerms += len(tf)
	}
	vocabHint := totalTerms
	if vocabHint > 256 {
		vocabHint = int(math.Sqrt(float64(totalTerms)) * 4)
	}
	if sc.termIDs == nil {
		sc.termIDs = make(map[string]int, min(maxPooledTerms, vocabHint))
	}
	termIDs := sc.termIDs
	counts := slices.Grow(sc.counts[:0], vocabHint)
	entries := slices.Grow(sc.entries[:0], totalTerms)
	for i, tf := range tfVecs {
		start := len(entries)
		var sq float64
		for term, freq := range tf {
			if freq == 0 {
				continue
			}
			sq += freq * freq
			id, ok := termIDs[term]
			if !ok {
				id = len(counts)
				termIDs[term] = id
				counts = append(counts, 0)
			}
			entries = append(entries, rawTermPosting{termID: id, sentIdx: i, weight: freq})
		}
		if sq == 0 {
			entries = entries[:start]
			continue
		}
		invNorm := 1 / math.Sqrt(sq)
		for j := start; j < len(entries); j++ {
			entries[j].weight *= invNorm
			counts[entries[j].termID]++
		}
	}
	sc.counts, sc.entries = counts, entries
	sc.indexSharedTerms()
	return sc
}

// Reuse counts as write cursors and omit singleton terms from the offsets
// so that even a large vocabulary of unique words costs nothing per iteration.
func (sc *postingScratch) indexSharedTerms() {
	counts := sc.counts
	offsets := slices.Grow(sc.offsets[:0], len(counts)+1)
	totalShared := 0
	for id, c := range counts {
		if c < 2 {
			counts[id] = -1
			continue
		}
		offsets = append(offsets, totalShared)
		counts[id] = totalShared
		totalShared += c
	}
	offsets = append(offsets, totalShared)
	sc.offsets = offsets
	postings := slices.Grow(sc.postings[:0], totalShared)[:totalShared]
	for _, e := range sc.entries {
		if pos := counts[e.termID]; pos >= 0 {
			postings[pos] = termPosting{sentIdx: e.sentIdx, weight: e.weight}
			counts[e.termID] = pos + 1
		}
	}
	sc.postings = postings
}

// multiply computes dst = A*v for A = X Xᵀ with its diagonal removed.
// For each shared term t, sentence i receives X[i,t] times the sum of
// X[j,t]*v[j] over j != i. This costs O(n + shared postings) even when
// every sentence overlaps every other sentence.
func (sc *postingScratch) multiply(dst, v []float64) {
	clear(dst)
	for k, start := range sc.offsets[:len(sc.offsets)-1] {
		p := sc.postings[start:sc.offsets[k+1]]
		if len(p) == 2 {
			a, b := p[0], p[1]
			w := a.weight * b.weight
			dst[a.sentIdx] += w * v[b.sentIdx]
			dst[b.sentIdx] += w * v[a.sentIdx]
			continue
		}
		// Keep the largest contribution separate. Subtracting it from a
		// rounded total can lose all other contributions when a term is
		// dominant in one sentence. Round the product identically in both
		// passes so that the largest cancels exactly, even with fused ops.
		var largest, rest float64
		for _, e := range p {
			a := float64(e.weight * v[e.sentIdx])
			if a > largest {
				a, largest = largest, a
			}
			rest += a
		}
		for _, e := range p {
			self := float64(e.weight * v[e.sentIdx])
			dst[e.sentIdx] += e.weight * ((largest - self) + rest)
		}
	}
}

// cosineSimilarityFromTF computes cosine similarity from pre-computed TF maps.
// Iterates the smaller map for the dot product to minimize hash lookups.
func cosineSimilarityFromTF(tfA, tfB map[string]float64) float64 {
	if len(tfA) == 0 || len(tfB) == 0 {
		return 0
	}

	small, large := tfA, tfB
	if len(tfA) > len(tfB) {
		small, large = tfB, tfA
	}

	var dot, normSmall, normLarge float64
	for term, fs := range small {
		normSmall += fs * fs
		if fl, ok := large[term]; ok {
			dot += fs * fl
		}
	}
	for _, fl := range large {
		normLarge += fl * fl
	}

	denom := math.Sqrt(normSmall) * math.Sqrt(normLarge)
	if denom == 0 {
		return 0
	}
	return dot / denom
}

// cosineSimilarity computes cosine similarity between two token bags.
// Kept for pairwise comparisons in tests.
func cosineSimilarity(a, b []string) float64 {
	if len(a) == 0 || len(b) == 0 {
		return 0
	}
	return cosineSimilarityFromTF(termFrequency(a), termFrequency(b))
}

func termFrequency(tokens []string) map[string]float64 {
	tf := make(map[string]float64, len(tokens))
	for _, t := range tokens {
		tf[t]++
	}
	n := float64(len(tokens))
	for k := range tf {
		tf[k] /= n
	}
	return tf
}
