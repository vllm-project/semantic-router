package promptcompression

import (
	"math"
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

// float64SlicePool reduces GC pressure from the PageRank power iteration.
// Each iteration needs a temporary []float64 of length n; pooling avoids
// allocating it on every pass.
var float64SlicePool = sync.Pool{
	New: func() interface{} {
		s := make([]float64, 0, 128)
		return &s
	},
}

// adjacencyPool holds flat []float64 matrices (n*n) for TextRank.
// At maxSentences=500, this is 500*500*8 = 2MB — large enough that
// recycling avoids measurable GC pressure on the hot path.
var adjacencyPool = sync.Pool{
	New: func() interface{} {
		s := make([]float64, 0, 256*256)
		return &s
	},
}

func getFloat64Slice(n int) []float64 {
	sp := float64SlicePool.Get().(*[]float64)
	s := *sp
	if cap(s) >= n {
		s = s[:n]
	} else {
		s = make([]float64, n)
	}
	for i := range s {
		s[i] = 0
	}
	return s
}

func putFloat64Slice(s []float64) {
	s = s[:0]
	float64SlicePool.Put(&s)
}

func getAdjacencyMatrix(n int) []float64 {
	size := n * n
	sp := adjacencyPool.Get().(*[]float64)
	s := *sp
	if cap(s) >= size {
		s = s[:size]
	} else {
		s = make([]float64, size)
	}
	for i := range s {
		s[i] = 0
	}
	return s
}

func putAdjacencyMatrix(s []float64) {
	s = s[:0]
	adjacencyPool.Put(&s)
}

const maxPooledPostings = 65536

type rawTermPosting struct {
	termID, sentIdx int
	weight          float64
}

type termPosting struct {
	sentIdx int
	weight  float64
}

type postingScratch struct {
	counts, offsets []int
	entries         []rawTermPosting
	postings        []termPosting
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

// scoreSentencesFromTF is the shared implementation.
//
// GC note: the adjacency matrix is stored as a flat []float64 (row-major) instead
// of [][]float64 to avoid n slice-header allocations and improve cache locality.
// The matrix is obtained from a sync.Pool to avoid re-allocating n*n*8 bytes per call.
func (tr *TextRankScorer) scoreSentencesFromTF(n int, tfVecs []map[string]float64) []float64 {
	weights := getAdjacencyMatrix(n)
	defer putAdjacencyMatrix(weights)

	accumulateCosineSimilarities(weights, n, tfVecs)

	// Mirror upper triangle to lower triangle and accumulate row sums in one pass.
	outSum := getFloat64Slice(n)
	defer putFloat64Slice(outSum)
	for i := 0; i < n; i++ {
		rowI := weights[i*n : (i+1)*n]
		var rowSum float64
		for j := i + 1; j < n; j++ {
			if w := rowI[j]; w != 0 {
				weights[j*n+i] = w
				rowSum += w
				outSum[j] += w
			}
		}
		outSum[i] += rowSum
	}

	// Invert outSum in place so each power iteration scales the n-element score
	// vector instead of dividing all n*n matrix entries upfront.
	for j, s := range outSum {
		if s != 0 {
			outSum[j] = 1.0 / s
		}
	}

	scores := make([]float64, n)
	for i := range scores {
		scores[i] = 1.0 / float64(n)
	}

	d := tr.dampingFactor
	base := (1.0 - d) / float64(n)

	newScores := getFloat64Slice(n)
	scaled := getFloat64Slice(n)
	defer putFloat64Slice(scaled)

	for iter := 0; iter < tr.maxIterations; iter++ {
		for j := 0; j < n; j++ {
			scaled[j] = scores[j] * outSum[j]
		}
		maxDelta := 0.0
		_ = scaled[n-1]
		for i := 0; i < n; i++ {
			var sum float64
			row := weights[i*n : (i+1)*n]
			for j, w := range row {
				sum += w * scaled[j]
			}
			newScores[i] = base + d*sum
			delta := math.Abs(newScores[i] - scores[i])
			if delta > maxDelta {
				maxDelta = delta
			}
		}

		scores, newScores = newScores, scores
		if maxDelta < tr.convergence {
			break
		}
	}
	// After the final swap, only newScores is scratch space. The caller owns scores.
	putFloat64Slice(newScores)

	// Normalize to [0, 1]
	maxScore := 0.0
	for _, s := range scores {
		if s > maxScore {
			maxScore = s
		}
	}
	if maxScore > 0 {
		for i := range scores {
			scores[i] /= maxScore
		}
	}

	return scores
}

// accumulateCosineSimilarities fills the strict upper triangle (i < j) of the
// flat n*n adjacency matrix using a CSR inverted index of unit-normalized term
// postings. Each term is hashed once per occurrence instead of once per pair,
// and singleton terms (df < 2) are skipped before accumulation.
func accumulateCosineSimilarities(weights []float64, n int, tfVecs []map[string]float64) {
	totalTerms := 0
	for _, tf := range tfVecs {
		totalTerms += len(tf)
	}
	if totalTerms == 0 {
		return
	}

	sc := postingScratchPool.Get().(*postingScratch)
	defer func() {
		if cap(sc.entries) <= maxPooledPostings && cap(sc.postings) <= maxPooledPostings &&
			cap(sc.counts) <= maxPooledPostings && cap(sc.offsets) <= maxPooledPostings {
			sc.counts, sc.offsets, sc.entries, sc.postings = sc.counts[:0], sc.offsets[:0], sc.entries[:0], sc.postings[:0]
			postingScratchPool.Put(sc)
		}
	}()

	vocabHint := totalTerms
	if vocabHint > 256 {
		vocabHint = int(math.Sqrt(float64(totalTerms)) * 4)
	}
	termIDs := make(map[string]int, vocabHint)
	counts := sc.counts[:0]
	if cap(counts) < vocabHint {
		counts = make([]int, 0, vocabHint)
	}
	entries := sc.entries[:0]
	if cap(entries) < totalTerms {
		entries = make([]rawTermPosting, 0, totalTerms)
	}

	for i, tf := range tfVecs {
		var sq float64
		for _, v := range tf {
			sq += v * v
		}
		if sq == 0 {
			continue
		}
		invNorm := 1.0 / math.Sqrt(sq)
		for term, freq := range tf {
			if freq == 0 {
				continue
			}
			id, ok := termIDs[term]
			if !ok {
				id = len(counts)
				termIDs[term] = id
				counts = append(counts, 0)
			}
			counts[id]++
			entries = append(entries, rawTermPosting{termID: id, sentIdx: i, weight: freq * invNorm})
		}
	}

	numTerms := len(counts)
	offsets := sc.offsets
	if cap(offsets) < numTerms+1 {
		offsets = make([]int, numTerms+1)
	}
	offsets = offsets[:numTerms+1]
	totalShared := 0
	for id, c := range counts {
		offsets[id] = totalShared
		if c >= 2 {
			counts[id] = totalShared // reuse as CSR write cursor
			totalShared += c
		} else {
			counts[id] = -1 // singleton term cannot contribute to any pair
		}
	}
	offsets[numTerms] = totalShared
	sc.counts, sc.offsets, sc.entries = counts, offsets, entries
	if totalShared == 0 {
		return
	}

	postings := sc.postings
	if cap(postings) < totalShared {
		postings = make([]termPosting, totalShared)
	}
	postings = postings[:totalShared]
	for _, e := range entries {
		if pos := counts[e.termID]; pos >= 0 {
			postings[pos] = termPosting{sentIdx: e.sentIdx, weight: e.weight}
			counts[e.termID] = pos + 1
		}
	}
	sc.postings = postings

	// Entries were scanned in ascending sentence order, so each posting slice
	// has strictly increasing sentIdx and writes only to i < j.
	for id := 0; id < numTerms; id++ {
		start, end := offsets[id], offsets[id+1]
		if end-start < 2 {
			continue
		}
		p := postings[start:end]
		for a := 0; a < len(p)-1; a++ {
			wi := p[a].weight
			row := weights[p[a].sentIdx*n:]
			for b := a + 1; b < len(p); b++ {
				row[p[b].sentIdx] += wi * p[b].weight
			}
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
// Kept for test compatibility; the hot path uses cosineSimilarityFromTF.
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
