/*
Copyright 2025 vLLM Semantic Router.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package vectorstore

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"sort"
	"strings"
	"unicode"
)

// HybridSearcher is an optional interface that backends can implement
// to support hybrid search combining vector similarity with BM25 and
// n-gram text matching.
type HybridSearcher interface {
	HybridSearch(ctx context.Context, vectorStoreID string,
		query string, queryEmbedding []float32,
		topK int, threshold float32,
		filter map[string]interface{},
		config *HybridSearchConfig,
	) ([]SearchResult, error)
}

// LexicalSearcher is an optional interface of a backend that keeps a BM25
// index of its chunks and searches it without a query embedding, for a
// local knowledge base that recalls by bm25.
type LexicalSearcher interface {
	LexicalSearch(ctx context.Context, vectorStoreID, query string,
		topK int, threshold float32, filter map[string]interface{},
	) ([]SearchResult, error)
}

// ChunkLister is an optional interface of a backend that lists a
// collection's chunks, most recently inserted first, with how many it holds,
// for a judge that reads a small knowledge base whole.
type ChunkLister interface {
	ListChunks(ctx context.Context, vectorStoreID string, limit int, filter map[string]interface{}) ([]SearchResult, int, error)
}

// HybridSearchConfig configures hybrid search behavior.
type HybridSearchConfig struct {
	// Mode selects the score fusion method: "weighted" (default) or "rrf".
	Mode string `json:"mode,omitempty"`

	// Weights for weighted mode. Relative values; normalized to sum to 1.0.
	VectorWeight float64 `json:"vector_weight,omitempty"` // default 0.7
	BM25Weight   float64 `json:"bm25_weight,omitempty"`   // default 0.2
	NgramWeight  float64 `json:"ngram_weight,omitempty"`  // default 0.1

	// RRFConstant for RRF mode (default 60).
	RRFConstant int `json:"rrf_constant,omitempty"`

	// BM25K1 controls term frequency saturation (default 1.2).
	BM25K1 float64 `json:"bm25_k1,omitempty"`
	// BM25B controls document length normalization (default 0.75).
	BM25B float64 `json:"bm25_b,omitempty"`

	// NgramSize is the character n-gram size for Jaccard similarity (default 3).
	NgramSize int `json:"ngram_size,omitempty"`

	// bm25K1Explicit and bm25BExplicit record whether bm25_k1 and bm25_b
	// were present in the decoded request. Zero is a valid value for both
	// (k1 = 0 ignores term frequency, b = 0 turns off length normalization),
	// so applyDefaults must not replace an explicit zero with the default.
	bm25K1Explicit bool
	bm25BExplicit  bool
}

// UnmarshalJSON records whether bm25_k1 and bm25_b were given, so that an
// explicit zero is kept instead of being treated as an omitted field.
func (c *HybridSearchConfig) UnmarshalJSON(data []byte) error {
	type plain HybridSearchConfig
	var wire struct {
		plain
		BM25K1 *float64 `json:"bm25_k1"`
		BM25B  *float64 `json:"bm25_b"`
	}
	if err := json.Unmarshal(data, &wire); err != nil {
		return err
	}

	*c = HybridSearchConfig(wire.plain)
	c.bm25K1Explicit = wire.BM25K1 != nil
	c.bm25BExplicit = wire.BM25B != nil
	if wire.BM25K1 != nil {
		c.BM25K1 = *wire.BM25K1
	}
	if wire.BM25B != nil {
		c.BM25B = *wire.BM25B
	}
	return nil
}

// The BM25 parameters a query is scored with when its search sets none.
const (
	DefaultBM25K1 = 1.2
	DefaultBM25B  = 0.75
)

func (c *HybridSearchConfig) applyDefaults() {
	if c.Mode == "" {
		c.Mode = "weighted"
	}
	if c.VectorWeight == 0 && c.BM25Weight == 0 && c.NgramWeight == 0 {
		c.VectorWeight = 0.7
		c.BM25Weight = 0.2
		c.NgramWeight = 0.1
	}
	if c.RRFConstant <= 0 {
		c.RRFConstant = 60
	}
	if c.BM25K1 == 0 && !c.bm25K1Explicit {
		c.BM25K1 = DefaultBM25K1
	}
	if c.BM25B == 0 && !c.bm25BExplicit {
		c.BM25B = DefaultBM25B
	}
	if c.NgramSize <= 0 {
		c.NgramSize = 3
	}
}

// normalizedWeights returns vector, bm25, ngram weights that sum to 1.
func (c *HybridSearchConfig) normalizedWeights() (float64, float64, float64) {
	total := c.VectorWeight + c.BM25Weight + c.NgramWeight
	if total == 0 {
		return 1.0 / 3, 1.0 / 3, 1.0 / 3
	}
	return c.VectorWeight / total, c.BM25Weight / total, c.NgramWeight / total
}

// ---------------------------------------------------------------------------
// BM25 Index
// ---------------------------------------------------------------------------

type bm25Doc struct {
	chunkID string
	terms   map[string]int // term -> frequency
	length  int
}

// BM25Index is a pre-built inverted index that supports BM25 scoring
// with configurable k1/b parameters at query time.
type BM25Index struct {
	docs  []bm25Doc
	df    map[string]int // term -> document frequency
	avgDL float64
	n     int // total number of documents
}

// NewBM25Index builds a BM25 inverted index over the given chunks.
func NewBM25Index(chunks map[string]EmbeddedChunk) *BM25Index {
	idx := &BM25Index{
		docs: make([]bm25Doc, 0, len(chunks)),
		df:   make(map[string]int),
	}

	totalLen := 0
	for id, chunk := range chunks {
		tokens := tokenize(chunk.Content)
		tf := make(map[string]int, len(tokens))
		for _, t := range tokens {
			tf[t]++
		}
		idx.docs = append(idx.docs, bm25Doc{
			chunkID: id,
			terms:   tf,
			length:  len(tokens),
		})
		// Count each term once for this document; tf keys are already unique.
		for term := range tf {
			idx.df[term]++
		}
		totalLen += len(tokens)
	}

	idx.n = len(idx.docs)
	if idx.n > 0 {
		idx.avgDL = float64(totalLen) / float64(idx.n)
	}

	return idx
}

// Score returns BM25 scores for all documents against the query.
func (idx *BM25Index) Score(query string, k1, b float64) map[string]float64 {
	if idx.n == 0 {
		return nil
	}

	queryTerms := tokenize(query)
	if len(queryTerms) == 0 {
		return nil
	}

	// Pre-compute IDF for query terms only.
	idfCache := make(map[string]float64, len(queryTerms))
	for _, qt := range queryTerms {
		if _, ok := idfCache[qt]; ok {
			continue
		}
		n := float64(idx.df[qt])
		if n == 0 {
			idfCache[qt] = 0
			continue
		}
		idfCache[qt] = math.Log((float64(idx.n)-n+0.5)/(n+0.5) + 1)
	}

	scores := make(map[string]float64)
	for _, doc := range idx.docs {
		var score float64
		for _, qt := range queryTerms {
			idf := idfCache[qt]
			if idf == 0 {
				continue
			}
			tf := float64(doc.terms[qt])
			if tf == 0 {
				continue
			}
			num := tf * (k1 + 1)
			denom := tf + k1*(1-b+b*float64(doc.length)/idx.avgDL)
			score += idf * num / denom
		}
		if score > 0 {
			scores[doc.chunkID] = score
		}
	}

	return scores
}

// ---------------------------------------------------------------------------
// N-gram Index
// ---------------------------------------------------------------------------

// NgramIndex stores pre-computed character n-gram sets for Jaccard similarity.
type NgramIndex struct {
	chunkNgrams map[string]map[string]struct{}
	n           int
}

// NewNgramIndex builds an n-gram index over the given chunks.
func NewNgramIndex(chunks map[string]EmbeddedChunk, n int) *NgramIndex {
	idx := &NgramIndex{
		chunkNgrams: make(map[string]map[string]struct{}, len(chunks)),
		n:           n,
	}
	for id, chunk := range chunks {
		idx.chunkNgrams[id] = charNgrams(strings.ToLower(chunk.Content), n)
	}
	return idx
}

// Score returns Jaccard similarity in [0,1] for all chunks against the query.
func (idx *NgramIndex) Score(query string) map[string]float64 {
	if len(idx.chunkNgrams) == 0 {
		return nil
	}

	queryGrams := charNgrams(strings.ToLower(query), idx.n)
	if len(queryGrams) == 0 {
		return nil
	}

	scores := make(map[string]float64)
	for chunkID, docGrams := range idx.chunkNgrams {
		sim := jaccardSimilarity(queryGrams, docGrams)
		if sim > 0 {
			scores[chunkID] = sim
		}
	}
	return scores
}

// NgramN returns the n-gram size this index was built with.
func (idx *NgramIndex) NgramN() int {
	return idx.n
}

// ---------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------

// tokenize splits text into lowercase tokens on non-alphanumeric boundaries.
func tokenize(text string) []string {
	var tokens []string
	lower := strings.ToLower(text)
	start := -1
	for i, r := range lower {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			if start < 0 {
				start = i
			}
			continue
		}
		if start >= 0 {
			// Clone token slices so retained index terms do not pin the full lowercased chunk in memory.
			tokens = append(tokens, strings.Clone(lower[start:i]))
			start = -1
		}
	}
	if start >= 0 {
		tokens = append(tokens, strings.Clone(lower[start:]))
	}
	return tokens
}

// ---------------------------------------------------------------------------
// N-gram helpers
// ---------------------------------------------------------------------------

// charNgrams generates the set of character n-grams from text.
func charNgrams(text string, n int) map[string]struct{} {
	runes := []rune(text)
	if len(runes) < n {
		result := make(map[string]struct{})
		if len(runes) > 0 {
			result[string(runes)] = struct{}{}
		}
		return result
	}
	result := make(map[string]struct{}, len(runes)-n+1)
	for i := 0; i <= len(runes)-n; i++ {
		result[string(runes[i:i+n])] = struct{}{}
	}
	return result
}

// jaccardSimilarity computes |A ∩ B| / |A ∪ B|.
func jaccardSimilarity(a, b map[string]struct{}) float64 {
	if len(a) == 0 && len(b) == 0 {
		return 0
	}
	intersection := 0
	for k := range a {
		if _, ok := b[k]; ok {
			intersection++
		}
	}
	union := len(a) + len(b) - intersection
	if union == 0 {
		return 0
	}
	return float64(intersection) / float64(union)
}

// ---------------------------------------------------------------------------
// Score Fusion
// ---------------------------------------------------------------------------

// FusedChunk holds per-retriever scores for a single chunk.
type FusedChunk struct {
	ChunkID     string
	VectorScore float64
	BM25Score   float64
	NgramScore  float64
	FinalScore  float64
}

// FuseScores combines scores from vector, BM25, and n-gram retrievers
// using either weighted combination or Reciprocal Rank Fusion (RRF).
// Results are ordered by descending final score, then ascending chunk ID.
func FuseScores(
	vectorScores, bm25Scores, ngramScores map[string]float64,
	config *HybridSearchConfig,
) []FusedChunk {
	return fuseScoresWithTieBreak(vectorScores, bm25Scores, ngramScores, config, cmp.Less[string])
}

func fuseScoresWithTieBreak(
	vectorScores, bm25Scores, ngramScores map[string]float64,
	config *HybridSearchConfig,
	lessOnTie func(a, b string) bool,
) []FusedChunk {
	config.applyDefaults()

	all := make(map[string]*FusedChunk)
	for id, s := range vectorScores {
		all[id] = &FusedChunk{ChunkID: id, VectorScore: s}
	}
	for id, s := range bm25Scores {
		if fc, ok := all[id]; ok {
			fc.BM25Score = s
		} else {
			all[id] = &FusedChunk{ChunkID: id, BM25Score: s}
		}
	}
	for id, s := range ngramScores {
		if fc, ok := all[id]; ok {
			fc.NgramScore = s
		} else {
			all[id] = &FusedChunk{ChunkID: id, NgramScore: s}
		}
	}

	if config.Mode == "rrf" {
		fuseRRF(all, vectorScores, bm25Scores, ngramScores, config.RRFConstant)
	} else {
		fuseWeighted(all, config)
	}

	results := make([]FusedChunk, 0, len(all))
	for _, fc := range all {
		results = append(results, *fc)
	}
	sort.Slice(results, func(i, j int) bool {
		if results[i].FinalScore == results[j].FinalScore {
			return lessOnTie(results[i].ChunkID, results[j].ChunkID)
		}
		return results[i].FinalScore > results[j].FinalScore
	})
	return results
}

// fuseWeighted computes weighted sum with min-max normalization for BM25.
// Vector scores (cosine) and n-gram scores (Jaccard) are already in [0,1].
func fuseWeighted(all map[string]*FusedChunk, config *HybridSearchConfig) {
	wV, wB, wN := config.normalizedWeights()

	// Min-max normalize BM25 scores (they are unbounded).
	var bm25Min, bm25Max float64
	first := true
	for _, fc := range all {
		if fc.BM25Score == 0 {
			continue
		}
		if first {
			bm25Min, bm25Max = fc.BM25Score, fc.BM25Score
			first = false
		} else {
			if fc.BM25Score < bm25Min {
				bm25Min = fc.BM25Score
			}
			if fc.BM25Score > bm25Max {
				bm25Max = fc.BM25Score
			}
		}
	}
	bm25Range := bm25Max - bm25Min

	for _, fc := range all {
		normBM25 := 0.0
		// A zero BM25 score means this candidate had no lexical match. Keep
		// that missing signal at zero instead of applying the min-max formula
		// to it, which would make it negative when bm25Min is positive.
		if fc.BM25Score > 0 {
			if bm25Range > 0 {
				normBM25 = (fc.BM25Score - bm25Min) / bm25Range
			} else {
				normBM25 = 1.0
			}
		}
		fc.FinalScore = wV*fc.VectorScore + wB*normBM25 + wN*fc.NgramScore
	}
}

// fuseRRF applies Reciprocal Rank Fusion: score(d) = Σ_r 1/(k + rank_r(d)).
func fuseRRF(
	all map[string]*FusedChunk,
	vectorScores, bm25Scores, ngramScores map[string]float64,
	k int,
) {
	kf := float64(k)

	addRanks := func(scores map[string]float64) {
		if len(scores) == 0 {
			return
		}
		type entry struct {
			id    string
			score float64
		}
		sorted := make([]entry, 0, len(scores))
		for id, s := range scores {
			sorted = append(sorted, entry{id, s})
		}
		sort.Slice(sorted, func(i, j int) bool {
			return sorted[i].score > sorted[j].score
		})
		// Equal scores share the first position in their group (1, 1, 3).
		rank := 1
		for i, e := range sorted {
			if i > 0 && e.score != sorted[i-1].score {
				rank = i + 1
			}
			if fc, ok := all[e.id]; ok {
				fc.FinalScore += 1.0 / (kf + float64(rank))
			}
		}
	}

	addRanks(vectorScores)
	addRanks(bm25Scores)
	addRanks(ngramScores)
}

// ---------------------------------------------------------------------------
// Generic Hybrid Rerank (works with any VectorStoreBackend)
// ---------------------------------------------------------------------------

// rerankCandidateMultiplier controls how many extra candidates to fetch from
// the base vector search so that text-based re-ranking has a richer pool.
const rerankCandidateMultiplier = 4

// GenericHybridRerank performs hybrid search on any backend by re-ranking
// the results of the backend's existing vector Search method with BM25 and
// n-gram text scores. This is the fallback path for backends that do not
// implement HybridSearcher natively (e.g. Milvus, Llama Stack).
//
// Flow:
//  1. Call backend.Search with an expanded topK (4x) and threshold=0 to get
//     a broad candidate set from vector similarity.
//  2. Build ephemeral BM25 and n-gram indexes over the candidate contents.
//  3. Fuse the three score signals using the configured mode (weighted / RRF).
//  4. Apply the caller's threshold and topK to the fused results.
func GenericHybridRerank(
	ctx context.Context,
	backend VectorStoreBackend,
	vectorStoreID string,
	query string,
	queryEmbedding []float32,
	topK int,
	threshold float32,
	filter map[string]interface{},
	config *HybridSearchConfig,
) ([]SearchResult, error) {
	if config == nil {
		config = &HybridSearchConfig{}
	}
	config.applyDefaults()

	// Fetch an expanded candidate set from the base vector search. A non-positive
	// topK means unlimited results, so preserve that contract for candidate fetches.
	expandedTopK := 0
	if topK > 0 {
		expandedTopK = topK * rerankCandidateMultiplier
		if expandedTopK < 50 {
			expandedTopK = 50
		}
	}

	vectorResults, err := backend.Search(ctx, vectorStoreID, queryEmbedding,
		expandedTopK, 0, filter)
	if err != nil {
		return nil, fmt.Errorf("hybrid rerank: vector search failed: %w", err)
	}

	if len(vectorResults) == 0 {
		return vectorResults, nil
	}

	// Synthetic keys keep duplicate hits distinct but depend on the backend's order.
	pseudoChunks := make(map[string]EmbeddedChunk, len(vectorResults))
	vectorScores := make(map[string]float64, len(vectorResults))
	keyToIdx := make(map[string]int, len(vectorResults))

	for i, r := range vectorResults {
		key := fmt.Sprintf("_rr_%d", i)
		keyToIdx[key] = i
		pseudoChunks[key] = EmbeddedChunk{ID: key, Content: r.Content}
		vectorScores[key] = r.Score
	}

	// Score with BM25.
	bm25Idx := NewBM25Index(pseudoChunks)
	bm25Scores := bm25Idx.Score(query, config.BM25K1, config.BM25B)

	// Score with n-gram.
	ngramIdx := NewNgramIndex(pseudoChunks, config.NgramSize)
	ngramScores := ngramIdx.Score(query)

	// Some backends omit chunk indices. Use content to distinguish their hits.
	fused := fuseScoresWithTieBreak(vectorScores, bm25Scores, ngramScores, config, func(a, b string) bool {
		left, right := vectorResults[keyToIdx[a]], vectorResults[keyToIdx[b]]
		if left.FileID != right.FileID {
			return left.FileID < right.FileID
		}
		if left.ChunkIndex != right.ChunkIndex {
			return left.ChunkIndex < right.ChunkIndex
		}
		if left.Content != right.Content {
			return left.Content < right.Content
		}
		return left.Filename < right.Filename
	})

	resultCapacity := topK
	if resultCapacity < 0 {
		resultCapacity = 0
	}
	results := make([]SearchResult, 0, resultCapacity)
	for _, fc := range fused {
		if fc.FinalScore < float64(threshold) {
			continue
		}
		origIdx, ok := keyToIdx[fc.ChunkID]
		if !ok {
			continue
		}
		orig := vectorResults[origIdx]
		vs := fc.VectorScore
		bs := fc.BM25Score
		ns := fc.NgramScore
		results = append(results, SearchResult{
			FileID:      orig.FileID,
			Filename:    orig.Filename,
			Content:     orig.Content,
			Score:       fc.FinalScore,
			ChunkIndex:  orig.ChunkIndex,
			VectorScore: &vs,
			BM25Score:   &bs,
			NgramScore:  &ns,
		})
		if topK > 0 && len(results) >= topK {
			break
		}
	}

	return results, nil
}
