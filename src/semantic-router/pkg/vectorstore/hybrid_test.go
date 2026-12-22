package vectorstore

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"sync"
	"testing"
)

// ---------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------

func TestTokenize(t *testing.T) {
	tests := []struct {
		input string
		want  []string
	}{
		{"Hello World", []string{"hello", "world"}},
		{"BM25-scoring is great!", []string{"bm25", "scoring", "is", "great"}},
		{"", nil},
		{"  spaces  ", []string{"spaces"}},
		{"CamelCase123", []string{"camelcase123"}},
	}
	for _, tt := range tests {
		got := tokenize(tt.input)
		if len(got) != len(tt.want) {
			t.Errorf("tokenize(%q) = %v, want %v", tt.input, got, tt.want)
			continue
		}
		for i := range got {
			if got[i] != tt.want[i] {
				t.Errorf("tokenize(%q)[%d] = %q, want %q", tt.input, i, got[i], tt.want[i])
			}
		}
	}
}

// ---------------------------------------------------------------------------
// N-gram helpers
// ---------------------------------------------------------------------------

func TestCharNgrams(t *testing.T) {
	ngrams := charNgrams("world", 3)
	expected := map[string]struct{}{
		"wor": {}, "orl": {}, "rld": {},
	}
	if len(ngrams) != len(expected) {
		t.Fatalf("charNgrams(world, 3) produced %d ngrams, want %d", len(ngrams), len(expected))
	}
	for k := range expected {
		if _, ok := ngrams[k]; !ok {
			t.Errorf("missing expected n-gram %q", k)
		}
	}
}

func TestCharNgramsShorterThanN(t *testing.T) {
	ngrams := charNgrams("ab", 3)
	if len(ngrams) != 1 {
		t.Fatalf("expected 1 n-gram for text shorter than n, got %d", len(ngrams))
	}
	if _, ok := ngrams["ab"]; !ok {
		t.Errorf("expected n-gram 'ab' for text shorter than n")
	}
}

func TestJaccardSimilarity(t *testing.T) {
	a := map[string]struct{}{"a": {}, "b": {}, "c": {}}
	b := map[string]struct{}{"b": {}, "c": {}, "d": {}}
	got := jaccardSimilarity(a, b)
	// intersection = {b, c} = 2, union = {a, b, c, d} = 4 -> 0.5
	if math.Abs(got-0.5) > 1e-9 {
		t.Errorf("jaccardSimilarity = %f, want 0.5", got)
	}
}

func TestJaccardIdentical(t *testing.T) {
	a := map[string]struct{}{"x": {}, "y": {}}
	got := jaccardSimilarity(a, a)
	if math.Abs(got-1.0) > 1e-9 {
		t.Errorf("jaccardSimilarity(identical) = %f, want 1.0", got)
	}
}

func TestJaccardDisjoint(t *testing.T) {
	a := map[string]struct{}{"a": {}}
	b := map[string]struct{}{"z": {}}
	got := jaccardSimilarity(a, b)
	if got != 0 {
		t.Errorf("jaccardSimilarity(disjoint) = %f, want 0", got)
	}
}

// ---------------------------------------------------------------------------
// BM25 Index
// ---------------------------------------------------------------------------

func makeTestChunks() map[string]EmbeddedChunk {
	return map[string]EmbeddedChunk{
		"c1": {ID: "c1", Content: "the quick brown fox jumps over the lazy dog", Embedding: []float32{1, 0, 0}},
		"c2": {ID: "c2", Content: "machine learning and deep learning are subfields of artificial intelligence", Embedding: []float32{0, 1, 0}},
		"c3": {ID: "c3", Content: "the fox is quick and brown", Embedding: []float32{0.5, 0.5, 0}},
	}
}

func TestBM25Index_BasicScoring(t *testing.T) {
	chunks := makeTestChunks()
	idx := NewBM25Index(chunks)

	scores := idx.Score("quick brown fox", 1.2, 0.75)
	if len(scores) == 0 {
		t.Fatal("expected BM25 scores for matching query")
	}

	// "quick brown fox" should match c1 and c3, not c2
	if _, ok := scores["c2"]; ok {
		t.Errorf("c2 should not match 'quick brown fox'")
	}
	if scores["c1"] == 0 {
		t.Errorf("c1 should have non-zero BM25 score for 'quick brown fox'")
	}
	if scores["c3"] == 0 {
		t.Errorf("c3 should have non-zero BM25 score for 'quick brown fox'")
	}
}

func TestHybridSearchConfig_ExplicitZeroBM25Params(t *testing.T) {
	tests := []struct {
		name   string
		body   string
		wantK1 float64
		wantB  float64
	}{
		{name: "omitted", body: `{}`, wantK1: DefaultBM25K1, wantB: DefaultBM25B},
		{name: "explicit zero", body: `{"bm25_k1":0,"bm25_b":0}`, wantK1: 0, wantB: 0},
		{name: "only b zero", body: `{"bm25_b":0}`, wantK1: DefaultBM25K1, wantB: 0},
		{name: "explicit values", body: `{"bm25_k1":2,"bm25_b":0.5}`, wantK1: 2, wantB: 0.5},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var cfg HybridSearchConfig
			if err := json.Unmarshal([]byte(tt.body), &cfg); err != nil {
				t.Fatalf("unmarshal: %v", err)
			}
			cfg.applyDefaults()
			if cfg.BM25K1 != tt.wantK1 || cfg.BM25B != tt.wantB {
				t.Errorf("k1=%v b=%v, want k1=%v b=%v", cfg.BM25K1, cfg.BM25B, tt.wantK1, tt.wantB)
			}
		})
	}
}

func TestHybridSearchConfig_UnmarshalKeepsOtherFields(t *testing.T) {
	var cfg HybridSearchConfig
	body := `{"mode":"rrf","vector_weight":0.5,"bm25_weight":0.3,"ngram_weight":0.2,"rrf_constant":10,"ngram_size":4}`
	if err := json.Unmarshal([]byte(body), &cfg); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if cfg.Mode != "rrf" || cfg.VectorWeight != 0.5 || cfg.BM25Weight != 0.3 ||
		cfg.NgramWeight != 0.2 || cfg.RRFConstant != 10 || cfg.NgramSize != 4 {
		t.Errorf("unexpected config after unmarshal: %+v", cfg)
	}
}

func TestMemoryBackend_HybridSearchHonorsExplicitZeroK1(t *testing.T) {
	var cfg HybridSearchConfig
	if err := json.Unmarshal([]byte(`{"bm25_weight":1,"bm25_k1":0,"bm25_b":0}`), &cfg); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	b := NewMemoryBackend(MemoryBackendConfig{})
	ctx := context.Background()
	if err := b.CreateCollection(ctx, "vs", 2); err != nil {
		t.Fatal(err)
	}
	if err := b.InsertChunks(ctx, "vs", []EmbeddedChunk{
		{ID: "short", FileID: "f1", Content: "refund policy", Embedding: []float32{1, 0}},
		{ID: "long", FileID: "f2", Content: "refund policy refund policy for orders shipped outside the country", Embedding: []float32{1, 0}},
	}); err != nil {
		t.Fatal(err)
	}

	res, err := b.HybridSearch(ctx, "vs", "refund", []float32{1, 0}, 10, 0, nil, &cfg)
	if err != nil {
		t.Fatal(err)
	}
	if len(res) != 2 || res[0].BM25Score == nil || res[1].BM25Score == nil {
		t.Fatalf("expected two results with BM25 scores, got %+v", res)
	}
	// With k1 = 0 a term counts once however often it repeats, and with
	// b = 0 chunk length does not matter, so both chunks score the same.
	if math.Abs(*res[0].BM25Score-*res[1].BM25Score) > 1e-12 {
		t.Errorf("BM25 scores differ with k1=0, b=0: %v vs %v", *res[0].BM25Score, *res[1].BM25Score)
	}
}

func TestBM25Index_NoMatch(t *testing.T) {
	chunks := makeTestChunks()
	idx := NewBM25Index(chunks)

	scores := idx.Score("quantum computing", 1.2, 0.75)
	if len(scores) != 0 {
		t.Errorf("expected no BM25 matches for unrelated query, got %d", len(scores))
	}
}

func TestBM25Index_EmptyIndex(t *testing.T) {
	idx := NewBM25Index(map[string]EmbeddedChunk{})
	scores := idx.Score("anything", 1.2, 0.75)
	if scores != nil {
		t.Errorf("expected nil scores for empty index")
	}
}

func TestBM25Index_EmptyQuery(t *testing.T) {
	chunks := makeTestChunks()
	idx := NewBM25Index(chunks)
	scores := idx.Score("", 1.2, 0.75)
	if scores != nil {
		t.Errorf("expected nil scores for empty query")
	}
}

// ---------------------------------------------------------------------------
// N-gram Index
// ---------------------------------------------------------------------------

func TestNgramIndex_BasicScoring(t *testing.T) {
	chunks := makeTestChunks()
	idx := NewNgramIndex(chunks, 3)

	scores := idx.Score("quick brown fox")
	if len(scores) == 0 {
		t.Fatal("expected n-gram scores for overlapping query")
	}

	// c1 ("the quick brown fox...") and c3 ("the fox is quick and brown")
	// should have higher similarity than c2 (machine learning)
	if scores["c1"] <= scores["c2"] {
		t.Errorf("c1 (%f) should score higher than c2 (%f) for 'quick brown fox'",
			scores["c1"], scores["c2"])
	}
}

func TestNgramIndex_NgramN(t *testing.T) {
	chunks := makeTestChunks()
	idx := NewNgramIndex(chunks, 4)
	if idx.NgramN() != 4 {
		t.Errorf("NgramN() = %d, want 4", idx.NgramN())
	}
}

// ---------------------------------------------------------------------------
// Score Fusion
// ---------------------------------------------------------------------------

func TestFuseScores_Weighted(t *testing.T) {
	vectorScores := map[string]float64{"a": 0.9, "b": 0.5, "c": 0.3}
	bm25Scores := map[string]float64{"a": 2.0, "b": 4.0, "d": 1.0}
	ngramScores := map[string]float64{"a": 0.8, "c": 0.6}

	config := &HybridSearchConfig{
		Mode:         "weighted",
		VectorWeight: 0.5,
		BM25Weight:   0.3,
		NgramWeight:  0.2,
	}

	results := FuseScores(vectorScores, bm25Scores, ngramScores, config)
	if len(results) == 0 {
		t.Fatal("expected fused results")
	}

	// All 4 unique IDs should be present.
	if len(results) != 4 {
		t.Errorf("expected 4 fused results, got %d", len(results))
	}

	// Results should be sorted by FinalScore descending.
	for i := 1; i < len(results); i++ {
		if results[i].FinalScore > results[i-1].FinalScore {
			t.Errorf("results not sorted: [%d]=%f > [%d]=%f",
				i, results[i].FinalScore, i-1, results[i-1].FinalScore)
		}
	}
}

func TestFuseScores_WeightedMissingBM25StaysAtZero(t *testing.T) {
	results := FuseScores(
		map[string]float64{"vector-only": 0.9},
		map[string]float64{"lexical-low": 1.0, "lexical-high": 3.0},
		nil,
		&HybridSearchConfig{
			Mode:         "weighted",
			VectorWeight: 0,
			BM25Weight:   1,
			NgramWeight:  0,
		},
	)

	found := false
	for _, result := range results {
		if result.ChunkID != "vector-only" {
			continue
		}
		found = true
		if result.FinalScore != 0 {
			t.Fatalf("missing BM25 score = %f, want 0", result.FinalScore)
		}
	}
	if !found {
		t.Fatal("vector-only result was not returned")
	}
}

func TestFuseScores_WeightedWeakestBM25MatchKeepsCredit(t *testing.T) {
	results := FuseScores(
		map[string]float64{"vector-only": 0.9},
		map[string]float64{"lexical-low": 1.0, "lexical-high": 4.0},
		nil,
		&HybridSearchConfig{Mode: "weighted", BM25Weight: 1},
	)

	scores := make(map[string]float64, len(results))
	for _, result := range results {
		scores[result.ChunkID] = result.FinalScore
	}
	if got := scores["lexical-high"]; math.Abs(got-1) > 1e-12 {
		t.Errorf("lexical-high = %f, want 1", got)
	}
	if got := scores["lexical-low"]; math.Abs(got-0.25) > 1e-12 {
		t.Errorf("lexical-low = %f, want 0.25", got)
	}
	if got := scores["vector-only"]; got != 0 {
		t.Errorf("vector-only = %f, want 0", got)
	}
}

func TestMemoryBackend_HybridSearchRanksEveryLexicalMatchAboveNonMatches(t *testing.T) {
	b := NewMemoryBackend(MemoryBackendConfig{})
	ctx := context.Background()
	if err := b.CreateCollection(ctx, "vs", 2); err != nil {
		t.Fatal(err)
	}
	if err := b.InsertChunks(ctx, "vs", []EmbeddedChunk{
		{ID: "a", FileID: "refund-short", Content: "refund policy", Embedding: []float32{1, 0}},
		{ID: "b", FileID: "refund-long", Content: "our refund policy covers orders shipped outside the country after the holiday season", Embedding: []float32{1, 0}},
		{ID: "c", FileID: "shipping", Content: "shipping times for domestic orders", Embedding: []float32{1, 0}},
	}); err != nil {
		t.Fatal(err)
	}

	// Map iteration order varies, so repeat the search to catch a tie with
	// the chunk that has no lexical match.
	for i := 0; i < 50; i++ {
		res, err := b.HybridSearch(ctx, "vs", "refund", []float32{1, 0}, 2, 0, nil, &HybridSearchConfig{BM25Weight: 1})
		if err != nil {
			t.Fatal(err)
		}
		if len(res) != 2 || res[0].FileID != "refund-short" || res[1].FileID != "refund-long" {
			got := make([]string, len(res))
			for j, r := range res {
				got[j] = r.FileID
			}
			t.Fatalf("search %d returned %v, want [refund-short refund-long]", i, got)
		}
	}
}

func TestFuseScores_RRF(t *testing.T) {
	vectorScores := map[string]float64{"a": 0.9, "b": 0.5}
	bm25Scores := map[string]float64{"b": 3.0, "a": 1.0}
	ngramScores := map[string]float64{"a": 0.7}

	config := &HybridSearchConfig{
		Mode:        "rrf",
		RRFConstant: 60,
	}

	results := FuseScores(vectorScores, bm25Scores, ngramScores, config)
	if len(results) != 2 {
		t.Fatalf("expected 2 fused results, got %d", len(results))
	}

	// "a" is rank 1 in vector (1/(60+1)), rank 2 in bm25 (1/(60+2)), rank 1 in ngram (1/(60+1))
	// "b" is rank 2 in vector (1/(60+2)), rank 1 in bm25 (1/(60+1)), no ngram score
	// "a" should have higher fused score due to appearing in all 3 retrievers
	aScore, bScore := 0.0, 0.0
	for _, r := range results {
		if r.ChunkID == "a" {
			aScore = r.FinalScore
		}
		if r.ChunkID == "b" {
			bScore = r.FinalScore
		}
	}
	if aScore <= bScore {
		t.Errorf("'a' (%f) should rank above 'b' (%f) in RRF", aScore, bScore)
	}
}

func TestFuseScores_RRFTies(t *testing.T) {
	cfg := &HybridSearchConfig{Mode: "rrf", RRFConstant: 10}
	for _, ids := range [][]string{{"a", "b", "c"}, {"c", "b", "a"}} {
		scores := make(map[string]float64)
		for _, id := range ids {
			scores[id] = 1
		}
		scores["c"] = 0.5
		// Each retriever gives a and b rank 1, leaving c at rank 3.
		got := FuseScores(scores, scores, scores, cfg)
		if len(got) != 3 || got[0].ChunkID != "a" || got[1].ChunkID != "b" || got[2].ChunkID != "c" {
			t.Fatalf("insertion order %v: want a, b, c, got %+v", ids, got)
		}
		for i, want := range []float64{3.0 / 11, 3.0 / 11, 3.0 / 13} {
			if math.Abs(got[i].FinalScore-want) > 1e-12 {
				t.Fatalf("%s: got %v, want %v", got[i].ChunkID, got[i].FinalScore, want)
			}
		}
	}

	// Opposite rankings tie only after fusion.
	got := FuseScores(map[string]float64{"b": 2, "a": 1}, map[string]float64{"a": 2, "b": 1}, nil, cfg)
	if len(got) != 2 || got[0].ChunkID != "a" || got[1].ChunkID != "b" || got[0].FinalScore != got[1].FinalScore {
		t.Fatalf("want equal scores ordered by ID, got %+v", got)
	}
}

func TestFuseScores_DefaultConfig(t *testing.T) {
	config := &HybridSearchConfig{}
	config.applyDefaults()
	if config.Mode != "weighted" {
		t.Errorf("default mode should be 'weighted', got %q", config.Mode)
	}
	wV, wB, wN := config.normalizedWeights()
	sum := wV + wB + wN
	if math.Abs(sum-1.0) > 1e-9 {
		t.Errorf("normalized weights should sum to 1.0, got %f", sum)
	}
}

func TestFuseScores_NilConfigUsesDefaults(t *testing.T) {
	vectorScores := map[string]float64{"a": 0.9, "b": 0.5}
	bm25Scores := map[string]float64{"b": 3.0, "a": 1.0}
	ngramScores := map[string]float64{"a": 0.7}

	gotNil := FuseScores(vectorScores, bm25Scores, ngramScores, nil)
	gotZero := FuseScores(vectorScores, bm25Scores, ngramScores, &HybridSearchConfig{})
	if len(gotNil) != len(gotZero) || len(gotNil) != 2 {
		t.Fatalf("expected 2 fused results, got nil=%d zero=%d", len(gotNil), len(gotZero))
	}
	for i := range gotNil {
		if gotNil[i] != gotZero[i] {
			t.Fatalf("result[%d] mismatch: nil=%+v zero=%+v", i, gotNil[i], gotZero[i])
		}
	}
}

func TestHybridSearch_DoesNotMutateSharedConfigConcurrently(t *testing.T) {
	backend := NewMemoryBackend(MemoryBackendConfig{})
	ctx := context.Background()
	if err := backend.CreateCollection(ctx, "vs_shared_cfg", 2); err != nil {
		t.Fatalf("CreateCollection: %v", err)
	}
	chunks := []EmbeddedChunk{
		{ID: "c1", FileID: "f1", Content: "quick brown fox", Embedding: []float32{1, 0}},
		{ID: "c2", FileID: "f1", Content: "lazy brown dog", Embedding: []float32{0.5, 0.5}},
	}
	if err := backend.InsertChunks(ctx, "vs_shared_cfg", chunks); err != nil {
		t.Fatalf("InsertChunks: %v", err)
	}

	sharedCfg := &HybridSearchConfig{}
	var wg sync.WaitGroup
	errCh := make(chan error, 16)
	for range 8 {
		wg.Add(2)
		go func() {
			defer wg.Done()
			res, err := backend.HybridSearch(ctx, "vs_shared_cfg", "quick fox", []float32{1, 0}, 2, 0, nil, sharedCfg)
			if err != nil {
				errCh <- err
				return
			}
			if len(res) == 0 {
				errCh <- fmt.Errorf("HybridSearch returned no results")
			}
		}()
		go func() {
			defer wg.Done()
			res, err := GenericHybridRerank(ctx, backend, "vs_shared_cfg", "quick fox", []float32{1, 0}, 2, 0, nil, sharedCfg)
			if err != nil {
				errCh <- err
				return
			}
			if len(res) == 0 {
				errCh <- fmt.Errorf("GenericHybridRerank returned no results")
			}
		}()
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatal(err)
	}
	if *sharedCfg != (HybridSearchConfig{}) {
		t.Fatalf("caller HybridSearchConfig was mutated: %+v", *sharedCfg)
	}
}

// ---------------------------------------------------------------------------
// Memory Backend HybridSearch integration
// ---------------------------------------------------------------------------

func TestMemoryBackend_HybridSearch(t *testing.T) {
	backend := NewMemoryBackend(MemoryBackendConfig{})
	ctx := context.Background()

	if err := backend.CreateCollection(ctx, "vs1", 3); err != nil {
		t.Fatalf("CreateCollection: %v", err)
	}

	chunks := []EmbeddedChunk{
		{ID: "c1", FileID: "f1", Filename: "doc1.txt", Content: "the quick brown fox jumps over the lazy dog", Embedding: []float32{0.9, 0.1, 0.0}, ChunkIndex: 0},
		{ID: "c2", FileID: "f1", Filename: "doc1.txt", Content: "machine learning and deep learning for artificial intelligence", Embedding: []float32{0.1, 0.9, 0.0}, ChunkIndex: 1},
		{ID: "c3", FileID: "f2", Filename: "doc2.txt", Content: "the quick fox is brown and fast", Embedding: []float32{0.8, 0.2, 0.0}, ChunkIndex: 0},
	}
	if err := backend.InsertChunks(ctx, "vs1", chunks); err != nil {
		t.Fatalf("InsertChunks: %v", err)
	}

	config := &HybridSearchConfig{
		Mode:         "weighted",
		VectorWeight: 0.5,
		BM25Weight:   0.3,
		NgramWeight:  0.2,
	}

	// Query embedding is close to c1/c3 (fox documents)
	queryEmbedding := []float32{0.85, 0.15, 0.0}
	results, err := backend.HybridSearch(ctx, "vs1", "quick brown fox", queryEmbedding, 10, 0, nil, config)
	if err != nil {
		t.Fatalf("HybridSearch: %v", err)
	}

	if len(results) == 0 {
		t.Fatal("expected hybrid search results")
	}

	// c1 and c3 should rank above c2 (both vector and text match "quick brown fox")
	for _, r := range results {
		if r.VectorScore == nil || r.BM25Score == nil || r.NgramScore == nil {
			t.Errorf("component scores should be populated for chunk %s", r.FileID)
		}
	}

	// Top result should be c1 or c3 (both have strong vector and text signals)
	top := results[0]
	if top.Content != chunks[0].Content && top.Content != chunks[2].Content {
		t.Errorf("top result should be a fox document, got %q", top.Content)
	}
}

func TestMemoryBackend_HybridSearch_RRF(t *testing.T) {
	backend := NewMemoryBackend(MemoryBackendConfig{})
	ctx := context.Background()

	if err := backend.CreateCollection(ctx, "vs1", 3); err != nil {
		t.Fatalf("CreateCollection: %v", err)
	}

	chunks := []EmbeddedChunk{
		{ID: "c1", FileID: "f1", Filename: "a.txt", Content: "alpha beta gamma", Embedding: []float32{1, 0, 0}, ChunkIndex: 0},
		{ID: "c2", FileID: "f1", Filename: "a.txt", Content: "delta epsilon zeta", Embedding: []float32{0, 1, 0}, ChunkIndex: 1},
	}
	if err := backend.InsertChunks(ctx, "vs1", chunks); err != nil {
		t.Fatalf("InsertChunks: %v", err)
	}

	config := &HybridSearchConfig{Mode: "rrf"}
	queryEmb := []float32{0.9, 0.1, 0.0}

	results, err := backend.HybridSearch(ctx, "vs1", "alpha beta", queryEmb, 10, 0, nil, config)
	if err != nil {
		t.Fatalf("HybridSearch RRF: %v", err)
	}

	if len(results) < 1 {
		t.Fatal("expected at least one result")
	}

	// c1 should rank first (matches both vector and text)
	if results[0].Content != "alpha beta gamma" {
		t.Errorf("expected c1 first in RRF, got %q", results[0].Content)
	}
}

func TestHybridSearch_RRFTiesAtCutoff(t *testing.T) {
	ctx := context.Background()
	backend := NewMemoryBackend(MemoryBackendConfig{})
	if err := backend.CreateCollection(ctx, "vs1", 3); err != nil {
		t.Fatal(err)
	}
	vector := []float32{1, 0, 0}
	chunks := []EmbeddedChunk{
		{ID: "c", FileID: "f", ChunkIndex: 10, Content: "c", Embedding: vector},
		{ID: "b", FileID: "f", Content: "b", Embedding: vector},
		{ID: "a", FileID: "f", Content: "a", Embedding: vector},
	}
	if err := backend.InsertChunks(ctx, "vs1", chunks); err != nil {
		t.Fatal(err)
	}
	cfg := &HybridSearchConfig{Mode: "rrf"}
	// The threshold falls between the contributions of ranks 1 and 2.
	for range 20 {
		native, err := backend.HybridSearch(ctx, "vs1", "xyz", vector, 2, 0.0163, nil, cfg)
		if err != nil {
			t.Fatal(err)
		}
		generic, err := GenericHybridRerank(ctx, backend, "vs1", "xyz", vector, 2, 0.0163, nil, cfg)
		if err != nil {
			t.Fatal(err)
		}
		for path, got := range map[string][]SearchResult{"native": native, "generic": generic} {
			if len(got) != 2 || got[0].Content != "a" || got[1].Content != "b" {
				t.Fatalf("%s: want a and b above threshold, got %+v", path, got)
			}
		}
	}
}

func TestMemoryBackend_HybridSearch_FileFilter(t *testing.T) {
	backend := NewMemoryBackend(MemoryBackendConfig{})
	ctx := context.Background()

	if err := backend.CreateCollection(ctx, "vs1", 3); err != nil {
		t.Fatalf("CreateCollection: %v", err)
	}

	chunks := []EmbeddedChunk{
		{ID: "c1", FileID: "f1", Filename: "a.txt", Content: "hello world", Embedding: []float32{1, 0, 0}, ChunkIndex: 0},
		{ID: "c2", FileID: "f2", Filename: "b.txt", Content: "hello world", Embedding: []float32{1, 0, 0}, ChunkIndex: 0},
	}
	if err := backend.InsertChunks(ctx, "vs1", chunks); err != nil {
		t.Fatalf("InsertChunks: %v", err)
	}

	config := &HybridSearchConfig{Mode: "weighted"}
	filter := map[string]interface{}{"file_id": "f1"}
	queryEmb := []float32{1, 0, 0}

	results, err := backend.HybridSearch(ctx, "vs1", "hello", queryEmb, 10, 0, filter, config)
	if err != nil {
		t.Fatalf("HybridSearch with filter: %v", err)
	}

	if len(results) != 1 {
		t.Fatalf("expected 1 result with file_id filter, got %d", len(results))
	}
	if results[0].FileID != "f1" {
		t.Errorf("expected file_id=f1, got %s", results[0].FileID)
	}
}

func TestMemoryBackend_HybridSearch_CollectionNotFound(t *testing.T) {
	backend := NewMemoryBackend(MemoryBackendConfig{})
	ctx := context.Background()

	config := &HybridSearchConfig{}
	_, err := backend.HybridSearch(ctx, "nonexistent", "query", []float32{1}, 10, 0, nil, config)
	if err == nil {
		t.Error("expected error for nonexistent collection")
	}
}

func TestMemoryBackend_HybridSearch_IndexRebuildOnDelete(t *testing.T) {
	backend := NewMemoryBackend(MemoryBackendConfig{})
	ctx := context.Background()

	if err := backend.CreateCollection(ctx, "vs1", 3); err != nil {
		t.Fatalf("CreateCollection: %v", err)
	}

	chunks := []EmbeddedChunk{
		{ID: "c1", FileID: "f1", Filename: "a.txt", Content: "unique keyword alpha", Embedding: []float32{1, 0, 0}, ChunkIndex: 0},
		{ID: "c2", FileID: "f2", Filename: "b.txt", Content: "different topic beta", Embedding: []float32{0, 1, 0}, ChunkIndex: 0},
	}
	if err := backend.InsertChunks(ctx, "vs1", chunks); err != nil {
		t.Fatalf("InsertChunks: %v", err)
	}

	// Delete file f1
	if err := backend.DeleteByFileID(ctx, "vs1", "f1"); err != nil {
		t.Fatalf("DeleteByFileID: %v", err)
	}

	config := &HybridSearchConfig{Mode: "weighted"}
	queryEmb := []float32{1, 0, 0}

	results, err := backend.HybridSearch(ctx, "vs1", "unique keyword alpha", queryEmb, 10, 0, nil, config)
	if err != nil {
		t.Fatalf("HybridSearch after delete: %v", err)
	}

	for _, r := range results {
		if r.FileID == "f1" {
			t.Error("deleted file should not appear in search results")
		}
	}
}

// ---------------------------------------------------------------------------
// GenericHybridRerank (works with any VectorStoreBackend)
// ---------------------------------------------------------------------------

func TestGenericHybridRerank_Weighted(t *testing.T) {
	backend := NewMemoryBackend(MemoryBackendConfig{})
	ctx := context.Background()

	if err := backend.CreateCollection(ctx, "vs1", 3); err != nil {
		t.Fatalf("CreateCollection: %v", err)
	}

	chunks := []EmbeddedChunk{
		{ID: "c1", FileID: "f1", Filename: "a.txt", Content: "the quick brown fox jumps over the lazy dog", Embedding: []float32{0.9, 0.1, 0.0}, ChunkIndex: 0},
		{ID: "c2", FileID: "f1", Filename: "a.txt", Content: "machine learning and deep learning", Embedding: []float32{0.1, 0.9, 0.0}, ChunkIndex: 1},
		{ID: "c3", FileID: "f2", Filename: "b.txt", Content: "the quick fox is brown and fast", Embedding: []float32{0.8, 0.2, 0.0}, ChunkIndex: 0},
	}
	if err := backend.InsertChunks(ctx, "vs1", chunks); err != nil {
		t.Fatalf("InsertChunks: %v", err)
	}

	config := &HybridSearchConfig{
		Mode:         "weighted",
		VectorWeight: 0.5,
		BM25Weight:   0.3,
		NgramWeight:  0.2,
	}

	queryEmb := []float32{0.85, 0.15, 0.0}
	results, err := GenericHybridRerank(ctx, backend, "vs1", "quick brown fox", queryEmb, 10, 0, nil, config)
	if err != nil {
		t.Fatalf("GenericHybridRerank: %v", err)
	}

	if len(results) == 0 {
		t.Fatal("expected results from generic hybrid rerank")
	}

	// All results should have component scores populated.
	for i, r := range results {
		if r.VectorScore == nil || r.BM25Score == nil || r.NgramScore == nil {
			t.Errorf("result[%d]: component scores should be populated", i)
		}
	}

	// "quick brown fox" documents should rank above machine learning.
	top := results[0]
	if top.Content != chunks[0].Content && top.Content != chunks[2].Content {
		t.Errorf("top result should match fox query, got %q", top.Content)
	}
}

func TestGenericHybridRerank_RRF(t *testing.T) {
	backend := NewMemoryBackend(MemoryBackendConfig{})
	ctx := context.Background()

	if err := backend.CreateCollection(ctx, "vs1", 3); err != nil {
		t.Fatalf("CreateCollection: %v", err)
	}

	chunks := []EmbeddedChunk{
		{ID: "c1", FileID: "f1", Filename: "a.txt", Content: "alpha beta gamma", Embedding: []float32{1, 0, 0}, ChunkIndex: 0},
		{ID: "c2", FileID: "f1", Filename: "a.txt", Content: "delta epsilon zeta", Embedding: []float32{0, 1, 0}, ChunkIndex: 1},
	}
	if err := backend.InsertChunks(ctx, "vs1", chunks); err != nil {
		t.Fatalf("InsertChunks: %v", err)
	}

	config := &HybridSearchConfig{Mode: "rrf"}
	queryEmb := []float32{0.9, 0.1, 0.0}

	results, err := GenericHybridRerank(ctx, backend, "vs1", "alpha beta", queryEmb, 10, 0, nil, config)
	if err != nil {
		t.Fatalf("GenericHybridRerank RRF: %v", err)
	}

	if len(results) < 1 {
		t.Fatal("expected at least one result")
	}

	// c1 matches both vector and text signals.
	if results[0].Content != "alpha beta gamma" {
		t.Errorf("expected c1 first, got %q", results[0].Content)
	}
}

func TestGenericHybridRerank_Threshold(t *testing.T) {
	backend := NewMemoryBackend(MemoryBackendConfig{})
	ctx := context.Background()

	if err := backend.CreateCollection(ctx, "vs1", 3); err != nil {
		t.Fatalf("CreateCollection: %v", err)
	}

	chunks := []EmbeddedChunk{
		{ID: "c1", FileID: "f1", Filename: "a.txt", Content: "hello world", Embedding: []float32{1, 0, 0}, ChunkIndex: 0},
		{ID: "c2", FileID: "f1", Filename: "a.txt", Content: "goodbye moon", Embedding: []float32{0, 0.01, 0}, ChunkIndex: 1},
	}
	if err := backend.InsertChunks(ctx, "vs1", chunks); err != nil {
		t.Fatalf("InsertChunks: %v", err)
	}

	config := &HybridSearchConfig{Mode: "weighted"}
	queryEmb := []float32{1, 0, 0}

	// High threshold should filter out the weakly matching c2.
	results, err := GenericHybridRerank(ctx, backend, "vs1", "hello", queryEmb, 10, 0.5, nil, config)
	if err != nil {
		t.Fatalf("GenericHybridRerank threshold: %v", err)
	}

	for _, r := range results {
		if r.Score < 0.5 {
			t.Errorf("result with score %f should have been filtered by threshold 0.5", r.Score)
		}
	}
}

func TestGenericHybridRerank_TopK(t *testing.T) {
	backend := NewMemoryBackend(MemoryBackendConfig{})
	ctx := context.Background()

	if err := backend.CreateCollection(ctx, "vs1", 3); err != nil {
		t.Fatalf("CreateCollection: %v", err)
	}

	chunks := []EmbeddedChunk{
		{ID: "c1", FileID: "f1", Filename: "a.txt", Content: "alpha one", Embedding: []float32{0.9, 0.1, 0.0}, ChunkIndex: 0},
		{ID: "c2", FileID: "f1", Filename: "a.txt", Content: "alpha two", Embedding: []float32{0.8, 0.2, 0.0}, ChunkIndex: 1},
		{ID: "c3", FileID: "f1", Filename: "a.txt", Content: "alpha three", Embedding: []float32{0.7, 0.3, 0.0}, ChunkIndex: 2},
	}
	if err := backend.InsertChunks(ctx, "vs1", chunks); err != nil {
		t.Fatalf("InsertChunks: %v", err)
	}

	config := &HybridSearchConfig{Mode: "weighted"}
	queryEmb := []float32{0.85, 0.15, 0.0}

	results, err := GenericHybridRerank(ctx, backend, "vs1", "alpha", queryEmb, 2, 0, nil, config)
	if err != nil {
		t.Fatalf("GenericHybridRerank topK: %v", err)
	}

	if len(results) > 2 {
		t.Errorf("topK=2 but got %d results", len(results))
	}
}

func TestMemoryBackend_HybridSearch_NonPositiveTopKReturnsAllResults(t *testing.T) {
	backend := NewMemoryBackend(MemoryBackendConfig{})
	ctx := context.Background()
	if err := backend.CreateCollection(ctx, "vs_unlimited", 3); err != nil {
		t.Fatalf("CreateCollection: %v", err)
	}

	chunks := make([]EmbeddedChunk, 60)
	for i := range chunks {
		chunks[i] = EmbeddedChunk{
			ID:        fmt.Sprintf("c%d", i),
			FileID:    "f1",
			Content:   "common candidate content",
			Embedding: []float32{1, 0, 0},
		}
	}
	if err := backend.InsertChunks(ctx, "vs_unlimited", chunks); err != nil {
		t.Fatalf("InsertChunks: %v", err)
	}

	for _, topK := range []int{0, -1} {
		results, err := backend.HybridSearch(ctx, "vs_unlimited", "common", []float32{1, 0, 0}, topK, 0, nil, nil)
		if err != nil {
			t.Fatalf("HybridSearch(topK=%d): %v", topK, err)
		}
		if len(results) != len(chunks) {
			t.Errorf("HybridSearch(topK=%d) returned %d results, want %d", topK, len(results), len(chunks))
		}
	}
}

func TestGenericHybridRerank_NonPositiveTopKReturnsAllCandidates(t *testing.T) {
	backend := NewMemoryBackend(MemoryBackendConfig{})
	ctx := context.Background()
	if err := backend.CreateCollection(ctx, "vs_unlimited", 3); err != nil {
		t.Fatalf("CreateCollection: %v", err)
	}

	chunks := make([]EmbeddedChunk, 60)
	for i := range chunks {
		chunks[i] = EmbeddedChunk{
			ID:        fmt.Sprintf("c%d", i),
			FileID:    "f1",
			Content:   "common candidate content",
			Embedding: []float32{1, 0, 0},
		}
	}
	if err := backend.InsertChunks(ctx, "vs_unlimited", chunks); err != nil {
		t.Fatalf("InsertChunks: %v", err)
	}

	for _, topK := range []int{0, -1} {
		results, err := GenericHybridRerank(ctx, backend, "vs_unlimited", "common", []float32{1, 0, 0}, topK, 0, nil, nil)
		if err != nil {
			t.Fatalf("GenericHybridRerank(topK=%d): %v", topK, err)
		}
		if len(results) != len(chunks) {
			t.Errorf("GenericHybridRerank(topK=%d) returned %d results, want %d", topK, len(results), len(chunks))
		}
	}
}

func TestGenericHybridRerank_EmptyCollection(t *testing.T) {
	backend := NewMemoryBackend(MemoryBackendConfig{})
	ctx := context.Background()

	if err := backend.CreateCollection(ctx, "vs1", 3); err != nil {
		t.Fatalf("CreateCollection: %v", err)
	}

	config := &HybridSearchConfig{Mode: "weighted"}
	queryEmb := []float32{1, 0, 0}

	results, err := GenericHybridRerank(ctx, backend, "vs1", "anything", queryEmb, 10, 0, nil, config)
	if err != nil {
		t.Fatalf("GenericHybridRerank empty: %v", err)
	}

	if len(results) != 0 {
		t.Errorf("expected 0 results for empty collection, got %d", len(results))
	}
}

func TestGenericHybridRerank_CollectionNotFound(t *testing.T) {
	backend := NewMemoryBackend(MemoryBackendConfig{})
	ctx := context.Background()

	config := &HybridSearchConfig{}
	_, err := GenericHybridRerank(ctx, backend, "nonexistent", "query", []float32{1}, 10, 0, nil, config)
	if err == nil {
		t.Error("expected error for nonexistent collection")
	}
}
