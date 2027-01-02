package vectorstore

import (
	"context"
	"strings"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

var _ = Describe("ValkeyBackend integ lexical search", Label("storage", "storage:valkey"), func() {
	var (
		backend *ValkeyBackend
		memory  *MemoryBackend
		ctx     context.Context
		vsID    string
	)
	chunks := []EmbeddedChunk{
		{ID: "c1", FileID: "f1", Filename: "a.md", Content: "Set ENABLE_CACHE to “true”.", Embedding: []float32{1, 0}},
		{ID: "c2", FileID: "f1", Filename: "a.md", Content: "The cache is off, and the cache stays off.", Embedding: []float32{1, 0}, ChunkIndex: 1},
		{ID: "c3", FileID: "f-2", Filename: "b.md", Content: "Routing policies pick the model.", Embedding: []float32{1, 0}},
		{ID: "c4", FileID: "f-2", Filename: "b.md", Content: "What is a cache policy? 缓存 策略", Embedding: []float32{1, 0}, ChunkIndex: 1},
	}
	BeforeEach(func() {
		backend, ctx = newIntegBackend()
		DeferCleanup(backend.Close)
		vsID = "integ_lexical_" + uniqueSuffix()
		DeferCleanup(cleanupCollection, ctx, backend, vsID)
		memory = NewMemoryBackend(MemoryBackendConfig{})
		for _, store := range []VectorStoreBackend{backend, memory} {
			Expect(store.CreateCollection(ctx, vsID, 2)).To(Succeed())
			Expect(store.InsertChunks(ctx, vsID, chunks)).To(Succeed())
		}
	})

	DescribeTable("matches the in-memory store", func(query string, hits, topK int, threshold float32, filter map[string]interface{}) {
		want, err := memory.LexicalSearch(ctx, vsID, query, topK, threshold, filter)
		Expect(err).NotTo(HaveOccurred())
		Expect(want).To(HaveLen(hits))
		// Valkey can score with old statistics for a few milliseconds after a write.
		Eventually(func(g Gomega) {
			got, err := backend.LexicalSearch(ctx, vsID, query, topK, threshold, filter)
			g.Expect(err).NotTo(HaveOccurred())
			g.Expect(got).To(HaveLen(hits))
			for i := range want {
				g.Expect(got[i].Score).To(BeNumerically("~", want[i].Score, 2e-5))
				g.Expect(*got[i].BM25Score).To(Equal(got[i].Score))
				got[i].Score, got[i].BM25Score = want[i].Score, want[i].BM25Score
				g.Expect(got[i]).To(Equal(want[i]))
			}
		}).Should(Succeed())
	},
		Entry("a setting name", "enable_cache", 3, 10, float32(0), nil),
		Entry("a word in curly quotes", "true", 1, 10, float32(0), nil),
		Entry("a Chinese word", "缓存", 1, 10, float32(0), nil),
		Entry("common words", "what is the cache", 4, 10, float32(0), nil),
		Entry("a repeated word", "cache cache policy", 3, 10, float32(0), nil),
		Entry("no stemming", "policy", 1, 10, float32(0), nil),
		Entry("top_k", "the cache", 1, 1, float32(0), nil),
		Entry("min_similarity", "the cache", 1, 10, float32(0.9), nil),
		Entry("file_ids", "cache", 1, 10, float32(0), map[string]interface{}{"file_id": []string{"f-2"}}),
		Entry("several file_ids", "cache", 3, 10, float32(0), map[string]interface{}{"file_id": []string{"f1", "f-2"}}),
		Entry("no match", "zzz", 0, 10, float32(0), nil),
		Entry("no words", "?!", 0, 10, float32(0), nil),
		Entry("one oversized word", strings.Repeat("a", 20000), 0, 10, float32(0), nil),
	)

	It("searches by the start of a query past Valkey's limits", func() {
		for _, filler := range []string{" a", " internationalization"} {
			got, err := backend.LexicalSearch(ctx, vsID, "routing"+strings.Repeat(filler, 20000), 1, 0, nil)
			Expect(err).NotTo(HaveOccurred())
			Expect(got).To(HaveLen(1))
			Expect(got[0].Filename).To(Equal("b.md"))
		}
	})

	It("fails when the file filter alone is past Valkey's limits", func() {
		_, err := backend.LexicalSearch(ctx, vsID, "cache", 10, 0, map[string]interface{}{"file_id": []string{strings.Repeat("f", 20000)}})
		Expect(err).To(MatchError(ContainSubstring("too long")))
	})

	It("asks to recreate a store made without a bm25 index", func() {
		oldID := vsID + "_old"
		DeferCleanup(cleanupCollection, ctx, backend, oldID)
		_, err := backend.client.CustomCommand(ctx, []string{
			"FT.CREATE", backend.indexName(oldID), "ON", "HASH", "PREFIX", "1", backend.keyPrefix(oldID),
			"SCHEMA", "file_id", "TAG", "content", "TEXT",
			"embedding", "VECTOR", "HNSW", "6", "TYPE", "FLOAT32", "DIM", "2", "DISTANCE_METRIC", "COSINE",
		})
		Expect(err).NotTo(HaveOccurred())
		Expect(backend.InsertChunks(ctx, oldID, chunks)).To(Succeed())

		for _, query := range []string{"private question", "the private question"} {
			_, err = backend.LexicalSearch(ctx, oldID, query, 10, 0, nil)
			Expect(err).To(MatchError(ContainSubstring("create a new vector store")))
			Expect(err).NotTo(MatchError(ContainSubstring("private")))
		}
		Expect(backend.Search(ctx, oldID, []float32{1, 0}, 10, 0, nil)).To(HaveLen(len(chunks)))
	})
})
