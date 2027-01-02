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
	"context"
	"os"

	"github.com/milvus-io/milvus-sdk-go/v2/client"
	"github.com/milvus-io/milvus-sdk-go/v2/entity"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"

	"github.com/vllm-project/semantic-router/src/semantic-router/internal/testutil/storagetest"
)

var _ = Describe("MilvusBackend", func() {
	Context("integration tests (require Milvus)", Label("storage", "storage:milvus"), func() {
		BeforeEach(func() {
			storagetest.Require(GinkgoT(), "milvus")
		})

		It("should create and delete collection", func() {
			addr := os.Getenv("MILVUS_ADDRESS")
			if addr == "" {
				addr = "localhost:19530"
			}

			backend, err := NewMilvusBackend(MilvusBackendConfig{
				Address: addr,
			})
			Expect(err).NotTo(HaveOccurred())
			defer backend.Close()

			ctx := context.Background()

			err = backend.CreateCollection(ctx, "test_integration", 3)
			Expect(err).NotTo(HaveOccurred())

			exists, err := backend.CollectionExists(ctx, "test_integration")
			Expect(err).NotTo(HaveOccurred())
			Expect(exists).To(BeTrue())

			err = backend.DeleteCollection(ctx, "test_integration")
			Expect(err).NotTo(HaveOccurred())

			exists, err = backend.CollectionExists(ctx, "test_integration")
			Expect(err).NotTo(HaveOccurred())
			Expect(exists).To(BeFalse())
		})

		It("should insert and search chunks", func() {
			addr := os.Getenv("MILVUS_ADDRESS")
			if addr == "" {
				addr = "localhost:19530"
			}

			backend, err := NewMilvusBackend(MilvusBackendConfig{
				Address: addr,
			})
			Expect(err).NotTo(HaveOccurred())
			defer backend.Close()

			ctx := context.Background()
			vsID := "test_search"

			// Clean up in case previous test left data.
			_ = backend.DeleteCollection(ctx, vsID)

			err = backend.CreateCollection(ctx, vsID, 3)
			Expect(err).NotTo(HaveOccurred())
			defer func() { _ = backend.DeleteCollection(ctx, vsID) }()

			chunks := []EmbeddedChunk{
				{ID: "c1", FileID: "f1", Filename: "doc.txt", Content: "hello", Embedding: normalizeVec([]float32{1, 0, 0}), ChunkIndex: 0},
				{ID: "c2", FileID: "f1", Filename: "doc.txt", Content: "world", Embedding: normalizeVec([]float32{0, 1, 0}), ChunkIndex: 1},
			}
			err = backend.InsertChunks(ctx, vsID, chunks)
			Expect(err).NotTo(HaveOccurred())

			results, err := backend.Search(ctx, vsID, normalizeVec([]float32{1, 0, 0}), 5, 0.5, nil)
			Expect(err).NotTo(HaveOccurred())
			Expect(len(results)).To(BeNumerically(">=", 1))
			Expect(results[0].Content).To(Equal("hello"))
		})

		It("should score an identical non-normalized vector as 1", func() {
			backend := newMilvusScoringBackend("test_cosine_identical", entity.COSINE,
				scoringChunk("same", 0.1, 0, 0))

			results, err := backend.Search(context.Background(), "test_cosine_identical", []float32{0.1, 0, 0}, 5, 0.8, nil)
			Expect(err).NotTo(HaveOccurred())
			Expect(results).To(HaveLen(1))
			Expect(results[0].Score).To(BeNumerically("~", 1, 1e-4))
		})

		It("should rank by direction rather than vector length", func() {
			backend := newMilvusScoringBackend("test_cosine_ranking", entity.COSINE,
				scoringChunk("aligned", 0.5, 0, 0), scoringChunk("longer", 3, 3, 0))

			results, err := backend.Search(context.Background(), "test_cosine_ranking", []float32{1, 0, 0}, 5, 0, nil)
			Expect(err).NotTo(HaveOccurred())
			Expect(results).To(HaveLen(2))
			Expect(results[0].Content).To(Equal("aligned"))
			Expect(results[0].Score).To(BeNumerically("~", 1, 1e-4))
			Expect(results[1].Content).To(Equal("longer"))
			Expect(results[1].Score).To(BeNumerically("~", 0.7071, 1e-4))
		})

		It("should filter out a long vector that points elsewhere", func() {
			// Inner product 3, cosine about 0.32.
			backend := newMilvusScoringBackend("test_cosine_filter", entity.COSINE,
				scoringChunk("aligned", 0.5, 0, 0), scoringChunk("dissimilar", 3, 9, 0))

			results, err := backend.Search(context.Background(), "test_cosine_filter", []float32{1, 0, 0}, 5, 0.8, nil)
			Expect(err).NotTo(HaveOccurred())
			Expect(results).To(HaveLen(1))
			Expect(results[0].Content).To(Equal("aligned"))
		})

		It("should keep searching a collection indexed with inner product", func() {
			backend := newMilvusScoringBackend("test_legacy_ip", entity.IP,
				scoringChunk("match", 1, 0, 0), scoringChunk("other", 0, 1, 0))

			results, err := backend.Search(context.Background(), "test_legacy_ip", []float32{1, 0, 0}, 5, 0.8, nil)
			Expect(err).NotTo(HaveOccurred())
			Expect(results).To(HaveLen(1))
			Expect(results[0].Content).To(Equal("match"))
		})

		It("should follow an index rebuilt with cosine while running", func() {
			ctx := context.Background()
			backend := newMilvusScoringBackend("test_rebuilt_index", entity.IP,
				scoringChunk("same", 0.1, 0, 0))

			before, err := backend.Search(ctx, "test_rebuilt_index", []float32{0.1, 0, 0}, 5, 0, nil)
			Expect(err).NotTo(HaveOccurred())
			Expect(before).To(HaveLen(1))
			Expect(before[0].Score).To(BeNumerically("~", 0.01, 1e-4))

			rebuildMilvusIndex(ctx, backend, "test_rebuilt_index", entity.COSINE)

			after, err := backend.Search(ctx, "test_rebuilt_index", []float32{0.1, 0, 0}, 5, 0.8, nil)
			Expect(err).NotTo(HaveOccurred())
			Expect(after).To(HaveLen(1))
			Expect(after[0].Score).To(BeNumerically("~", 1, 1e-4))
		})
	})

	Context("unit tests (no Milvus required)", func() {
		It("should require address", func() {
			_, err := NewMilvusBackend(MilvusBackendConfig{})
			Expect(err).To(HaveOccurred())
			Expect(err.Error()).To(ContainSubstring("milvus address is required"))
		})

		It("should use default config values", func() {
			// We can't actually connect, but we can verify the config defaults
			// by passing an invalid address and checking the error.
			_, err := NewMilvusBackend(MilvusBackendConfig{
				Address:        "invalid:99999",
				ConnectTimeout: 1,
			})
			Expect(err).To(HaveOccurred())
			// Should fail on connection, not on config validation.
			Expect(err.Error()).To(ContainSubstring("failed to connect"))
		})

		It("should generate correct collection names", func() {
			// Test the collection name generation without connecting.
			mb := &MilvusBackend{collectionPrefix: "vsr_vs_"}
			Expect(mb.collectionName("store123")).To(Equal("vsr_vs_store123"))
		})

		It("should use custom prefix", func() {
			mb := &MilvusBackend{collectionPrefix: "custom_"}
			Expect(mb.collectionName("abc")).To(Equal("custom_abc"))
		})
	})
})

func scoringChunk(content string, embedding ...float32) EmbeddedChunk {
	return EmbeddedChunk{ID: content, FileID: "f1", Filename: "doc.txt", Content: content, Embedding: embedding}
}

// newMilvusScoringBackend stores chunks in a fresh collection. An IP metric
// recreates the index that releases before the cosine change built.
func newMilvusScoringBackend(vsID string, metric entity.MetricType, chunks ...EmbeddedChunk) *MilvusBackend {
	GinkgoHelper()
	addr := os.Getenv("MILVUS_ADDRESS")
	if addr == "" {
		addr = "localhost:19530"
	}
	backend, err := NewMilvusBackend(MilvusBackendConfig{Address: addr})
	Expect(err).NotTo(HaveOccurred())
	DeferCleanup(backend.Close)

	ctx := context.Background()
	// Clean up in case a previous run left data.
	_ = backend.DeleteCollection(ctx, vsID)
	Expect(backend.CreateCollection(ctx, vsID, len(chunks[0].Embedding))).To(Succeed())
	DeferCleanup(func() { _ = backend.DeleteCollection(context.Background(), vsID) })
	if metric == entity.IP {
		rebuildMilvusIndex(ctx, backend, vsID, metric)
	}

	Expect(backend.InsertChunks(ctx, vsID, chunks)).To(Succeed())
	// Strong consistency makes the inserted rows visible to every later search.
	_, err = backend.client.Query(ctx, backend.collectionName(vsID), nil, `id != ""`, []string{"id"},
		client.WithSearchQueryConsistencyLevel(entity.ClStrong))
	Expect(err).NotTo(HaveOccurred())
	return backend
}

// rebuildMilvusIndex replaces the embedding index the way an operator would,
// without going through the backend.
func rebuildMilvusIndex(ctx context.Context, backend *MilvusBackend, vsID string, metric entity.MetricType) {
	GinkgoHelper()
	collection := backend.collectionName(vsID)
	Expect(backend.client.ReleaseCollection(ctx, collection)).To(Succeed())
	Expect(backend.client.DropIndex(ctx, collection, "embedding")).To(Succeed())
	index, err := entity.NewIndexHNSW(metric, backend.indexM, backend.indexEf)
	Expect(err).NotTo(HaveOccurred())
	Expect(backend.client.CreateIndex(ctx, collection, "embedding", index, false)).To(Succeed())
	Expect(backend.client.LoadCollection(ctx, collection, false)).To(Succeed())
}
