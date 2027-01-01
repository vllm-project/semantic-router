package vectorstore

import (
	"context"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

var _ = Describe("MemoryMetadataRegistry stores", func() {
	var (
		reg *MemoryMetadataRegistry
		ctx context.Context
	)

	BeforeEach(func() {
		reg = NewMemoryMetadataRegistry()
		ctx = context.Background()
	})

	Context("Store CRUD", func() {
		It("saves and retrieves a store", func() {
			vs := &VectorStore{ID: "vs_1", Name: "test", Status: "active", CreatedAt: 1000}
			Expect(reg.SaveStore(ctx, vs)).To(Succeed())

			got, err := reg.GetStore(ctx, "vs_1")
			Expect(err).NotTo(HaveOccurred())
			Expect(got.Name).To(Equal("test"))
		})

		It("lists all stores", func() {
			Expect(reg.SaveStore(ctx, &VectorStore{ID: "vs_a"})).To(Succeed())
			Expect(reg.SaveStore(ctx, &VectorStore{ID: "vs_b"})).To(Succeed())

			stores, err := reg.ListStores(ctx)
			Expect(err).NotTo(HaveOccurred())
			Expect(stores).To(HaveLen(2))
		})

		It("deletes a store", func() {
			Expect(reg.SaveStore(ctx, &VectorStore{ID: "vs_del"})).To(Succeed())
			Expect(reg.DeleteStore(ctx, "vs_del")).To(Succeed())

			_, err := reg.GetStore(ctx, "vs_del")
			Expect(err).To(HaveOccurred())
		})

		It("upserts on duplicate ID", func() {
			Expect(reg.SaveStore(ctx, &VectorStore{ID: "vs_dup", Name: "v1"})).To(Succeed())
			Expect(reg.SaveStore(ctx, &VectorStore{ID: "vs_dup", Name: "v2"})).To(Succeed())

			got, err := reg.GetStore(ctx, "vs_dup")
			Expect(err).NotTo(HaveOccurred())
			Expect(got.Name).To(Equal("v2"))
		})

		It("returns error for missing store", func() {
			_, err := reg.GetStore(ctx, "vs_missing")
			Expect(err).To(HaveOccurred())
		})

		It("returns defensive store copies", func() {
			vs := &VectorStore{
				ID:       "vs_copy",
				Name:     "original",
				Metadata: map[string]interface{}{"env": "test"},
			}
			Expect(reg.SaveStore(ctx, vs)).To(Succeed())

			vs.Name = "mutated-before-read"
			got, err := reg.GetStore(ctx, "vs_copy")
			Expect(err).NotTo(HaveOccurred())
			got.Name = "mutated-after-read"
			got.Metadata["env"] = "mutated"

			reloaded, err := reg.GetStore(ctx, "vs_copy")
			Expect(err).NotTo(HaveOccurred())
			Expect(reloaded.Name).To(Equal("original"))
			Expect(reloaded.Metadata["env"]).To(Equal("test"))
		})
	})
})

var _ = Describe("MemoryMetadataRegistry files", func() {
	var (
		reg *MemoryMetadataRegistry
		ctx context.Context
	)

	BeforeEach(func() {
		reg = NewMemoryMetadataRegistry()
		ctx = context.Background()
	})

	Context("File CRUD", func() {
		It("saves and retrieves a file record", func() {
			fr := &FileRecord{ID: "file_1", Filename: "a.txt", Status: "uploaded", CreatedAt: 2000}
			Expect(reg.SaveFile(ctx, fr)).To(Succeed())

			got, err := reg.GetFile(ctx, "file_1")
			Expect(err).NotTo(HaveOccurred())
			Expect(got.Filename).To(Equal("a.txt"))
		})

		It("lists all file records", func() {
			Expect(reg.SaveFile(ctx, &FileRecord{ID: "f_a"})).To(Succeed())
			Expect(reg.SaveFile(ctx, &FileRecord{ID: "f_b"})).To(Succeed())
			Expect(reg.SaveFile(ctx, &FileRecord{ID: "f_c"})).To(Succeed())

			files, err := reg.ListFiles(ctx)
			Expect(err).NotTo(HaveOccurred())
			Expect(files).To(HaveLen(3))
		})

		It("deletes a file record", func() {
			Expect(reg.SaveFile(ctx, &FileRecord{ID: "f_del"})).To(Succeed())
			Expect(reg.DeleteFile(ctx, "f_del")).To(Succeed())

			_, err := reg.GetFile(ctx, "f_del")
			Expect(err).To(HaveOccurred())
		})

		It("returns error for missing file", func() {
			_, err := reg.GetFile(ctx, "f_missing")
			Expect(err).To(HaveOccurred())
		})

		It("returns defensive file record copies", func() {
			fr := &FileRecord{ID: "file_copy", Filename: "original.txt"}
			Expect(reg.SaveFile(ctx, fr)).To(Succeed())

			fr.Filename = "mutated-before-read.txt"
			got, err := reg.GetFile(ctx, "file_copy")
			Expect(err).NotTo(HaveOccurred())
			got.Filename = "mutated-after-read.txt"

			reloaded, err := reg.GetFile(ctx, "file_copy")
			Expect(err).NotTo(HaveOccurred())
			Expect(reloaded.Filename).To(Equal("original.txt"))
		})
	})
})

var _ = Describe("MemoryMetadataRegistry attachments", func() {
	It("isolates nested fields on writes and listings", func() {
		ctx := context.Background()
		reg := NewMemoryMetadataRegistry()
		file := &VectorStoreFile{
			ID: "a", VectorStoreID: "store", FileID: "file", Status: "failed",
			ChunkingStrategy: &ChunkingStrategy{Type: "static", Static: &StaticChunkConfig{MaxChunkSizeTokens: 800}},
			LastError:        &FileError{Code: "interrupted"},
		}
		want := cloneVectorStoreFile(file)
		Expect(reg.SaveVectorStoreFile(ctx, file)).To(Succeed())
		mutate := func(f *VectorStoreFile) {
			f.Status = "completed"
			f.ChunkingStrategy.Static.MaxChunkSizeTokens = 1
			f.LastError.Code = "modified"
		}
		mutate(file)
		listed, err := reg.ListVectorStoreFiles(ctx)
		Expect(err).NotTo(HaveOccurred())
		Expect(listed).To(ConsistOf(want))
		mutate(listed[0])
		Expect(reg.ListVectorStoreFiles(ctx)).To(ConsistOf(want))
	})

	It("enforces one attachment per store and file until deletion", func() {
		ctx := context.Background()
		reg := NewMemoryMetadataRegistry()
		file := &VectorStoreFile{ID: "a", VectorStoreID: "one", FileID: "file", Status: "in_progress"}
		Expect(reg.SaveVectorStoreFile(ctx, file)).To(Succeed())
		file.Status = "completed"
		Expect(reg.SaveVectorStoreFile(ctx, file)).To(Succeed())
		Expect(reg.ListVectorStoreFiles(ctx)).To(ConsistOf(file))
		other := cloneVectorStoreFile(file)
		other.ID = "b"
		Expect(reg.SaveVectorStoreFile(ctx, other)).To(MatchError(ErrFileAlreadyAttached))
		other.VectorStoreID = "two"
		Expect(reg.SaveVectorStoreFile(ctx, other)).To(Succeed())
		Expect(reg.DeleteVectorStoreFile(ctx, "a")).To(Succeed())
		Expect(reg.ListVectorStoreFiles(ctx)).To(ConsistOf(other))
		file.ID = "c"
		Expect(reg.SaveVectorStoreFile(ctx, file)).To(Succeed())
		Expect(reg.DeleteVectorStoreFilesByStore(ctx, "one")).To(Succeed())
		Expect(reg.ListVectorStoreFiles(ctx)).To(ConsistOf(other))
	})
})
