package vectorstore

import (
	"context"
	"errors"
	"testing"
	"time"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

func TestSupportedTextExtraction(t *testing.T) {
	for _, name := range []string{"a.TXT", "b.md", "c.JSON", "d.csv", "e.html", "f.HTM"} {
		if _, err := ExtractText([]byte("{}"), name); err != nil || !SupportsTextExtraction(name) {
			t.Fatalf("expected support for %s: %v", name, err)
		}
	}
	for _, name := range []string{"a.pdf", "no-extension"} {
		if _, err := ExtractText(nil, name); !errors.Is(err, ErrUnsupportedFileFormat) || SupportsTextExtraction(name) {
			t.Fatalf("expected unsupported format for %s: %v", name, err)
		}
	}
}

var _ = Describe("Ingestion cancellation", func() {
	var f *pipelineLifecycleFixture
	var embedder *ctxAwareEmbedder
	var store *VectorStore
	var file *FileRecord
	var active *VectorStoreFile
	BeforeEach(func() {
		embedder = newCtxAwareEmbedder(3)
		f = newPipelineLifecycleFixture(embedder)
		DeferCleanup(func() {
			close(embedder.release)
			f.cleanup()
		})
		var err error
		store, err = f.mgr.CreateStore(f.ctx, CreateStoreRequest{Name: "store"})
		Expect(err).NotTo(HaveOccurred())
		file, err = f.store.Save("active.txt", []byte("active"), "assistants")
		Expect(err).NotTo(HaveOccurred())
		active, err = f.pipeline.AttachFile(store.ID, file.ID, nil)
		Expect(err).NotTo(HaveOccurred())
		Eventually(embedder.started, 5*time.Second).Should(BeClosed())
	})
	It("cancels a running job before detaching and decrements counts once", func() {
		ctx, cancel := context.WithTimeout(f.ctx, 3*time.Second)
		defer cancel()
		Expect(f.pipeline.DetachFile(ctx, store.ID, active.ID)).To(Succeed())
		Expect(f.pipeline.DetachFile(ctx, store.ID, active.ID)).To(MatchError(ErrVectorStoreFileNotFound))
		got, err := f.mgr.GetStore(store.ID)
		Expect(err).NotTo(HaveOccurred())
		Expect(got.FileCounts).To(Equal(FileCounts{}))
		Expect(f.pipeline.ListFileStatuses(store.ID)).To(BeEmpty())
		Expect(f.backend.Search(ctx, store.ID, []float32{1, 1, 1}, 10, 0, nil)).To(BeEmpty())
	})
	It("skips a queued upload deleted before its worker starts", func() {
		queued, err := f.store.Save("queued.txt", []byte("queued"), "assistants")
		Expect(err).NotTo(HaveOccurred())
		_, err = f.pipeline.AttachFile(store.ID, queued.ID, nil)
		Expect(err).NotTo(HaveOccurred())
		ctx, cancel := context.WithTimeout(f.ctx, 3*time.Second)
		defer cancel()
		Expect(f.pipeline.DeleteFile(ctx, queued.ID)).To(Succeed())
		Expect(f.pipeline.DeleteFile(ctx, file.ID)).To(Succeed())
		Expect(f.pipeline.Stop(ctx)).To(Succeed())
		got, err := f.mgr.GetStore(store.ID)
		Expect(err).NotTo(HaveOccurred())
		Expect(got.FileCounts).To(Equal(FileCounts{}))
		Expect(f.pipeline.ListFileStatuses(store.ID)).To(BeEmpty())
		Expect(f.store.List()).To(BeEmpty())
		Expect(f.pipeline.jobs).To(BeEmpty())
	})
	It("drains active jobs and purges queued statuses only for the deleted store", func() {
		other, err := f.mgr.CreateStore(f.ctx, CreateStoreRequest{Name: "other"})
		Expect(err).NotTo(HaveOccurred())
		queued, err := f.store.Save("queued.txt", []byte("queued"), "assistants")
		Expect(err).NotTo(HaveOccurred())
		_, err = f.pipeline.AttachFile(store.ID, queued.ID, nil)
		Expect(err).NotTo(HaveOccurred())
		keep, err := f.pipeline.AttachFile(other.ID, file.ID, nil)
		Expect(err).NotTo(HaveOccurred())
		ctx, cancel := context.WithTimeout(f.ctx, 3*time.Second)
		defer cancel()
		Expect(f.mgr.DeleteStore(ctx, store.ID)).To(Succeed())
		Expect(f.pipeline.ListFileStatuses(store.ID)).To(BeEmpty())
		Expect(f.pipeline.GetFileStatus(keep.ID)).To(Equal(keep))
		Expect(f.backend.CollectionExists(ctx, store.ID)).To(BeFalse())
	})
})

var _ = Describe("Deletion with an unresponsive embedder", func() {
	It("keeps attachments and collections retryable when cancellation times out", func() {
		embedder := newBlockingEmbedder(3)
		f := newPipelineLifecycleFixture(embedder)
		defer f.cleanup()
		defer embedder.releaseAll()
		vs, err := f.mgr.CreateStore(f.ctx, CreateStoreRequest{Name: "blocked"})
		Expect(err).NotTo(HaveOccurred())
		file, err := f.store.Save("blocked.txt", []byte("hello"), "assistants")
		Expect(err).NotTo(HaveOccurred())
		attached, err := f.pipeline.AttachFile(vs.ID, file.ID, nil)
		Expect(err).NotTo(HaveOccurred())
		Eventually(embedder.started, 5*time.Second).Should(BeClosed())
		ctx, cancel := context.WithCancel(f.ctx)
		cancel()
		Expect(f.pipeline.DetachFile(ctx, vs.ID, attached.ID)).To(MatchError(context.Canceled))
		Expect(f.mgr.DeleteStore(ctx, vs.ID)).To(MatchError(context.Canceled))
		Expect(f.backend.CollectionExists(f.ctx, vs.ID)).To(BeTrue())
		embedder.releaseAll()
		Expect(f.pipeline.Stop(f.ctx)).To(Succeed())
		Expect(f.pipeline.GetFileStatus(attached.ID)).To(Equal(attached))
		Expect(f.pipeline.DetachFile(f.ctx, vs.ID, attached.ID)).To(Succeed())
		got, err := f.mgr.GetStore(vs.ID)
		Expect(err).NotTo(HaveOccurred())
		Expect(got.FileCounts).To(Equal(FileCounts{}))
		Expect(f.mgr.DeleteStore(f.ctx, vs.ID)).To(Succeed())
	})
})
