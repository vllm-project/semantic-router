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
	"errors"
	"os"
	"time"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

const detachOverlapTimeout = 5 * time.Second

type detachOverlapDelete struct {
	release chan struct{}
	done    chan struct{}
}

type detachOverlapBackend struct {
	*MemoryBackend
	deletes chan detachOverlapDelete
}

func (b *detachOverlapBackend) DeleteByFileID(ctx context.Context, storeID, fileID string) error {
	if err := b.MemoryBackend.DeleteByFileID(ctx, storeID, fileID); err != nil {
		return err
	}
	gate := detachOverlapDelete{release: make(chan struct{}), done: make(chan struct{})}
	defer close(gate.done)
	var waitErr error
	g := NewGomega(func(message string, _ ...int) { waitErr = errors.New(message) })
	if g.Eventually(ctx, b.deletes, detachOverlapTimeout).Should(BeSent(gate)) {
		g.Eventually(ctx, gate.release, 3*detachOverlapTimeout).Should(BeClosed())
	}
	return waitErr
}

var _ = Describe("IngestionPipeline overlapping detaches", func() {
	var (
		registry   *mutationRegistry
		f          *pipelineLifecycleFixture
		backend    *detachOverlapBackend
		store      *VectorStore
		attachment *VectorStoreFile
	)

	BeforeEach(func(ctx SpecContext) {
		registry = &mutationRegistry{MemoryMetadataRegistry: NewMemoryMetadataRegistry()}
		f = newPipelineLifecycleFixtureWithRegistry(&mockEmbedder{dim: 3}, registry)
		DeferCleanup(os.RemoveAll, f.tempDir)
		DeferCleanup(func(ctx SpecContext) {
			Expect(f.pipeline.Stop(ctx)).To(Succeed())
		}, NodeTimeout(detachOverlapTimeout))

		backend = &detachOverlapBackend{MemoryBackend: f.backend, deletes: make(chan detachOverlapDelete, 2)}
		f.pipeline.backend = backend
		var err error
		store, err = f.mgr.CreateStore(ctx, CreateStoreRequest{Name: "concurrent-detach"})
		Expect(err).NotTo(HaveOccurred())
		record, err := f.store.Save("notes.txt", []byte("The meeting is on Tuesday."), "assistants")
		Expect(err).NotTo(HaveOccurred())
		attachment, err = f.pipeline.AttachFileContext(ctx, store.ID, record.ID, nil)
		Expect(err).NotTo(HaveOccurred())
		expectPipelineStatus(f.pipeline, attachment.ID, "completed")
	})

	It("makes the removed attachment and count visible before a second detach succeeds", func(ctx SpecContext) {
		before, err := f.mgr.GetStore(store.ID)
		Expect(err).NotTo(HaveOccurred())
		Expect(before.FileCounts).To(Equal(FileCounts{Completed: 1, Total: 1}))
		_, chunks, err := f.backend.ListChunks(ctx, store.ID, 10, nil)
		Expect(err).NotTo(HaveOccurred())
		Expect(chunks).To(Equal(1))

		type detachResult struct {
			err      error
			counts   FileCounts
			statuses int
		}
		returned := make(chan error, 2)
		done := make(chan detachResult, 2)
		detach := func(pipeline *IngestionPipeline, storeID, attachmentID string) {
			result := detachResult{err: pipeline.DetachFile(ctx, storeID, attachmentID)}
			returned <- result.err
			if result.err == nil {
				current, getErr := pipeline.manager.GetStore(storeID)
				result.err = getErr
				if getErr == nil {
					result.counts = current.FileCounts
					result.statuses = len(pipeline.ListFileStatuses(storeID))
				}
			}
			done <- result
		}

		By("letting both detaches delete chunks before either can remove the attachment")
		var firstDelete, secondDelete detachOverlapDelete
		go detach(f.pipeline, store.ID, attachment.ID)
		Eventually(backend.deletes, detachOverlapTimeout).Should(Receive(&firstDelete))
		go detach(f.pipeline, store.ID, attachment.ID)
		Eventually(backend.deletes, detachOverlapTimeout).Should(Receive(&secondDelete))

		// Both calls have joined the worker and neither can save yet.
		savesBefore := len(registry.saved)
		By("parking the first detach at the count update before releasing the second")
		func() {
			Eventually(f.mgr.mu.TryRLock, detachOverlapTimeout).Should(BeTrue())
			defer f.mgr.mu.RUnlock()
			close(firstDelete.release)
			// A waiting writer excludes new readers while our read lock keeps it parked.
			Eventually(func() bool {
				if !f.mgr.mu.TryRLock() {
					return true
				}
				f.mgr.mu.RUnlock()
				return false
			}, detachOverlapTimeout).Should(BeTrue(), "first detach waiting for the manager lock")

			close(secondDelete.release)
			Eventually(secondDelete.done, detachOverlapTimeout).Should(BeClosed())
			if len(f.pipeline.ListFileStatuses(store.ID)) == 0 {
				// Only the second detach can return. GetStore would queue behind
				// the writer, so read the counts under our existing read lock.
				Eventually(returned, detachOverlapTimeout).Should(Receive(Succeed()))
				Expect(f.mgr.stores[store.ID].FileCounts).To(Equal(FileCounts{}), "counts after the second detach succeeded")
			}
		}()

		By("checking the state observed when each detach returns")
		for range 2 {
			var result detachResult
			Eventually(done, detachOverlapTimeout).Should(Receive(&result))
			Expect(result.err).NotTo(HaveOccurred())
			Expect(result.statuses).To(BeZero())
			Expect(result.counts).To(Equal(FileCounts{}))
		}
		Expect(registry.saved[savesBefore:]).To(Equal([]string{store.ID}))
		persisted, err := registry.GetStore(ctx, store.ID)
		Expect(err).NotTo(HaveOccurred())
		Expect(persisted.FileCounts).To(Equal(FileCounts{}))
		_, chunks, err = f.backend.ListChunks(ctx, store.ID, 10, nil)
		Expect(err).NotTo(HaveOccurred())
		Expect(chunks).To(BeZero())
	}, SpecTimeout(6*detachOverlapTimeout))

	It("removes the attachment when its store disappears during detach", func(ctx SpecContext) {
		pipeline, storeID, attachmentID := f.pipeline, store.ID, attachment.ID
		// Leave the attachment behind to exercise detach's missing-store cleanup.
		pipeline.manager.registerLifecycleHooks(pipeline.cancelStoreJobs, nil)
		detached := make(chan error, 1)
		go func() { detached <- pipeline.DetachFile(ctx, storeID, attachmentID) }()
		var deletion detachOverlapDelete
		Eventually(backend.deletes, detachOverlapTimeout).Should(Receive(&deletion))

		storeDeleted := make(chan error, 1)
		go func() { storeDeleted <- pipeline.manager.DeleteStore(ctx, storeID) }()
		Eventually(storeDeleted, detachOverlapTimeout).Should(Receive(Succeed()))
		Expect(pipeline.ListFileStatuses(storeID)).To(HaveLen(1))
		close(deletion.release)
		Eventually(detached, detachOverlapTimeout).Should(Receive(Succeed()))

		Expect(pipeline.ListFileStatuses(storeID)).To(BeEmpty())
		_, err := pipeline.manager.GetStore(storeID)
		Expect(err).To(MatchError(ErrStoreNotFound))
		stores, err := registry.ListStores(ctx)
		Expect(err).NotTo(HaveOccurred())
		Expect(stores).To(BeEmpty())
	}, SpecTimeout(4*detachOverlapTimeout))
})

var _ = Describe("IngestionPipeline finishJob", func() {
	It("saves finished job counts only for active attachments", func(ctx SpecContext) {
		for _, test := range []struct {
			name       string
			cancel     bool
			wantSaves  int
			wantStatus string
		}{
			{name: "normal completion", wantSaves: 1, wantStatus: "completed"},
			{name: "cancelled completion", cancel: true, wantSaves: 0, wantStatus: "in_progress"},
		} {
			By(test.name)
			registry := &mutationRegistry{MemoryMetadataRegistry: NewMemoryMetadataRegistry()}
			embedder := newBlockingEmbedder(3)
			defer embedder.releaseAll()
			f := newPipelineLifecycleFixtureWithRegistry(embedder, registry)
			DeferCleanup(os.RemoveAll, f.tempDir)
			DeferCleanup(func(ctx SpecContext) {
				Expect(f.pipeline.Stop(ctx)).To(Succeed())
			}, NodeTimeout(detachOverlapTimeout))

			store, err := f.mgr.CreateStore(ctx, CreateStoreRequest{Name: "finish-job"})
			Expect(err).NotTo(HaveOccurred())
			record, err := f.store.Save("notes.txt", []byte("The meeting is on Tuesday."), "assistants")
			Expect(err).NotTo(HaveOccurred())
			attachment, err := f.pipeline.AttachFileContext(ctx, store.ID, record.ID, nil)
			Expect(err).NotTo(HaveOccurred())

			var savesBefore int
			var done <-chan struct{}
			func() {
				Eventually(f.mgr.writeMu.TryLock, detachOverlapTimeout).Should(BeTrue())
				defer f.mgr.writeMu.Unlock()
				savesBefore = len(registry.saved)

				// Let finishJob set publishing while the write lock holds off its count update.
				embedder.releaseAll()
				Eventually(func() bool {
					f.pipeline.mu.RLock()
					defer f.pipeline.mu.RUnlock()
					ctrl := f.pipeline.jobs[attachment.ID]
					if ctrl == nil || !ctrl.publishing {
						return false
					}
					done = ctrl.done
					return true
				}, detachOverlapTimeout).Should(BeTrue(), "job waiting to publish counts")
				if test.cancel {
					Expect(f.pipeline.cancelStoreJobs(ctx, store.ID)).To(Succeed())
				}
			}()
			Eventually(done, detachOverlapTimeout).Should(BeClosed())

			status, err := f.pipeline.GetFileStatus(attachment.ID)
			Expect(err).NotTo(HaveOccurred())
			Expect(status.Status).To(Equal(test.wantStatus))
			saves := registry.saved[savesBefore:]
			GinkgoWriter.Printf("%s made %d SaveStore calls\n", test.name, len(saves))
			Expect(saves).To(HaveLen(test.wantSaves), test.name)
		}
	}, SpecTimeout(6*detachOverlapTimeout))
})
