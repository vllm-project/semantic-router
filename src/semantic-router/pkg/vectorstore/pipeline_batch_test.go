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
	"fmt"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/milvus-io/milvus-sdk-go/v2/client"
	"github.com/milvus-io/milvus-sdk-go/v2/entity"
	"github.com/qdrant/go-client/qdrant"
	"github.com/stretchr/testify/require"
)

type recordingBackend struct {
	*MemoryBackend
	mu              sync.Mutex
	batchSizes      []int
	insertErrAtCall int
	insertErr       error
	deleteErr       error
	deleteCalls     int
}

func newRecordingBackend() *recordingBackend {
	return &recordingBackend{MemoryBackend: NewMemoryBackend(MemoryBackendConfig{})}
}

func (b *recordingBackend) InsertChunks(ctx context.Context, vectorStoreID string, chunks []EmbeddedChunk) error {
	b.mu.Lock()
	b.batchSizes = append(b.batchSizes, len(chunks))
	callNum := len(b.batchSizes)
	errAt := b.insertErrAtCall
	errVal := b.insertErr
	b.mu.Unlock()

	if errAt > 0 && callNum == errAt && errVal != nil {
		return errVal
	}
	return b.MemoryBackend.InsertChunks(ctx, vectorStoreID, chunks)
}

func (b *recordingBackend) DeleteByFileID(ctx context.Context, vectorStoreID, fileID string) error {
	b.mu.Lock()
	b.deleteCalls++
	errVal := b.deleteErr
	b.mu.Unlock()

	if errVal != nil {
		return errVal
	}
	return b.MemoryBackend.DeleteByFileID(ctx, vectorStoreID, fileID)
}

func (b *recordingBackend) recordedBatchSizes() []int {
	b.mu.Lock()
	defer b.mu.Unlock()
	out := make([]int, len(b.batchSizes))
	copy(out, b.batchSizes)
	return out
}

func (b *recordingBackend) recordedDeleteCalls() int {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.deleteCalls
}

func (b *recordingBackend) setDeleteErr(err error) {
	b.mu.Lock()
	b.deleteErr = err
	b.mu.Unlock()
}

type failingEmbedder struct {
	dim    int
	failAt int32
	calls  atomic.Int32
	err    error
}

func (e *failingEmbedder) Embed(ctx context.Context, _ string) ([]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	call := e.calls.Add(1)
	if e.failAt > 0 && call == e.failAt {
		return nil, e.err
	}
	emb := make([]float32, e.dim)
	emb[0] = 1
	return emb, nil
}

func (e *failingEmbedder) Dimension() int { return e.dim }

type blockAfterEmbedder struct {
	dim         int
	blockAt     int32
	calls       atomic.Int32
	blockedOnce sync.Once
	blockedCh   chan struct{}
	releaseCh   chan struct{}
}

func newBlockAfterEmbedder(dim int, blockAt int32) *blockAfterEmbedder {
	return &blockAfterEmbedder{
		dim:       dim,
		blockAt:   blockAt,
		blockedCh: make(chan struct{}),
		releaseCh: make(chan struct{}),
	}
}

func (e *blockAfterEmbedder) Embed(ctx context.Context, _ string) ([]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	call := e.calls.Add(1)
	if call == e.blockAt {
		e.blockedOnce.Do(func() { close(e.blockedCh) })
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-e.releaseCh:
		}
	}
	emb := make([]float32, e.dim)
	emb[0] = 1
	return emb, nil
}

func (e *blockAfterEmbedder) Dimension() int { return e.dim }

func makeParagraphDoc(n int) string {
	parts := make([]string, n)
	for i := range parts {
		parts[i] = fmt.Sprintf("paragraph number %d with unique token%d", i, i)
	}
	return strings.Join(parts, "\n\n")
}

func TestBatchedIngestionBoundariesAndDefaultBatchSize(t *testing.T) {
	cases := []struct {
		name      string
		chunks    int
		batchSize int
		want      []int
	}{
		{name: "single_chunk_batch_1", chunks: 1, batchSize: 1, want: []int{1}},
		{name: "exact_multiple", chunks: 8, batchSize: 4, want: []int{4, 4}},
		{name: "partial_trailing_batch", chunks: 13, batchSize: 5, want: []int{5, 5, 3}},
		{name: "fewer_than_batch", chunks: 3, batchSize: 5, want: []int{3}},
		{name: "default_batch_size", chunks: defaultIngestionBatchSize + 1, batchSize: 0, want: []int{defaultIngestionBatchSize, 1}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			reg := newAttachmentRegistry()
			backend := newRecordingBackend()
			mgr := NewManager(backend, reg, 3, BackendTypeMemory)
			files, err := NewFileStore(t.TempDir(), reg)
			require.NoError(t, err)
			p := NewIngestionPipeline(backend, files, mgr, &failingEmbedder{dim: 3}, PipelineConfig{
				Registry:  reg,
				Workers:   1,
				BatchSize: tc.batchSize,
			})
			p.Start()
			defer func() { require.NoError(t, p.Stop(ctx)) }()

			store, err := mgr.CreateStore(ctx, CreateStoreRequest{Name: tc.name})
			require.NoError(t, err)
			file, err := files.Save("doc.txt", []byte(makeParagraphDoc(tc.chunks)), "assistants")
			require.NoError(t, err)
			attached, err := p.AttachFile(store.ID, file.ID, nil)
			require.NoError(t, err)
			awaitAttachment(t, p, attached.ID, "completed")

			require.Equal(t, tc.want, backend.recordedBatchSizes())
			require.Zero(t, backend.recordedDeleteCalls())

			chunks, total, err := mgr.ListChunks(ctx, store.ID, tc.chunks+1, nil)
			require.NoError(t, err)
			require.Equal(t, tc.chunks, total)
			seen := make(map[int]bool, len(chunks))
			for _, c := range chunks {
				seen[c.ChunkIndex] = true
			}
			for i := 0; i < tc.chunks; i++ {
				require.True(t, seen[i], "missing chunk index %d", i)
			}
		})
	}
}

func TestBatchedIngestionConcurrentWorkersBoundBatchSizes(t *testing.T) {
	ctx := t.Context()
	baseline := runtime.NumGoroutine()
	reg := newAttachmentRegistry()
	backend := newRecordingBackend()
	mgr := NewManager(backend, reg, 3, BackendTypeMemory)
	files, err := NewFileStore(t.TempDir(), reg)
	require.NoError(t, err)

	const (
		batchSize = 8
		fileCount = 8
		chunkEach = 25
	)
	p := NewIngestionPipeline(backend, files, mgr, &failingEmbedder{dim: 3}, PipelineConfig{
		Registry:  reg,
		Workers:   4,
		QueueSize: 32,
		BatchSize: batchSize,
	})
	p.Start()

	store, err := mgr.CreateStore(ctx, CreateStoreRequest{Name: "concurrent"})
	require.NoError(t, err)

	attachedIDs := make([]string, 0, fileCount)
	for i := 0; i < fileCount; i++ {
		file, saveErr := files.Save(fmt.Sprintf("doc_%d.txt", i), []byte(makeParagraphDoc(chunkEach)), "assistants")
		require.NoError(t, saveErr)
		attached, attachErr := p.AttachFile(store.ID, file.ID, nil)
		require.NoError(t, attachErr)
		attachedIDs = append(attachedIDs, attached.ID)
	}
	for _, id := range attachedIDs {
		awaitAttachment(t, p, id, "completed")
	}
	require.NoError(t, p.Stop(ctx))

	batches := backend.recordedBatchSizes()
	require.NotEmpty(t, batches)
	totalInserted := 0
	for _, n := range batches {
		require.Positive(t, n)
		require.LessOrEqual(t, n, batchSize)
		totalInserted += n
	}
	require.Equal(t, fileCount*chunkEach, totalInserted)
	checkCounts(t, p, store.ID, FileCounts{Completed: fileCount, Total: fileCount})

	require.Eventually(t, func() bool {
		return runtime.NumGoroutine() <= baseline+2
	}, 5*time.Second, 20*time.Millisecond)
}

func TestBatchedIngestionPartialFailureCleansUpChunks(t *testing.T) {
	t.Run("embed_error_on_later_batch", func(t *testing.T) {
		ctx := t.Context()
		reg := newAttachmentRegistry()
		backend := newRecordingBackend()
		mgr := NewManager(backend, reg, 3, BackendTypeMemory)
		files, err := NewFileStore(t.TempDir(), reg)
		require.NoError(t, err)
		embedder := &failingEmbedder{dim: 3}
		p := NewIngestionPipeline(backend, files, mgr, embedder, PipelineConfig{
			Registry:  reg,
			Workers:   1,
			BatchSize: 4,
		})
		p.Start()
		defer func() { require.NoError(t, p.Stop(ctx)) }()

		store, err := mgr.CreateStore(ctx, CreateStoreRequest{Name: "embed-partial"})
		require.NoError(t, err)

		keepFile, err := files.Save("keep.txt", []byte(makeParagraphDoc(2)), "assistants")
		require.NoError(t, err)
		keepAtt, err := p.AttachFile(store.ID, keepFile.ID, nil)
		require.NoError(t, err)
		awaitAttachment(t, p, keepAtt.ID, "completed")

		embedder.calls.Store(0)
		embedder.failAt = 6
		embedder.err = errors.New("embedder boom")

		badFile, err := files.Save("bad.txt", []byte(makeParagraphDoc(10)), "assistants")
		require.NoError(t, err)
		badAtt, err := p.AttachFile(store.ID, badFile.ID, nil)
		require.NoError(t, err)
		awaitAttachment(t, p, badAtt.ID, "failed")

		status, err := p.GetFileStatus(badAtt.ID)
		require.NoError(t, err)
		require.NotNil(t, status.LastError)
		require.Equal(t, "embedding_error", status.LastError.Code)
		require.Equal(t, 1, backend.recordedDeleteCalls())

		chunks, total, err := mgr.ListChunks(ctx, store.ID, 50, nil)
		require.NoError(t, err)
		require.Equal(t, 2, total)
		for _, c := range chunks {
			require.Equal(t, keepFile.ID, c.FileID)
		}
		checkCounts(t, p, store.ID, FileCounts{Completed: 1, Failed: 1, Total: 2})
	})

	t.Run("storage_error_on_later_batch", func(t *testing.T) {
		ctx := t.Context()
		reg := newAttachmentRegistry()
		backend := newRecordingBackend()
		backend.insertErrAtCall = 2
		backend.insertErr = errors.New("backend full")
		mgr := NewManager(backend, reg, 3, BackendTypeMemory)
		files, err := NewFileStore(t.TempDir(), reg)
		require.NoError(t, err)
		p := NewIngestionPipeline(backend, files, mgr, &failingEmbedder{dim: 3}, PipelineConfig{
			Registry:  reg,
			Workers:   1,
			BatchSize: 4,
		})
		p.Start()
		defer func() { require.NoError(t, p.Stop(ctx)) }()

		store, err := mgr.CreateStore(ctx, CreateStoreRequest{Name: "storage-partial"})
		require.NoError(t, err)
		file, err := files.Save("bad.txt", []byte(makeParagraphDoc(10)), "assistants")
		require.NoError(t, err)
		att, err := p.AttachFile(store.ID, file.ID, nil)
		require.NoError(t, err)
		awaitAttachment(t, p, att.ID, "failed")

		status, err := p.GetFileStatus(att.ID)
		require.NoError(t, err)
		require.NotNil(t, status.LastError)
		require.Equal(t, "storage_error", status.LastError.Code)
		require.Equal(t, 1, backend.recordedDeleteCalls())

		_, total, err := mgr.ListChunks(ctx, store.ID, 50, nil)
		require.NoError(t, err)
		require.Zero(t, total)
	})

	t.Run("first_batch_embed_error_skips_cleanup", func(t *testing.T) {
		ctx := t.Context()
		reg := newAttachmentRegistry()
		backend := newRecordingBackend()
		mgr := NewManager(backend, reg, 3, BackendTypeMemory)
		files, err := NewFileStore(t.TempDir(), reg)
		require.NoError(t, err)
		p := NewIngestionPipeline(backend, files, mgr, &failingEmbedder{dim: 3, failAt: 1, err: errors.New("early fail")}, PipelineConfig{
			Registry:  reg,
			Workers:   1,
			BatchSize: 4,
		})
		p.Start()
		defer func() { require.NoError(t, p.Stop(ctx)) }()

		store, err := mgr.CreateStore(ctx, CreateStoreRequest{Name: "early-fail"})
		require.NoError(t, err)
		file, err := files.Save("doc.txt", []byte(makeParagraphDoc(6)), "assistants")
		require.NoError(t, err)
		att, err := p.AttachFile(store.ID, file.ID, nil)
		require.NoError(t, err)
		awaitAttachment(t, p, att.ID, "failed")

		require.Empty(t, backend.recordedBatchSizes())
		require.Zero(t, backend.recordedDeleteCalls())
	})

	t.Run("stop_cancellation_between_batches_cleans_up", func(t *testing.T) {
		ctx := t.Context()
		baseline := runtime.NumGoroutine()
		reg := newAttachmentRegistry()
		backend := newRecordingBackend()
		mgr := NewManager(backend, reg, 3, BackendTypeMemory)
		files, err := NewFileStore(t.TempDir(), reg)
		require.NoError(t, err)
		embedder := newBlockAfterEmbedder(3, 5)
		p := NewIngestionPipeline(backend, files, mgr, embedder, PipelineConfig{
			Registry:  reg,
			Workers:   1,
			BatchSize: 4,
		})
		p.Start()

		store, err := mgr.CreateStore(ctx, CreateStoreRequest{Name: "stop-cancel"})
		require.NoError(t, err)
		file, err := files.Save("doc.txt", []byte(makeParagraphDoc(10)), "assistants")
		require.NoError(t, err)
		att, err := p.AttachFile(store.ID, file.ID, nil)
		require.NoError(t, err)

		select {
		case <-embedder.blockedCh:
		case <-time.After(5 * time.Second):
			t.Fatal("embedder did not reach second batch")
		}
		require.Equal(t, []int{4}, backend.recordedBatchSizes())

		stopCtx, cancel := context.WithTimeout(ctx, 50*time.Millisecond)
		defer cancel()
		require.ErrorIs(t, p.Stop(stopCtx), context.DeadlineExceeded)

		awaitAttachment(t, p, att.ID, "failed")
		require.NoError(t, p.Stop(ctx))

		status, err := p.GetFileStatus(att.ID)
		require.NoError(t, err)
		require.NotNil(t, status.LastError)
		require.Equal(t, "cancelled", status.LastError.Code)
		require.Equal(t, 1, backend.recordedDeleteCalls())

		_, total, err := mgr.ListChunks(ctx, store.ID, 50, nil)
		require.NoError(t, err)
		require.Zero(t, total)
		checkCounts(t, p, store.ID, FileCounts{Failed: 1, Total: 1})

		require.Eventually(t, func() bool {
			return runtime.NumGoroutine() <= baseline+2
		}, 5*time.Second, 20*time.Millisecond)
	})

	t.Run("detach_between_batches_cancels_and_deletes_once", func(t *testing.T) {
		ctx := t.Context()
		reg := newAttachmentRegistry()
		backend := newRecordingBackend()
		mgr := NewManager(backend, reg, 3, BackendTypeMemory)
		files, err := NewFileStore(t.TempDir(), reg)
		require.NoError(t, err)
		embedder := newBlockAfterEmbedder(3, 5)
		p := NewIngestionPipeline(backend, files, mgr, embedder, PipelineConfig{
			Registry:  reg,
			Workers:   1,
			BatchSize: 4,
		})
		p.Start()
		defer func() { require.NoError(t, p.Stop(nil)) }()

		store, err := mgr.CreateStore(ctx, CreateStoreRequest{Name: "detach-between-batches"})
		require.NoError(t, err)
		file, err := files.Save("doc.txt", []byte(makeParagraphDoc(10)), "assistants")
		require.NoError(t, err)
		att, err := p.AttachFile(store.ID, file.ID, nil)
		require.NoError(t, err)

		select {
		case <-embedder.blockedCh:
		case <-time.After(5 * time.Second):
			t.Fatal("embedder did not reach second batch")
		}
		require.Equal(t, []int{4}, backend.recordedBatchSizes())

		require.NoError(t, p.DetachFile(ctx, store.ID, att.ID))
		require.Equal(t, 1, backend.recordedDeleteCalls())

		_, total, err := mgr.ListChunks(ctx, store.ID, 50, nil)
		require.NoError(t, err)
		require.Zero(t, total)
		checkCounts(t, p, store.ID, FileCounts{})
		require.Empty(t, p.ListFileStatuses(store.ID))
	})
}

func TestBatchedIngestionCleanupFailureConvergesOnDetachAndRestart(t *testing.T) {
	setupCleanupPending := func(t *testing.T) (*attachmentRegistry, *recordingBackend, string, *VectorStore, *VectorStoreFile, *IngestionPipeline) {
		t.Helper()
		ctx := t.Context()
		dir := t.TempDir()
		reg := newAttachmentRegistry()
		backend := newRecordingBackend()
		backend.setDeleteErr(errors.New("temporary backend outage"))
		mgr := NewManager(backend, reg, 3, BackendTypeMemory)
		files, err := NewFileStore(dir, reg)
		require.NoError(t, err)
		embedder := &failingEmbedder{dim: 3, failAt: 5, err: errors.New("embed error")}
		p := NewIngestionPipeline(backend, files, mgr, embedder, PipelineConfig{
			Registry:  reg,
			Workers:   1,
			BatchSize: 4,
		})
		p.Start()

		store, err := mgr.CreateStore(ctx, CreateStoreRequest{Name: "cleanup-pending"})
		require.NoError(t, err)
		file, err := files.Save("doc.txt", []byte(makeParagraphDoc(10)), "assistants")
		require.NoError(t, err)
		att, err := p.AttachFile(store.ID, file.ID, nil)
		require.NoError(t, err)
		awaitAttachment(t, p, att.ID, "failed")

		status, err := p.GetFileStatus(att.ID)
		require.NoError(t, err)
		require.NotNil(t, status.LastError)
		require.Equal(t, cleanupPendingErrorCode, status.LastError.Code)

		saved := findAttachment(t, reg, att.ID)
		require.NotNil(t, saved)
		require.Equal(t, cleanupPendingErrorCode, saved.LastError.Code)

		_, total, err := mgr.ListChunks(ctx, store.ID, 50, nil)
		require.NoError(t, err)
		require.Equal(t, 4, total)

		return reg, backend, dir, store, att, p
	}

	t.Run("restart_reconciles_cleanup_pending", func(t *testing.T) {
		ctx := t.Context()
		reg, backend, dir, store, att, p := setupCleanupPending(t)
		require.NoError(t, p.Stop(ctx))

		failingMgr := NewManager(backend, reg, 3, BackendTypeMemory)
		require.NoError(t, failingMgr.LoadFromRegistry(ctx))
		failingFiles, err := NewFileStore(dir, reg)
		require.NoError(t, err)
		require.NoError(t, failingFiles.LoadFromRegistry(ctx))
		failingPipeline := NewIngestionPipeline(backend, failingFiles, failingMgr, &failingEmbedder{dim: 3}, PipelineConfig{Registry: reg})
		require.Error(t, failingPipeline.LoadFromRegistry(ctx))

		backend.setDeleteErr(nil)
		restarted := loadPipeline(t, reg, backend, dir, &failingEmbedder{dim: 3})

		status, err := restarted.GetFileStatus(att.ID)
		require.NoError(t, err)
		require.Equal(t, "failed", status.Status)
		require.NotNil(t, status.LastError)
		require.Equal(t, cleanupRecoveredErrorCode, status.LastError.Code)
		require.Equal(t, status, findAttachment(t, reg, att.ID))

		_, total, err := restarted.manager.ListChunks(ctx, store.ID, 50, nil)
		require.NoError(t, err)
		require.Zero(t, total)
		checkCounts(t, restarted, store.ID, FileCounts{Failed: 1, Total: 1})

		deletesAfterRecovery := backend.recordedDeleteCalls()
		require.NoError(t, restarted.Stop(ctx))
		_ = loadPipeline(t, reg, backend, dir, &failingEmbedder{dim: 3})
		require.Equal(t, deletesAfterRecovery, backend.recordedDeleteCalls())
	})

	t.Run("live_detach_cleans_cleanup_pending", func(t *testing.T) {
		ctx := t.Context()
		_, backend, _, store, att, p := setupCleanupPending(t)
		defer func() { require.NoError(t, p.Stop(ctx)) }()

		backend.setDeleteErr(nil)
		require.NoError(t, p.DetachFile(ctx, store.ID, att.ID))

		_, total, err := p.manager.ListChunks(ctx, store.ID, 50, nil)
		require.NoError(t, err)
		require.Zero(t, total)
		checkCounts(t, p, store.ID, FileCounts{})
	})
}

func TestMemoryBackendLazyTextIndexRebuild(t *testing.T) {
	ctx := t.Context()
	reg := newAttachmentRegistry()
	backend := NewMemoryBackend(MemoryBackendConfig{})
	mgr := NewManager(backend, reg, 3, BackendTypeMemory)
	files, err := NewFileStore(t.TempDir(), reg)
	require.NoError(t, err)
	p := NewIngestionPipeline(backend, files, mgr, &failingEmbedder{dim: 3}, PipelineConfig{
		Registry:  reg,
		Workers:   1,
		BatchSize: 4,
	})
	p.Start()
	defer func() { require.NoError(t, p.Stop(ctx)) }()

	store, err := mgr.CreateStore(ctx, CreateStoreRequest{Name: "lazy-index"})
	require.NoError(t, err)
	file, err := files.Save("doc.txt", []byte(makeParagraphDoc(20)), "assistants")
	require.NoError(t, err)
	att, err := p.AttachFile(store.ID, file.ID, nil)
	require.NoError(t, err)
	awaitAttachment(t, p, att.ID, "completed")

	backend.mu.RLock()
	col := backend.collections[store.ID]
	backend.mu.RUnlock()
	require.NotNil(t, col)

	col.indexMu.Lock()
	require.Zero(t, col.textIndexBuilds)
	col.indexMu.Unlock()

	errCh := make(chan error, 16)
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(2)
		go func() {
			defer wg.Done()
			hits, searchErr := backend.HybridSearch(ctx, store.ID, "token17", []float32{1, 0, 0}, 5, 0, nil, nil)
			if searchErr != nil {
				errCh <- searchErr
			} else if len(hits) == 0 {
				errCh <- errors.New("expected hybrid search hits")
			}
		}()
		go func() {
			defer wg.Done()
			hits, searchErr := backend.LexicalSearch(ctx, store.ID, "token17", 5, 0, nil)
			if searchErr != nil {
				errCh <- searchErr
			} else if len(hits) != 1 || !strings.Contains(hits[0].Content, "token17") {
				errCh <- fmt.Errorf("unexpected lexical hits: %+v", hits)
			}
		}()
	}
	wg.Wait()
	close(errCh)
	for searchErr := range errCh {
		require.NoError(t, searchErr)
	}

	col.indexMu.Lock()
	require.Equal(t, 1, col.textIndexBuilds)
	col.indexMu.Unlock()

	require.NoError(t, p.DetachFile(ctx, store.ID, att.ID))
	col.indexMu.Lock()
	require.Equal(t, 1, col.textIndexBuilds)
	col.indexMu.Unlock()

	hits, err := backend.LexicalSearch(ctx, store.ID, "token17", 5, 0, nil)
	require.NoError(t, err)
	require.Empty(t, hits)

	col.indexMu.Lock()
	require.Equal(t, 2, col.textIndexBuilds)
	col.indexMu.Unlock()
}

type fakeMilvusClient struct {
	client.Client
	mu          sync.Mutex
	upsertSizes []int
	flushCalls  int
	deleteCalls int
	flushErr    error
}

func (f *fakeMilvusClient) Upsert(_ context.Context, _ string, _ string, columns ...entity.Column) (entity.Column, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if len(columns) > 0 {
		f.upsertSizes = append(f.upsertSizes, columns[0].Len())
	}
	return nil, nil
}

func (f *fakeMilvusClient) Flush(_ context.Context, _ string, _ bool, _ ...client.FlushOption) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.flushCalls++
	return f.flushErr
}

func (f *fakeMilvusClient) Delete(_ context.Context, _ string, _ string, _ string) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.deleteCalls++
	return nil
}

func (f *fakeMilvusClient) HasCollection(_ context.Context, _ string) (bool, error) {
	return true, nil
}

func TestMilvusBackendBatchedIngestionFlushesOncePerFile(t *testing.T) {
	newMilvusFixture := func(t *testing.T, mc *fakeMilvusClient, embedder Embedder) (*Manager, *FileStore, *IngestionPipeline, string) {
		t.Helper()
		ctx := t.Context()
		reg := newAttachmentRegistry()
		mb := &MilvusBackend{client: mc, collectionPrefix: "vsr_vs_"}
		require.NoError(t, reg.SaveStore(ctx, &VectorStore{ID: "vs_milvus", Status: "active", BackendType: BackendTypeMilvus}))
		mgr := NewManager(mb, reg, 3, BackendTypeMilvus)
		require.NoError(t, mgr.LoadFromRegistry(ctx))
		files, err := NewFileStore(t.TempDir(), reg)
		require.NoError(t, err)
		p := NewIngestionPipeline(mb, files, mgr, embedder, PipelineConfig{
			Registry:  reg,
			Workers:   1,
			BatchSize: 4,
		})
		p.Start()
		t.Cleanup(func() { require.NoError(t, p.Stop(nil)) })
		return mgr, files, p, "vs_milvus"
	}

	t.Run("success_flushes_once", func(t *testing.T) {
		mc := &fakeMilvusClient{}
		_, files, p, storeID := newMilvusFixture(t, mc, &failingEmbedder{dim: 3})

		file, err := files.Save("doc.txt", []byte(makeParagraphDoc(10)), "assistants")
		require.NoError(t, err)
		att, err := p.AttachFile(storeID, file.ID, nil)
		require.NoError(t, err)
		awaitAttachment(t, p, att.ID, "completed")

		mc.mu.Lock()
		defer mc.mu.Unlock()
		require.Equal(t, []int{4, 4, 2}, mc.upsertSizes)
		require.Equal(t, 1, mc.flushCalls)
		require.Zero(t, mc.deleteCalls)
	})

	t.Run("embed_failure_skips_flush_and_cleans_up", func(t *testing.T) {
		mc := &fakeMilvusClient{}
		_, files, p, storeID := newMilvusFixture(t, mc, &failingEmbedder{dim: 3, failAt: 6, err: errors.New("boom")})

		file, err := files.Save("doc.txt", []byte(makeParagraphDoc(10)), "assistants")
		require.NoError(t, err)
		att, err := p.AttachFile(storeID, file.ID, nil)
		require.NoError(t, err)
		awaitAttachment(t, p, att.ID, "failed")

		mc.mu.Lock()
		defer mc.mu.Unlock()
		require.Equal(t, []int{4}, mc.upsertSizes)
		require.Zero(t, mc.flushCalls)
		require.Equal(t, 1, mc.deleteCalls)
	})

	t.Run("flush_error_cleans_up_chunks", func(t *testing.T) {
		mc := &fakeMilvusClient{flushErr: errors.New("flush failed")}
		_, files, p, storeID := newMilvusFixture(t, mc, &failingEmbedder{dim: 3})

		file, err := files.Save("doc.txt", []byte(makeParagraphDoc(10)), "assistants")
		require.NoError(t, err)
		att, err := p.AttachFile(storeID, file.ID, nil)
		require.NoError(t, err)
		awaitAttachment(t, p, att.ID, "failed")

		status, err := p.GetFileStatus(att.ID)
		require.NoError(t, err)
		require.NotNil(t, status.LastError)
		require.Equal(t, "storage_error", status.LastError.Code)

		mc.mu.Lock()
		defer mc.mu.Unlock()
		require.Equal(t, []int{4, 4, 2}, mc.upsertSizes)
		require.Equal(t, 1, mc.flushCalls)
		require.Equal(t, 1, mc.deleteCalls)
	})

	t.Run("direct_insert_chunks_still_flushes", func(t *testing.T) {
		mc := &fakeMilvusClient{}
		mb := &MilvusBackend{client: mc, collectionPrefix: "vsr_vs_"}
		require.NoError(t, mb.InsertChunks(t.Context(), "vs_direct", []EmbeddedChunk{
			{ID: "c1", FileID: "f1", Filename: "a.txt", Content: "hi", Embedding: []float32{1, 0, 0}},
		}))

		mc.mu.Lock()
		defer mc.mu.Unlock()
		require.Equal(t, []int{1}, mc.upsertSizes)
		require.Equal(t, 1, mc.flushCalls)
	})
}

type discardExternalBackend struct {
	mu           sync.Mutex
	maxBatchSeen int
	totalChunks  int
}

func (b *discardExternalBackend) CreateCollection(context.Context, string, int) error { return nil }
func (b *discardExternalBackend) DeleteCollection(context.Context, string) error      { return nil }
func (b *discardExternalBackend) CollectionExists(context.Context, string) (bool, error) {
	return true, nil
}

func (b *discardExternalBackend) InsertChunks(_ context.Context, _ string, chunks []EmbeddedChunk) error {
	b.mu.Lock()
	if len(chunks) > b.maxBatchSeen {
		b.maxBatchSeen = len(chunks)
	}
	b.totalChunks += len(chunks)
	b.mu.Unlock()
	return nil
}

func (b *discardExternalBackend) DeleteByFileID(context.Context, string, string) error { return nil }

func (b *discardExternalBackend) Search(context.Context, string, []float32, int, float32, map[string]interface{}) ([]SearchResult, error) {
	return nil, nil
}
func (b *discardExternalBackend) Close() error { return nil }

func TestChunkTextSanitizesInvalidUTF8ForQdrantPayload(t *testing.T) {
	latin1 := string([]byte{'c', 'a', 'f', 0xe9, ' ', 'a', 'u', ' ', 'l', 'a', 'i', 't', '\n', '\n', 'n', 'a', 0xef, 'v', 'e', ' ', 0xff, 0xfe})
	strategies := []*ChunkingStrategy{
		nil,
		{
			Type:   "static",
			Static: &StaticChunkConfig{MaxChunkSizeTokens: 6, ChunkOverlapTokens: 2},
		},
	}

	for _, strategy := range strategies {
		chunks := ChunkText(latin1, strategy)
		require.NotEmpty(t, chunks)
		for _, chunk := range chunks {
			require.True(t, utf8.ValidString(chunk.Content))
			require.NotPanics(t, func() {
				_ = qdrant.NewValueMap(map[string]any{"content": chunk.Content})
			})
		}
	}

	valid := ChunkText("café au lait", nil)
	require.Len(t, valid, 1)
	require.Equal(t, "café au lait", valid[0].Content)
}

func BenchmarkIngestionPipelineLargeFile(b *testing.B) {
	ctx := b.Context()
	const dim = 1024
	payload := []byte(strings.Repeat("semantic router ingestion benchmark text ", 60000))
	strategy := &ChunkingStrategy{
		Type:   "static",
		Static: &StaticChunkConfig{MaxChunkSizeTokens: DefaultMaxChunkSize, ChunkOverlapTokens: DefaultChunkOverlap},
	}

	b.ReportAllocs()
	for b.Loop() {
		reg := NewMemoryMetadataRegistry()
		backend := &discardExternalBackend{}
		mgr := NewManager(backend, reg, dim, BackendTypeQdrant)
		files, err := NewFileStore(b.TempDir(), reg)
		if err != nil {
			b.Fatal(err)
		}
		p := NewIngestionPipeline(backend, files, mgr, &failingEmbedder{dim: dim}, PipelineConfig{
			Registry: reg,
			Workers:  1,
		})
		p.Start()

		store, err := mgr.CreateStore(ctx, CreateStoreRequest{Name: "bench"})
		if err != nil {
			b.Fatal(err)
		}
		file, err := files.Save("large.txt", payload, "assistants")
		if err != nil {
			b.Fatal(err)
		}
		att, err := p.AttachFile(store.ID, file.ID, strategy)
		if err != nil {
			b.Fatal(err)
		}
		for {
			status, getErr := p.GetFileStatus(att.ID)
			if getErr == nil && status.Status == "completed" {
				break
			}
			time.Sleep(time.Millisecond)
		}
		if err := p.Stop(ctx); err != nil {
			b.Fatal(err)
		}
	}
}
