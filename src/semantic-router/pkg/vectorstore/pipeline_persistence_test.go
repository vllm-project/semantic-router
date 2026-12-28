package vectorstore

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

type attachmentRegistry struct {
	*mutationRegistry
	attachmentErr, detachErr, purgeErr error
	beforeSave                         func(context.Context, *VectorStoreFile) error
}

func newAttachmentRegistry() *attachmentRegistry {
	return &attachmentRegistry{mutationRegistry: &mutationRegistry{MemoryMetadataRegistry: NewMemoryMetadataRegistry()}}
}

func (r *attachmentRegistry) SaveVectorStoreFile(ctx context.Context, file *VectorStoreFile) error {
	if r.attachmentErr != nil {
		return r.attachmentErr
	}
	if r.beforeSave != nil {
		if err := r.beforeSave(ctx, file); err != nil {
			return err
		}
	}
	return r.MemoryMetadataRegistry.SaveVectorStoreFile(ctx, file)
}

func (r *attachmentRegistry) DeleteVectorStoreFile(ctx context.Context, id string) error {
	if r.detachErr != nil {
		return r.detachErr
	}
	return r.MemoryMetadataRegistry.DeleteVectorStoreFile(ctx, id)
}

func (r *attachmentRegistry) DeleteVectorStoreFilesByStore(ctx context.Context, id string) error {
	if r.purgeErr != nil {
		return r.purgeErr
	}
	return r.MemoryMetadataRegistry.DeleteVectorStoreFilesByStore(ctx, id)
}

func loadPipeline(t *testing.T, reg *attachmentRegistry, backend VectorStoreBackend, dir string, embedder Embedder) *IngestionPipeline {
	t.Helper()
	ctx := t.Context()
	mgr := NewManager(backend, reg, 3, BackendTypeMemory)
	require.NoError(t, mgr.LoadFromRegistry(ctx))
	files, err := NewFileStore(dir, reg)
	require.NoError(t, err)
	require.NoError(t, files.LoadFromRegistry(ctx))
	p := NewIngestionPipeline(backend, files, mgr, embedder, PipelineConfig{Workers: 1, Registry: reg})
	require.NoError(t, p.LoadFromRegistry(ctx))
	p.Start()
	t.Cleanup(func() { require.NoError(t, p.Stop(nil)) })
	return p
}

func awaitAttachment(t *testing.T, p *IngestionPipeline, id, status string) {
	t.Helper()
	require.Eventually(t, func() bool {
		got, err := p.GetFileStatus(id)
		return err == nil && got.Status == status
	}, 5*time.Second, time.Millisecond)
}

func checkCounts(t *testing.T, p *IngestionPipeline, id string, want FileCounts) {
	t.Helper()
	store, err := p.manager.GetStore(id)
	require.NoError(t, err)
	require.Equal(t, want, store.FileCounts)
}

func findAttachment(t *testing.T, reg VectorStoreFileRegistry, id string) *VectorStoreFile {
	t.Helper()
	files, err := reg.ListVectorStoreFiles(t.Context())
	require.NoError(t, err)
	for _, file := range files {
		if file.ID == id {
			return file
		}
	}
	return nil
}

func TestAttachmentRestartAndFileDeletion(t *testing.T) {
	ctx := t.Context()
	dir := t.TempDir()
	reg := newAttachmentRegistry()
	backend := NewMemoryBackend(MemoryBackendConfig{})
	restart := func() *IngestionPipeline {
		return loadPipeline(t, reg, backend, dir, &mockEmbedder{dim: 3})
	}
	p := restart()
	file, saveErr := p.fileStore.Save("doc.txt", []byte("retained"), "assistants")
	require.NoError(t, saveErr)
	var attachments []*VectorStoreFile
	for _, name := range []string{"one", "two"} {
		vs, err := p.manager.CreateStore(ctx, CreateStoreRequest{Name: name})
		require.NoError(t, err)
		attached, err := p.AttachFile(vs.ID, file.ID, &ChunkingStrategy{Type: "auto"})
		require.NoError(t, err)
		awaitAttachment(t, p, attached.ID, "completed")
		attachments = append(attachments, attached)
	}
	require.NoError(t, p.Stop(ctx))
	p = restart()
	for _, attached := range attachments {
		got, err := p.GetFileStatus(attached.ID)
		require.NoError(t, err)
		attached.Status = "completed"
		require.Equal(t, attached, got)
		checkCounts(t, p, attached.VectorStoreID, FileCounts{Completed: 1, Total: 1})
		_, err = p.AttachFile(attached.VectorStoreID, file.ID, nil)
		require.ErrorIs(t, err, ErrFileAlreadyAttached)
		_, n, err := p.manager.ListChunks(ctx, attached.VectorStoreID, 10, nil)
		require.NoError(t, err)
		require.Equal(t, 1, n)
	}
	require.NoError(t, p.DetachFile(ctx, attachments[0].VectorStoreID, attachments[0].ID))
	require.NoError(t, p.Stop(ctx))
	p = restart()
	require.Empty(t, p.ListFileStatuses(attachments[0].VectorStoreID))
	require.NoError(t, p.DeleteFile(ctx, file.ID))
	_, getErr := p.fileStore.Get(file.ID)
	require.ErrorIs(t, getErr, ErrFileNotFound)
	for _, attached := range attachments {
		_, n, err := p.manager.ListChunks(ctx, attached.VectorStoreID, 10, nil)
		require.NoError(t, err)
		require.Zero(t, n)
		checkCounts(t, p, attached.VectorStoreID, FileCounts{})
	}
	files, err := reg.ListVectorStoreFiles(ctx)
	require.NoError(t, err)
	require.Empty(t, files)
}

func TestAttachmentCrashReconciliation(t *testing.T) {
	ctx := t.Context()
	reg := newAttachmentRegistry()
	backend := NewMemoryBackend(MemoryBackendConfig{})
	require.NoError(t, backend.CreateCollection(ctx, "store", 3))
	require.NoError(t, backend.InsertChunks(ctx, "store", []EmbeddedChunk{
		{ID: "partial", FileID: "pending", Embedding: []float32{1, 0, 0}},
		{ID: "kept", FileID: "done", Embedding: []float32{0, 1, 0}},
	}))
	for id, counts := range map[string]FileCounts{
		"store":              {InProgress: 1, Completed: 7, Total: 8},
		"stale-in-progress":  {InProgress: 2, Completed: 1, Failed: 1, Total: 4},
		"stale-completed":    {Completed: 1, Total: 1},
		"already-empty":      {},
		"missing-collection": {},
	} {
		require.NoError(t, reg.SaveStore(ctx, &VectorStore{ID: id, FileCounts: counts}))
	}
	for _, file := range []*VectorStoreFile{
		{ID: "a", VectorStoreID: "store", FileID: "pending", Status: "in_progress"},
		{ID: "b", VectorStoreID: "store", FileID: "done", Status: "completed"},
		{ID: "c", VectorStoreID: "missing-collection", FileID: "new", Status: "in_progress"},
		{ID: "orphan", VectorStoreID: "gone", FileID: "file", Status: "completed"},
	} {
		require.NoError(t, reg.SaveVectorStoreFile(ctx, file))
	}
	reg.saved = nil
	p := loadPipeline(t, reg, backend, t.TempDir(), &mockEmbedder{dim: 3})
	require.ElementsMatch(t, []string{"store", "stale-in-progress", "stale-completed", "missing-collection"}, reg.saved)
	require.Nil(t, findAttachment(t, reg, "orphan"))
	require.Empty(t, p.ListFileStatuses("gone"))
	for _, id := range []string{"a", "c"} {
		got, err := p.GetFileStatus(id)
		require.NoError(t, err)
		require.Equal(t, "failed", got.Status)
		require.Equal(t, &FileError{Code: "interrupted", Message: "ingestion interrupted by router restart"}, got.LastError)
		require.Equal(t, got, findAttachment(t, reg, id))
	}
	chunks, n, err := p.manager.ListChunks(ctx, "store", 10, nil)
	require.NoError(t, err)
	require.Equal(t, 1, n)
	require.Equal(t, "done", chunks[0].FileID)
	for id, want := range map[string]FileCounts{
		"store":              {Completed: 1, Failed: 1, Total: 2},
		"stale-in-progress":  {},
		"stale-completed":    {},
		"already-empty":      {},
		"missing-collection": {Failed: 1, Total: 1},
	} {
		checkCounts(t, p, id, want)
		saved, err := reg.GetStore(ctx, id)
		require.NoError(t, err)
		require.Equal(t, want, saved.FileCounts)
	}
}

func TestDetachCountSaveFailureHealsOnRestart(t *testing.T) {
	ctx := t.Context()
	dir := t.TempDir()
	reg := newAttachmentRegistry()
	backend := NewMemoryBackend(MemoryBackendConfig{})
	p := loadPipeline(t, reg, backend, dir, &mockEmbedder{dim: 3})
	store, err := p.manager.CreateStore(ctx, CreateStoreRequest{Name: "heal"})
	require.NoError(t, err)
	file, err := p.fileStore.Save("doc.txt", []byte("body"), "assistants")
	require.NoError(t, err)
	attached, err := p.AttachFile(store.ID, file.ID, nil)
	require.NoError(t, err)
	awaitAttachment(t, p, attached.ID, "completed")
	reg.saveErr = errors.New("store count save failed")
	require.NoError(t, p.DetachFile(ctx, store.ID, attached.ID))
	reg.saveErr = nil
	stale, err := reg.GetStore(ctx, store.ID)
	require.NoError(t, err)
	require.Equal(t, FileCounts{Completed: 1, Total: 1}, stale.FileCounts)
	require.NoError(t, p.Stop(ctx))
	restarted := loadPipeline(t, reg, backend, dir, &mockEmbedder{dim: 3})
	checkCounts(t, restarted, store.ID, FileCounts{})
	healed, err := reg.GetStore(ctx, store.ID)
	require.NoError(t, err)
	require.Equal(t, FileCounts{}, healed.FileCounts)
}

type cleanupBackend struct {
	*mutationBackend
	cleanupErr error
}

func (b *cleanupBackend) DeleteByFileID(ctx context.Context, store, file string) error {
	if b.cleanupErr != nil {
		return b.cleanupErr
	}
	return b.MemoryBackend.DeleteByFileID(ctx, store, file)
}

func TestAttachmentReconciliationRetry(t *testing.T) {
	ctx := t.Context()
	reg := newAttachmentRegistry()
	backend := &cleanupBackend{mutationBackend: &mutationBackend{MemoryBackend: NewMemoryBackend(MemoryBackendConfig{})}}
	mgr := NewManager(backend, reg, 3, BackendTypeMemory)
	store, err := mgr.CreateStore(ctx, CreateStoreRequest{Name: "retry"})
	require.NoError(t, err)
	p := NewIngestionPipeline(backend, nil, mgr, nil, PipelineConfig{Registry: reg})
	require.NoError(t, reg.SaveVectorStoreFile(ctx, &VectorStoreFile{ID: "orphan", VectorStoreID: "gone", FileID: "file", Status: "completed"}))
	reg.detachErr = errors.New("orphan cleanup")
	require.ErrorIs(t, p.LoadFromRegistry(ctx), reg.detachErr)
	reg.detachErr = nil
	require.NoError(t, reg.SaveVectorStoreFile(ctx, &VectorStoreFile{ID: "a", VectorStoreID: store.ID, FileID: "file", Status: "in_progress"}))
	backend.cleanupErr = errors.New("delete chunks")
	require.ErrorIs(t, p.LoadFromRegistry(ctx), backend.cleanupErr)
	backend.checkErr = errors.New("check collection")
	require.ErrorIs(t, p.LoadFromRegistry(ctx), backend.checkErr)
	backend.cleanupErr, backend.checkErr = nil, nil
	reg.attachmentErr = errors.New("write status")
	require.ErrorIs(t, p.LoadFromRegistry(ctx), reg.attachmentErr)
	saved := findAttachment(t, reg, "a")
	require.NotNil(t, saved)
	require.Equal(t, "in_progress", saved.Status)
	reg.attachmentErr = nil
	reg.saveErr = errors.New("write counts")
	require.ErrorIs(t, p.LoadFromRegistry(ctx), reg.saveErr)
	require.Empty(t, p.ListFileStatuses(store.ID))
	reg.saveErr = nil
	require.NoError(t, p.LoadFromRegistry(ctx))
	checkCounts(t, p, store.ID, FileCounts{Failed: 1, Total: 1})
	reg.saved = nil
	require.NoError(t, p.LoadFromRegistry(ctx))
	require.Empty(t, reg.saved)
}

func TestDuplicateAttachment(t *testing.T) {
	ctx := t.Context()
	reg := newAttachmentRegistry()
	gate := newBlockingEmbedder(3)
	p := loadPipeline(t, reg, NewMemoryBackend(MemoryBackendConfig{}), t.TempDir(), gate)
	defer gate.releaseAll()
	vs, err := p.manager.CreateStore(ctx, CreateStoreRequest{Name: "one"})
	require.NoError(t, err)
	file, err := p.fileStore.Save("doc.txt", []byte("body"), "assistants")
	require.NoError(t, err)
	first, err := p.AttachFile(vs.ID, file.ID, nil)
	require.NoError(t, err)
	duplicate := func(id, status string, want FileCounts) {
		t.Helper()
		_, duplicateErr := p.AttachFile(vs.ID, id, nil)
		require.ErrorIs(t, duplicateErr, ErrFileAlreadyAttached)
		require.ErrorContains(t, duplicateErr, "(status: "+status+")")
		checkCounts(t, p, vs.ID, want)
		require.Len(t, p.ListFileStatuses(vs.ID), want.Total)
	}
	duplicate(file.ID, "in_progress", FileCounts{InProgress: 1, Total: 1})
	gate.releaseAll()
	awaitAttachment(t, p, first.ID, "completed")
	duplicate(file.ID, "completed", FileCounts{Completed: 1, Total: 1})
	require.NoError(t, p.DetachFile(ctx, vs.ID, first.ID))
	next, err := p.AttachFile(vs.ID, file.ID, nil)
	require.NoError(t, err)
	require.NotEqual(t, first.ID, next.ID)
	awaitAttachment(t, p, next.ID, "completed")
	empty, err := p.fileStore.Save("blank.txt", []byte("  "), "assistants")
	require.NoError(t, err)
	failed, err := p.AttachFile(vs.ID, empty.ID, nil)
	require.NoError(t, err)
	awaitAttachment(t, p, failed.ID, "failed")
	duplicate(empty.ID, "failed", FileCounts{Completed: 1, Failed: 1, Total: 2})
}

func TestAttachmentPersistenceRollbackAndDeletion(t *testing.T) {
	ctx := t.Context()
	reg := newAttachmentRegistry()
	backend := NewMemoryBackend(MemoryBackendConfig{})
	p := loadPipeline(t, reg, backend, t.TempDir(), &mockEmbedder{dim: 3})
	store, err := p.manager.CreateStore(ctx, CreateStoreRequest{Name: "retry"})
	require.NoError(t, err)
	file, err := p.fileStore.Save("doc.txt", []byte("body"), "assistants")
	require.NoError(t, err)
	attach := func() (*VectorStoreFile, error) { return p.AttachFile(store.ID, file.ID, nil) }
	reg.attachmentErr = errors.New("persist attachment")
	_, err = attach()
	require.ErrorIs(t, err, reg.attachmentErr)
	reg.attachmentErr = nil
	reg.saveErr = errors.New("persist counts")
	_, err = attach()
	require.ErrorIs(t, err, reg.saveErr)
	files, err := reg.ListVectorStoreFiles(ctx)
	require.NoError(t, err)
	require.Empty(t, files)
	require.Empty(t, p.ListFileStatuses(store.ID))
	checkCounts(t, p, store.ID, FileCounts{})
	reg.detachErr = errors.New("delete attachment")
	_, err = attach()
	require.ErrorIs(t, err, reg.saveErr)
	require.ErrorIs(t, err, reg.detachErr)
	reg.saveErr, reg.detachErr = nil, nil
	retained := p.ListFileStatuses(store.ID)
	require.Len(t, retained, 1)
	require.Equal(t, "failed", retained[0].Status)
	require.NotNil(t, retained[0].LastError)
	require.Equal(t, "attach_failed", retained[0].LastError.Code)
	checkCounts(t, p, store.ID, FileCounts{Failed: 1, Total: 1})
	_, err = attach()
	require.ErrorIs(t, err, ErrFileAlreadyAttached)
	require.NoError(t, p.DetachFile(ctx, store.ID, retained[0].ID))
	require.Empty(t, p.ListFileStatuses(store.ID))
	checkCounts(t, p, store.ID, FileCounts{})
	files, err = reg.ListVectorStoreFiles(ctx)
	require.NoError(t, err)
	require.Empty(t, files)
	persistedStore, err := reg.GetStore(ctx, store.ID)
	require.NoError(t, err)
	require.Equal(t, FileCounts{}, persistedStore.FileCounts)
	attached, err := attach()
	require.NoError(t, err)
	awaitAttachment(t, p, attached.ID, "completed")
	reg.detachErr = errors.New("detach")
	require.ErrorIs(t, p.DetachFile(ctx, store.ID, attached.ID), reg.detachErr)
	checkCounts(t, p, store.ID, FileCounts{Completed: 1, Total: 1})
	require.NotNil(t, findAttachment(t, reg, attached.ID))
	_, err = attach()
	require.ErrorIs(t, err, ErrFileAlreadyAttached)
	reg.detachErr = nil
	require.NoError(t, p.DetachFile(ctx, store.ID, attached.ID))
	attached, err = attach()
	require.NoError(t, err)
	awaitAttachment(t, p, attached.ID, "completed")
	reg.purgeErr = errors.New("delete attachments by store")
	require.ErrorIs(t, p.manager.DeleteStore(ctx, store.ID), reg.purgeErr)
	exists, err := backend.CollectionExists(ctx, store.ID)
	require.NoError(t, err)
	require.False(t, exists)
	_, err = reg.GetStore(ctx, store.ID)
	require.NoError(t, err)
	require.NotNil(t, findAttachment(t, reg, attached.ID))
	reg.purgeErr = nil
	reg.deleteErr = errors.New("delete store")
	require.ErrorIs(t, p.manager.DeleteStore(ctx, store.ID), reg.deleteErr)
	require.Nil(t, findAttachment(t, reg, attached.ID))
	reg.deleteErr = nil
	require.NoError(t, p.manager.DeleteStore(ctx, store.ID))
	require.Empty(t, p.ListFileStatuses(store.ID))
	require.Empty(t, p.byStoreFile)

	cb := &cleanupBackend{mutationBackend: &mutationBackend{MemoryBackend: NewMemoryBackend(MemoryBackendConfig{})}}
	cp := NewIngestionPipeline(cb, nil, NewManager(cb, reg, 3, BackendTypeMemory), nil, PipelineConfig{Registry: reg})
	require.NoError(t, cp.manager.LoadFromRegistry(ctx))
	dropped, err := cp.manager.CreateStore(ctx, CreateStoreRequest{Name: "dropped"})
	require.NoError(t, err)
	require.NoError(t, reg.SaveVectorStoreFile(ctx, &VectorStoreFile{ID: "vsf_missing_col", VectorStoreID: dropped.ID, FileID: "f_missing_col", Status: "completed"}))
	require.NoError(t, cp.LoadFromRegistry(ctx))
	require.NoError(t, cb.DeleteCollection(ctx, dropped.ID))
	cb.checkErr = errors.New("backend unavailable")
	require.ErrorIs(t, cp.DetachFile(ctx, dropped.ID, "vsf_missing_col"), cb.checkErr)
	cb.checkErr = nil
	require.NoError(t, cp.backend.CreateCollection(ctx, dropped.ID, 3))
	cb.cleanupErr = errors.New("delete failed while collection exists")
	require.ErrorIs(t, cp.DetachFile(ctx, dropped.ID, "vsf_missing_col"), cb.cleanupErr)
	cb.cleanupErr = nil
	require.NoError(t, cb.DeleteCollection(ctx, dropped.ID))
	require.NoError(t, cp.DetachFile(ctx, dropped.ID, "vsf_missing_col"))
	_, err = cp.GetFileStatus("vsf_missing_col")
	require.ErrorIs(t, err, ErrVectorStoreFileNotFound)
}

func TestAttachmentPublicationAndConcurrentDeletion(t *testing.T) {
	for _, operation := range []string{"detach", "delete store"} {
		t.Run(operation, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			reg := newAttachmentRegistry()
			started, release := make(chan struct{}), make(chan struct{})
			unblock := sync.OnceFunc(func() { close(release) })
			reg.beforeSave = func(ctx context.Context, file *VectorStoreFile) error {
				if file.Status == "completed" {
					close(started)
					select {
					case <-release:
					case <-ctx.Done():
						return ctx.Err()
					}
				}
				return nil
			}
			p := loadPipeline(t, reg, NewMemoryBackend(MemoryBackendConfig{}), t.TempDir(), &mockEmbedder{dim: 3})
			defer unblock()
			store, err := p.manager.CreateStore(ctx, CreateStoreRequest{Name: "race"})
			require.NoError(t, err)
			file, err := p.fileStore.Save("doc.txt", []byte("body"), "assistants")
			require.NoError(t, err)
			attached, err := p.AttachFile(store.ID, file.ID, nil)
			require.NoError(t, err)
			select {
			case <-started:
			case <-ctx.Done():
				t.Fatal(ctx.Err())
			}
			got, err := p.GetFileStatus(attached.ID)
			require.NoError(t, err)
			require.Equal(t, "completed", got.Status)
			checkCounts(t, p, store.ID, FileCounts{Completed: 1, Total: 1})
			done := make(chan error, 1)
			go func() {
				if operation == "detach" {
					done <- p.DetachFile(ctx, store.ID, attached.ID)
				} else {
					done <- p.manager.DeleteStore(ctx, store.ID)
				}
			}()
			select {
			case deleteErr := <-done:
				t.Fatalf("deletion returned before publication: %v", deleteErr)
			case <-time.After(20 * time.Millisecond):
			}
			unblock()
			require.NoError(t, <-done)
			require.NoError(t, p.Stop(ctx))
			require.Nil(t, findAttachment(t, reg, attached.ID))
			if operation == "detach" {
				checkCounts(t, p, store.ID, FileCounts{})
			}
		})
	}
}

func TestQueuedAttachmentPersistence(t *testing.T) {
	for _, stall := range []bool{false, true} {
		reg := newAttachmentRegistry()
		gate := newBlockingEmbedder(3)
		saved := make(chan struct{})
		reg.beforeSave = func(ctx context.Context, file *VectorStoreFile) error {
			if file.LastError != nil && file.LastError.Code == "pipeline_stopped" {
				close(saved)
				if stall {
					<-ctx.Done()
					return ctx.Err()
				}
			}
			return nil
		}
		p := loadPipeline(t, reg, NewMemoryBackend(MemoryBackendConfig{}), t.TempDir(), gate)
		defer gate.releaseAll()
		vs, createErr := p.manager.CreateStore(t.Context(), CreateStoreRequest{Name: "shutdown"})
		require.NoError(t, createErr)
		attach := func() string {
			file, err := p.fileStore.Save("doc.txt", []byte("body"), "assistants")
			require.NoError(t, err)
			attached, err := p.AttachFile(vs.ID, file.ID, nil)
			require.NoError(t, err)
			return attached.ID
		}
		attach()
		select {
		case <-gate.started:
		case <-time.After(5 * time.Second):
			t.Fatal("worker did not start")
		}
		queued := attach()
		ctx, cancel := context.WithTimeout(t.Context(), 250*time.Millisecond)
		stopped := make(chan error, 1)
		go func() { stopped <- p.Stop(ctx) }()
		select {
		case <-saved:
		case <-ctx.Done():
			cancel()
			t.Fatal("queued status was not saved")
		}
		if stall {
			got, err := p.GetFileStatus(queued)
			require.NoError(t, err)
			require.Equal(t, "failed", got.Status)
			checkCounts(t, p, vs.ID, FileCounts{InProgress: 1, Failed: 1, Total: 2})
		}
		gate.releaseAll()
		stopErr := <-stopped
		cancel()
		if stall {
			require.ErrorIs(t, stopErr, context.DeadlineExceeded)
			require.NoError(t, p.Stop(nil))
		} else {
			require.NoError(t, stopErr)
			got := findAttachment(t, reg, queued)
			require.NotNil(t, got)
			require.Equal(t, "failed", got.Status)
			require.Equal(t, "pipeline_stopped", got.LastError.Code)
		}
		checkCounts(t, p, vs.ID, FileCounts{Completed: 1, Failed: 1, Total: 2})
	}
}

func TestStopDoesNotHangBehindInFlightAttachOrDetach(t *testing.T) {
	for _, tc := range []struct {
		name          string
		rollbackFails bool
	}{
		{name: "stop during attach persistence rolls back cleanly"},
		{name: "stop during attach persistence retains failed attachment on rollback error", rollbackFails: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			reg := newAttachmentRegistry()
			if tc.rollbackFails {
				reg.detachErr = errors.New("delete attachment")
			}
			saving, releaseSave := make(chan struct{}), make(chan struct{})
			unblockSave := sync.OnceFunc(func() { close(releaseSave) })
			defer unblockSave()
			reg.beforeSave = func(saveCtx context.Context, file *VectorStoreFile) error {
				if file.Status == "in_progress" {
					close(saving)
					select {
					case <-releaseSave:
					case <-saveCtx.Done():
						return saveCtx.Err()
					}
				}
				return nil
			}
			p := loadPipeline(t, reg, NewMemoryBackend(MemoryBackendConfig{}), t.TempDir(), &mockEmbedder{dim: 3})
			store, err := p.manager.CreateStore(ctx, CreateStoreRequest{Name: "attach-stop"})
			require.NoError(t, err)
			file, err := p.fileStore.Save("doc.txt", []byte("body"), "assistants")
			require.NoError(t, err)
			attachErr := make(chan error, 1)
			go func() {
				_, callErr := p.AttachFileContext(ctx, store.ID, file.ID, nil)
				attachErr <- callErr
			}()
			select {
			case <-saving:
			case <-ctx.Done():
				t.Fatal("attach did not reach persistence")
			}
			stopCtx, stopCancel := context.WithTimeout(ctx, 250*time.Millisecond)
			defer stopCancel()
			require.NoError(t, p.Stop(stopCtx))
			unblockSave()
			err = <-attachErr
			require.ErrorIs(t, err, ErrPipelineNotRunning)
			if !tc.rollbackFails {
				require.Empty(t, p.ListFileStatuses(store.ID))
				files, listErr := reg.ListVectorStoreFiles(ctx)
				require.NoError(t, listErr)
				require.Empty(t, files)
				checkCounts(t, p, store.ID, FileCounts{})
				return
			}
			require.ErrorIs(t, err, reg.detachErr)
			reg.detachErr = nil
			retained := p.ListFileStatuses(store.ID)
			require.Len(t, retained, 1)
			require.Equal(t, "failed", retained[0].Status)
			require.NotNil(t, retained[0].LastError)
			require.Equal(t, "attach_failed", retained[0].LastError.Code)
			checkCounts(t, p, store.ID, FileCounts{Failed: 1, Total: 1})
			require.NoError(t, p.DetachFile(ctx, store.ID, retained[0].ID))
			require.Empty(t, p.ListFileStatuses(store.ID))
			checkCounts(t, p, store.ID, FileCounts{})
			files, listErr := reg.ListVectorStoreFiles(ctx)
			require.NoError(t, listErr)
			require.Empty(t, files)
		})
	}

	t.Run("slow backend detach does not block attach on another store or stop", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()
		reg := newAttachmentRegistry()
		mem := NewMemoryBackend(MemoryBackendConfig{})
		backend := &detachOverlapBackend{MemoryBackend: mem, deletes: make(chan detachOverlapDelete, 1)}
		p := loadPipeline(t, reg, backend, t.TempDir(), &mockEmbedder{dim: 3})
		storeA, err := p.manager.CreateStore(ctx, CreateStoreRequest{Name: "a"})
		require.NoError(t, err)
		storeB, err := p.manager.CreateStore(ctx, CreateStoreRequest{Name: "b"})
		require.NoError(t, err)
		file, err := p.fileStore.Save("doc.txt", []byte("body"), "assistants")
		require.NoError(t, err)
		attachedA, err := p.AttachFile(storeA.ID, file.ID, nil)
		require.NoError(t, err)
		awaitAttachment(t, p, attachedA.ID, "completed")
		detachDone := make(chan error, 1)
		go func() { detachDone <- p.DetachFile(ctx, storeA.ID, attachedA.ID) }()
		var gate detachOverlapDelete
		select {
		case gate = <-backend.deletes:
		case <-ctx.Done():
			t.Fatal("detach did not reach backend")
		}
		attachedB, err := p.AttachFileContext(ctx, storeB.ID, file.ID, nil)
		require.NoError(t, err)
		awaitAttachment(t, p, attachedB.ID, "completed")
		stopCtx, stopCancel := context.WithTimeout(ctx, 250*time.Millisecond)
		defer stopCancel()
		require.NoError(t, p.Stop(stopCtx))
		close(gate.release)
		require.NoError(t, <-detachDone)
		checkCounts(t, p, storeA.ID, FileCounts{})
		checkCounts(t, p, storeB.ID, FileCounts{Completed: 1, Total: 1})
	})
}
