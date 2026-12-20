package vectorstore

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

type mutationRegistry struct {
	*MemoryMetadataRegistry
	saveErr, deleteErr error
	saved              []string
	fileCtx            context.Context
}

func (r *mutationRegistry) SaveStore(ctx context.Context, vs *VectorStore) error {
	r.saved = append(r.saved, vs.ID)
	if r.saveErr != nil {
		return r.saveErr
	}
	return r.MemoryMetadataRegistry.SaveStore(ctx, vs)
}

func (r *mutationRegistry) DeleteStore(ctx context.Context, id string) error {
	if r.deleteErr != nil {
		return r.deleteErr
	}
	return r.MemoryMetadataRegistry.DeleteStore(ctx, id)
}

func (r *mutationRegistry) SaveFile(ctx context.Context, file *FileRecord) error {
	r.fileCtx = ctx
	if r.saveErr != nil {
		return r.saveErr
	}
	return r.MemoryMetadataRegistry.SaveFile(ctx, file)
}

func (r *mutationRegistry) DeleteFile(ctx context.Context, id string) error {
	r.fileCtx = ctx
	if r.deleteErr != nil {
		return r.deleteErr
	}
	return r.MemoryMetadataRegistry.DeleteFile(ctx, id)
}

type mutationBackend struct {
	*MemoryBackend
	deleteErr, checkErr error
	bounded             bool
}

func (b *mutationBackend) DeleteCollection(ctx context.Context, id string) error {
	deadline, ok := ctx.Deadline()
	b.bounded = ok && time.Until(deadline) <= 5*time.Second && ctx.Err() == nil
	if b.deleteErr != nil {
		return b.deleteErr
	}
	return b.MemoryBackend.DeleteCollection(ctx, id)
}

func (b *mutationBackend) CollectionExists(ctx context.Context, id string) (bool, error) {
	if b.checkErr != nil {
		return false, b.checkErr
	}
	return b.MemoryBackend.CollectionExists(ctx, id)
}

func TestStoreMutationRollbackAndRetry(t *testing.T) {
	ctx := t.Context()
	reg := &mutationRegistry{MemoryMetadataRegistry: NewMemoryMetadataRegistry(), saveErr: errors.New("save failed")}
	backend := &mutationBackend{MemoryBackend: NewMemoryBackend(MemoryBackendConfig{})}
	m := NewManager(backend, reg, 3, BackendTypeMemory)
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	req := CreateStoreRequest{Name: "original"}
	if vs, err := m.CreateStore(cancelled, req); vs != nil || !errors.Is(err, reg.saveErr) || !backend.bounded || len(backend.collections) != 0 || len(m.ListStores(ListStoresParams{})) != 0 {
		t.Fatalf("create leaked state: %+v, %v, bounded rollback = %t", vs, err, backend.bounded)
	}
	backend.deleteErr = errors.New("delete collection failed")
	if _, err := m.CreateStore(ctx, req); !errors.Is(err, reg.saveErr) || !errors.Is(err, backend.deleteErr) {
		t.Fatalf("missing rollback failure: %v", err)
	}
	reg.saveErr = nil
	vs, err := m.CreateStore(ctx, req)
	if err != nil {
		t.Fatal(err)
	}
	reg.saveErr = errors.New("update failed")
	name := "changed"
	if result, err := m.UpdateStore(ctx, vs.ID, UpdateStoreRequest{Name: &name}); result != nil || !errors.Is(err, reg.saveErr) {
		t.Fatalf("update = %+v, %v", result, err)
	}
	checkRetained := func() {
		t.Helper()
		got, err := m.GetStore(vs.ID)
		durable, regErr := reg.GetStore(ctx, vs.ID)
		if err != nil || regErr != nil || got.Name != req.Name || durable.Name != req.Name {
			t.Fatalf("store lost or changed: %+v %v, registry: %+v %v", got, err, durable, regErr)
		}
	}
	checkRetained()
	for _, backend.checkErr = range []error{nil, errors.New("check failed")} {
		if err := m.DeleteStore(ctx, vs.ID); !errors.Is(err, backend.deleteErr) || (backend.checkErr != nil && !errors.Is(err, backend.checkErr)) {
			t.Fatalf("backend failure = %v", err)
		}
		checkRetained()
	}
	backend.deleteErr, backend.checkErr = nil, nil
	reg.deleteErr = errors.New("registry delete failed")
	if err := m.DeleteStore(ctx, vs.ID); !errors.Is(err, reg.deleteErr) {
		t.Fatal(err)
	}
	checkRetained()
	if exists, err := backend.CollectionExists(ctx, vs.ID); err != nil || exists {
		t.Fatalf("collection still exists: %t, %v", exists, err)
	}
	reg.deleteErr = nil
	if err := m.DeleteStore(ctx, vs.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := m.GetStore(vs.ID); !errors.Is(err, ErrStoreNotFound) {
		t.Fatalf("store after retry: %v", err)
	}
}

func TestFailQueuedFileCountsContinuesAfterErrors(t *testing.T) {
	reg := &mutationRegistry{MemoryMetadataRegistry: NewMemoryMetadataRegistry(), saveErr: errors.New("save failed")}
	m := NewManager(NewMemoryBackend(MemoryBackendConfig{}), reg, 3, BackendTypeMemory)
	for _, id := range []string{"a", "b"} {
		m.stores[id] = &VectorStore{ID: id, FileCounts: FileCounts{InProgress: 1, Total: 1}}
	}
	err := m.failQueuedFileCounts(t.Context(), map[string]int{"missing": 1, "a": 1, "b": 1})
	if !errors.Is(err, ErrStoreNotFound) || !errors.Is(err, reg.saveErr) || len(reg.saved) != 2 {
		t.Fatalf("saved %v, failures %v", reg.saved, err)
	}
	for _, vs := range m.ListStores(ListStoresParams{}) {
		if vs.FileCounts != (FileCounts{Failed: 1, Total: 1}) {
			t.Fatalf("%s counts: %+v", vs.ID, vs.FileCounts)
		}
	}
}

func TestFileMutationRollbackAndRetry(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	reg := &mutationRegistry{MemoryMetadataRegistry: NewMemoryMetadataRegistry(), saveErr: errors.New("save failed")}
	dir := t.TempDir()
	fs, err := NewFileStore(dir, reg)
	if err != nil {
		t.Fatal(err)
	}
	file, err := fs.SaveFromReaderContext(ctx, "doc.txt", strings.NewReader("body"), "assistants")
	if file != nil || !errors.Is(err, reg.saveErr) || reg.fileCtx != ctx || len(fs.List()) != 0 {
		t.Fatalf("failed save: %+v %v", file, err)
	}
	if entries, readErr := os.ReadDir(filepath.Join(dir, "files")); readErr != nil || len(entries) != 0 {
		t.Fatalf("failed upload remained on disk: %v %v", entries, readErr)
	}
	reg.saveErr = nil
	file, err = fs.Save("doc.txt", []byte("body"), "assistants")
	if err != nil {
		t.Fatal(err)
	}
	reg.deleteErr = errors.New("delete failed")
	if err := fs.DeleteContext(ctx, file.ID); !errors.Is(err, reg.deleteErr) || reg.fileCtx != ctx {
		t.Fatalf("delete error: %v", err)
	}
	if _, err := fs.Get(file.ID); err != nil {
		t.Fatalf("file lost before retry: %v", err)
	}
	if _, err := fs.Read(file.ID); !errors.Is(err, os.ErrNotExist) || !errors.Is(err, ErrFileNotFound) {
		t.Fatalf("file still readable: %v", err)
	}
	reg.deleteErr = nil
	if err := fs.Delete(file.ID); err != nil {
		t.Fatal(err)
	}
	_, getErr := fs.Get(file.ID)
	_, readErr := fs.Read(file.ID)
	for _, err := range []error{getErr, readErr, fs.Delete(file.ID), fs.DeleteContext(ctx, file.ID)} {
		if !errors.Is(err, ErrFileNotFound) || !strings.Contains(err.Error(), "file not found") {
			t.Fatalf("missing file error: %v", err)
		}
	}
}
