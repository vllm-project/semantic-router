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
	"sort"
	"sync"
	"time"
)

// ErrStoreNotFound reports a vector store ID the manager does not hold.
var ErrStoreNotFound = errors.New("vector store not found")

// Manager orchestrates vector store CRUD operations, coordinates between
// the metadata registry and the vector backend, and keeps an in-memory
// index for fast lookups.
type Manager struct {
	backend               VectorStoreBackend
	registry              StoreRegistry
	writeMu               sync.Mutex
	onStoreDeleting       func(context.Context, string) error
	onStoreMetadataDelete func(context.Context, string) error
	onStoreDeleted        func(string)
	mu                    sync.RWMutex
	stores                map[string]*VectorStore // id -> store
	embeddingDim          int
	defaultBackendType    string
	embeddingIdentity     string
}

// NewManager creates a new vector store manager.
func NewManager(backend VectorStoreBackend, registry StoreRegistry, embeddingDim int, backendType string, options ...ManagerOption) *Manager {
	m := &Manager{
		backend:            backend,
		registry:           registry,
		stores:             make(map[string]*VectorStore),
		embeddingDim:       embeddingDim,
		defaultBackendType: backendType,
	}
	for _, option := range options {
		option(m)
	}
	return m
}

// LoadFromRegistry populates the in-memory index from the durable
// StoreRegistry. Call once during startup.
func (m *Manager) LoadFromRegistry(ctx context.Context) error {
	m.writeMu.Lock()
	defer m.writeMu.Unlock()
	stores, err := m.registry.ListStores(ctx)
	if err != nil {
		return fmt.Errorf("load vector store registry: %w", err)
	}

	m.mu.Lock()
	defer m.mu.Unlock()
	for _, vs := range stores {
		m.stores[vs.ID] = cloneVectorStore(vs)
	}
	return nil
}

// CreateStoreRequest holds parameters for creating a vector store.
type CreateStoreRequest struct {
	Name         string                 `json:"name"`
	ExpiresAfter *ExpirationPolicy      `json:"expires_after,omitempty"`
	Metadata     map[string]interface{} `json:"metadata,omitempty"`
}

// UpdateStoreRequest holds parameters for updating a vector store.
type UpdateStoreRequest struct {
	Name         *string                `json:"name,omitempty"`
	ExpiresAfter *ExpirationPolicy      `json:"expires_after,omitempty"`
	Metadata     map[string]interface{} `json:"metadata,omitempty"`
}

// ListStoresParams holds parameters for listing vector stores.
type ListStoresParams struct {
	Limit  int    // max results (default 20, max 100)
	Order  string // "asc" or "desc" (default "desc")
	After  string // cursor for pagination
	Before string // cursor for pagination
}

// CreateStore creates a new vector store and its backing collection.
func (m *Manager) CreateStore(ctx context.Context, req CreateStoreRequest) (*VectorStore, error) {
	if err := validateClientMetadata(req.Metadata); err != nil {
		return nil, err
	}
	if err := m.validateEmbeddingBackend(); err != nil {
		return nil, err
	}
	m.writeMu.Lock()
	defer m.writeMu.Unlock()
	id := GenerateVectorStoreID()

	if err := m.backend.CreateCollection(ctx, id, m.embeddingDim); err != nil {
		return nil, fmt.Errorf("failed to create backend collection: %w", err)
	}

	vs := &VectorStore{
		ID:           id,
		Object:       "vector_store",
		Name:         req.Name,
		CreatedAt:    time.Now().Unix(),
		Status:       "active",
		FileCounts:   FileCounts{},
		ExpiresAfter: cloneExpirationPolicy(req.ExpiresAfter),
		Metadata:     cloneMetadata(req.Metadata),
		BackendType:  m.defaultBackendType,
	}
	if m.embeddingIdentity != "" {
		if vs.Metadata == nil {
			vs.Metadata = make(map[string]interface{})
		}
		vs.Metadata[EmbeddingIdentityMetadataKey] = m.embeddingIdentity
	}

	if err := m.saveStore(ctx, vs); err != nil {
		rollbackCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
		defer cancel()
		if rollbackErr := m.backend.DeleteCollection(rollbackCtx, id); rollbackErr != nil {
			return nil, errors.Join(err, fmt.Errorf("roll back collection %s: %w", id, rollbackErr))
		}
		return nil, err
	}
	return cloneVectorStore(vs), nil
}

func (m *Manager) saveStore(ctx context.Context, vs *VectorStore) error {
	if err := m.registry.SaveStore(ctx, cloneVectorStore(vs)); err != nil {
		return fmt.Errorf("persist vector store metadata: %w", err)
	}
	m.mu.Lock()
	m.stores[vs.ID] = vs
	m.mu.Unlock()
	return nil
}

// GetStore returns a vector store by ID.
func (m *Manager) GetStore(id string) (*VectorStore, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	vs, ok := m.stores[id]
	if !ok {
		return nil, fmt.Errorf("%w: %s", ErrStoreNotFound, id)
	}
	return cloneVectorStore(vs), nil
}

// ListStores returns vector stores with pagination.
func (m *Manager) ListStores(params ListStoresParams) []*VectorStore {
	params = normalizeListStoresParams(params)

	m.mu.RLock()
	all := make([]*VectorStore, 0, len(m.stores))
	for _, vs := range m.stores {
		all = append(all, cloneVectorStore(vs))
	}
	m.mu.RUnlock()

	sortVectorStores(all, params.Order)
	return pageVectorStores(all, params)
}

func normalizeListStoresParams(params ListStoresParams) ListStoresParams {
	if params.Limit <= 0 {
		params.Limit = 20
	}
	if params.Limit > 100 {
		params.Limit = 100
	}
	if params.Order != "asc" {
		params.Order = "desc"
	}
	return params
}

func sortVectorStores(stores []*VectorStore, order string) {
	if order == "asc" {
		sort.Slice(stores, func(i, j int) bool {
			if stores[i].CreatedAt != stores[j].CreatedAt {
				return stores[i].CreatedAt < stores[j].CreatedAt
			}
			return stores[i].ID < stores[j].ID
		})
	} else {
		sort.Slice(stores, func(i, j int) bool {
			if stores[i].CreatedAt != stores[j].CreatedAt {
				return stores[i].CreatedAt > stores[j].CreatedAt
			}
			return stores[i].ID > stores[j].ID
		})
	}
}

func pageVectorStores(all []*VectorStore, params ListStoresParams) []*VectorStore {
	startIdx := 0
	endIdx := len(all)

	if params.After != "" {
		for i, vs := range all {
			if vs.ID == params.After {
				startIdx = i + 1
				break
			}
		}
	}
	if params.Before != "" {
		for i, vs := range all {
			if vs.ID == params.Before {
				startIdx = max(0, i-params.Limit)
				endIdx = i
				break
			}
		}
	}

	// An empty page is still a JSON array: clients read "data" as a list.
	if startIdx >= endIdx {
		return []*VectorStore{}
	}

	end := startIdx + params.Limit
	if end > endIdx {
		end = endIdx
	}

	return all[startIdx:end]
}

// UpdateStore updates a vector store's metadata.
func (m *Manager) UpdateStore(ctx context.Context, id string, req UpdateStoreRequest) (*VectorStore, error) {
	if err := validateClientMetadata(req.Metadata); err != nil {
		return nil, err
	}
	m.writeMu.Lock()
	defer m.writeMu.Unlock()
	vs, err := m.GetStore(id)
	if err != nil {
		return nil, err
	}

	if req.Name != nil {
		vs.Name = *req.Name
	}
	if req.ExpiresAfter != nil {
		vs.ExpiresAfter = cloneExpirationPolicy(req.ExpiresAfter)
	}
	if req.Metadata != nil {
		identity, exists := vs.Metadata[EmbeddingIdentityMetadataKey]
		vs.Metadata = cloneMetadata(req.Metadata)
		if exists {
			vs.Metadata[EmbeddingIdentityMetadataKey] = identity
		}
	}
	if err := m.saveStore(ctx, vs); err != nil {
		return nil, err
	}
	return cloneVectorStore(vs), nil
}

func (m *Manager) registerLifecycleHooks(deleting, deleteMetadata func(context.Context, string) error, deleted func(string)) {
	m.writeMu.Lock()
	defer m.writeMu.Unlock()
	m.onStoreDeleting = deleting
	m.onStoreMetadataDelete = deleteMetadata
	m.onStoreDeleted = deleted
}

// DeleteStore deletes a vector store and its backing collection.
func (m *Manager) DeleteStore(ctx context.Context, id string) error {
	m.writeMu.Lock()
	defer m.writeMu.Unlock()
	m.mu.RLock()
	_, ok := m.stores[id]
	m.mu.RUnlock()
	if !ok {
		return fmt.Errorf("%w: %s", ErrStoreNotFound, id)
	}
	if m.onStoreDeleting != nil {
		if err := m.onStoreDeleting(ctx, id); err != nil {
			return fmt.Errorf("stop store ingestion: %w", err)
		}
	}
	if err := m.backend.DeleteCollection(ctx, id); err != nil {
		exists, checkErr := m.backend.CollectionExists(ctx, id)
		if checkErr != nil || exists {
			return fmt.Errorf("failed to delete backend collection: %w", errors.Join(err, checkErr))
		}
	}
	if m.onStoreMetadataDelete != nil {
		if err := m.onStoreMetadataDelete(ctx, id); err != nil {
			return fmt.Errorf("delete vector store attachments: %w", err)
		}
	}
	if err := m.registry.DeleteStore(ctx, id); err != nil {
		return fmt.Errorf("delete vector store metadata: %w", err)
	}
	m.mu.Lock()
	delete(m.stores, id)
	m.mu.Unlock()
	if m.onStoreDeleted != nil {
		m.onStoreDeleted(id)
	}
	return nil
}

// Backend returns the underlying vector store backend for direct operations.
func (m *Manager) Backend() VectorStoreBackend {
	return m.backend
}

// UpdateFileCounts updates the file counts for a vector store.
func (m *Manager) UpdateFileCounts(ctx context.Context, id string, fn func(*FileCounts)) error {
	m.writeMu.Lock()
	defer m.writeMu.Unlock()
	return m.updateFileCountsLocked(ctx, id, func(fc *FileCounts) bool {
		fn(fc)
		return true
	})
}

func (m *Manager) updateFileCountsLocked(ctx context.Context, id string, update func(*FileCounts) bool) error {
	snapshot, err := m.applyFileCountsLocked(id, update)
	if err != nil || snapshot == nil {
		return err
	}
	if err := m.registry.SaveStore(ctx, snapshot); err != nil {
		return fmt.Errorf("persist vector store metadata: %w", err)
	}
	return nil
}

func (m *Manager) applyFileCountsLocked(id string, update func(*FileCounts) bool) (*VectorStore, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	vs, ok := m.stores[id]
	if !ok {
		return nil, fmt.Errorf("%w: %s", ErrStoreNotFound, id)
	}
	if !update(&vs.FileCounts) {
		return nil, nil
	}
	return cloneVectorStore(vs), nil
}

func (m *Manager) reconcileFileCounts(ctx context.Context, countsByStore map[string]FileCounts) error {
	m.writeMu.Lock()
	defer m.writeMu.Unlock()
	m.mu.RLock()
	var changed []*VectorStore
	for id, vs := range m.stores {
		counts := countsByStore[id]
		if counts != vs.FileCounts {
			snapshot := cloneVectorStore(vs)
			snapshot.FileCounts = counts
			changed = append(changed, snapshot)
		}
	}
	m.mu.RUnlock()
	for _, vs := range changed {
		if err := m.saveStore(ctx, vs); err != nil {
			return fmt.Errorf("reconcile file counts for %s: %w", vs.ID, err)
		}
	}
	return nil
}

func (m *Manager) persistFileCountsLocked(ctx context.Context, id string, fn func(*FileCounts)) error {
	vs, err := m.GetStore(id)
	if err != nil {
		return err
	}
	fn(&vs.FileCounts)
	return m.saveStore(ctx, vs)
}

func (m *Manager) failQueuedFileCounts(ctx context.Context, failedByStore map[string]int) error {
	m.writeMu.Lock()
	defer m.writeMu.Unlock()
	snapshots, applyErr := m.applyQueuedFileCountsLocked(func() map[string]int {
		return failedByStore
	})
	return errors.Join(applyErr, m.persistStoresLocked(ctx, snapshots))
}

func (m *Manager) applyQueuedFileCountsLocked(collect func() map[string]int) ([]*VectorStore, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	failedByStore := collect()
	var errs []error
	snapshots := make([]*VectorStore, 0, len(failedByStore))
	for id, failed := range failedByStore {
		if failed <= 0 {
			continue
		}
		vs, ok := m.stores[id]
		if !ok {
			errs = append(errs, fmt.Errorf("%w: %s", ErrStoreNotFound, id))
			continue
		}
		vs.FileCounts.InProgress -= failed
		vs.FileCounts.Failed += failed
		snapshots = append(snapshots, cloneVectorStore(vs))
	}
	return snapshots, errors.Join(errs...)
}

func (m *Manager) persistStoresLocked(ctx context.Context, stores []*VectorStore) error {
	var errs []error
	for _, store := range stores {
		if err := ctx.Err(); err != nil {
			errs = append(errs, err)
			break
		}
		if err := m.registry.SaveStore(ctx, cloneVectorStore(store)); err != nil {
			errs = append(errs, fmt.Errorf("persist vector store metadata for %s: %w", store.ID, err))
		}
	}
	return errors.Join(errs...)
}
