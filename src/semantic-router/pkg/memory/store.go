package memory

import (
	"context"
	"sync"
)

// globalMemoryStore holds the global memory store instance for API access.
// Set by the ExtProc router during initialization.
var (
	globalMemoryStore Store
	globalStoreMu     sync.RWMutex
)

// SetGlobalMemoryStore sets the global memory store instance.
// Called by the ExtProc router after creating the memory store.
func SetGlobalMemoryStore(store Store) {
	globalStoreMu.Lock()
	defer globalStoreMu.Unlock()
	globalMemoryStore = store
}

// GetGlobalMemoryStore returns the global memory store instance.
// Returns nil if memory is not enabled or not yet initialized.
func GetGlobalMemoryStore() Store {
	globalStoreMu.RLock()
	defer globalStoreMu.RUnlock()
	return globalMemoryStore
}

// Store defines the interface for storing and retrieving memories.
// Implementations must be thread-safe.
type Store interface {
	// Store saves a new memory.
	// Returns error if the memory ID already exists.
	Store(ctx context.Context, memory *Memory) error

	// Retrieve performs semantic search for relevant memories.
	// Uses embedding-based similarity search.
	Retrieve(ctx context.Context, opts RetrieveOptions) ([]*RetrieveResult, error)

	// Get retrieves a memory by ID.
	// Returns nil and error if the memory doesn't exist.
	Get(ctx context.Context, id string) (*Memory, error)

	// Update merges a patch into an existing memory and errors if it is missing.
	// Nonzero Type, Content, ProjectID, Source, Importance, and provenance fields
	// replace their stored values. ID, UserID, CreatedAt, and retrieval history
	// come from the stored record, and UpdatedAt is refreshed.
	// An explicit embedding takes precedence. Otherwise the stored vector is
	// reused for unchanged content and regenerated when content changes or
	// the record has no vector.
	Update(ctx context.Context, id string, memory *Memory) error

	// List returns memories matching the filter criteria with pagination.
	// UserID is required. Returns memories sorted by created_at descending.
	List(ctx context.Context, opts ListOptions) (*ListResult, error)

	// Forget deletes a memory by ID.
	// Returns error if the memory doesn't exist.
	Forget(ctx context.Context, id string) error

	// ForgetByScope deletes all memories matching the scope.
	// Scope includes UserID (required), ProjectID (optional), Types (optional).
	ForgetByScope(ctx context.Context, scope MemoryScope) error

	// IsEnabled returns whether the store is enabled.
	IsEnabled() bool

	// CheckConnection verifies the store connection is healthy.
	CheckConnection(ctx context.Context) error

	// Close releases resources held by the store.
	Close() error
}
