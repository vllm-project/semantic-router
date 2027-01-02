package responsestore

import (
	"context"
	"fmt"
	"slices"
	"sort"
	"sync"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
)

// MemoryStore is an in-memory implementation of CombinedStore.
type MemoryStore struct {
	*memoryRecords
	closeOnce sync.Once
}

type memoryRecords struct {
	mu            sync.RWMutex
	owners        int
	responses     map[string]*responseapi.StoredResponse
	conversations map[string]*responseapi.StoredConversation
	enabled       bool
	ttl           time.Duration
	maxResponses  int
	maxConvs      int
	stopCleanup   chan struct{}
	cleanupDone   chan struct{}
}

// NewMemoryStore creates a new in-memory store.
func NewMemoryStore(config StoreConfig) (*MemoryStore, error) {
	ttl := DefaultTTL
	if config.TTLSeconds > 0 {
		ttl = time.Duration(config.TTLSeconds) * time.Second
	}
	maxResponses := config.Memory.MaxResponses
	if maxResponses <= 0 {
		maxResponses = 10000
	}
	maxConvs := config.Memory.MaxConversations
	if maxConvs <= 0 {
		maxConvs = 1000
	}
	store := &MemoryStore{memoryRecords: &memoryRecords{
		owners:        1,
		responses:     make(map[string]*responseapi.StoredResponse),
		conversations: make(map[string]*responseapi.StoredConversation),
		enabled:       config.Enabled,
		ttl:           ttl,
		maxResponses:  maxResponses,
		maxConvs:      maxConvs,
		stopCleanup:   make(chan struct{}),
		cleanupDone:   make(chan struct{}),
	}}
	go store.cleanupExpired()
	return store, nil
}

func (m *MemoryStore) IsEnabled() bool { return m != nil && m.memoryRecords != nil && m.enabled }

// ShareIfCompatible gives a new generation its own handle on retained records
// when its memory store settings match. Each handle closes independently.
func (m *MemoryStore) ShareIfCompatible(candidate *MemoryStore) (*MemoryStore, bool) {
	if !m.IsEnabled() || !candidate.IsEnabled() {
		return nil, false
	}
	if m.ttl != candidate.ttl || m.maxResponses != candidate.maxResponses || m.maxConvs != candidate.maxConvs {
		return nil, false
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.owners == 0 {
		return nil, false
	}
	m.owners++
	return &MemoryStore{memoryRecords: m.memoryRecords}, true
}

func (m *MemoryStore) CheckConnection(ctx context.Context) error {
	if !m.IsEnabled() {
		return ErrStoreDisabled
	}
	return nil
}

func (m *MemoryStore) Close() error {
	if m == nil || m.memoryRecords == nil {
		return nil
	}
	m.closeOnce.Do(func() {
		m.mu.Lock()
		m.owners--
		last := m.owners == 0
		m.mu.Unlock()
		if !last {
			return
		}
		if m.stopCleanup != nil {
			close(m.stopCleanup)
		}
		if m.cleanupDone != nil {
			<-m.cleanupDone
		}

		m.mu.Lock()
		defer m.mu.Unlock()
		m.responses = nil
		m.conversations = nil
	})
	return nil
}

func (m *MemoryStore) StoreResponse(ctx context.Context, response *responseapi.StoredResponse) error {
	if !m.IsEnabled() {
		return ErrStoreDisabled
	}
	if response == nil || response.ID == "" {
		return ErrInvalidInput
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, exists := m.responses[response.ID]; exists {
		return ErrAlreadyExists
	}
	if len(m.responses) >= m.maxResponses {
		m.evictOldestResponse()
	}
	if response.TTL.IsZero() {
		response.TTL = time.Now().Add(m.ttl)
	}
	stored := *response
	m.responses[response.ID] = &stored

	// Add to conversation index if ConversationID is set
	if response.ConversationID != "" {
		if conv, exists := m.conversations[response.ConversationID]; exists {
			conv.ResponseIDs = append(conv.ResponseIDs, response.ID)
			conv.UpdatedAt = time.Now().Unix()
		}
	}

	return nil
}

func (m *MemoryStore) GetResponse(ctx context.Context, responseID string) (*responseapi.StoredResponse, error) {
	if !m.IsEnabled() {
		return nil, ErrStoreDisabled
	}
	if responseID == "" {
		return nil, ErrInvalidID
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	response, exists := m.responses[responseID]
	if !exists {
		return nil, ErrNotFound
	}
	if !response.TTL.IsZero() && time.Now().After(response.TTL) {
		return nil, ErrNotFound
	}
	result := *response
	return &result, nil
}

func (m *MemoryStore) UpdateResponse(ctx context.Context, response *responseapi.StoredResponse) error {
	if !m.IsEnabled() {
		return ErrStoreDisabled
	}
	if response == nil || response.ID == "" {
		return ErrInvalidInput
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	current, exists := m.responses[response.ID]
	if !exists || (!current.TTL.IsZero() && !time.Now().Before(current.TTL)) {
		return ErrNotFound
	}
	stored := *response
	stored.Origin = current.Origin
	stored.TTL = current.TTL
	m.responses[response.ID] = &stored
	return nil
}

func (m *MemoryStore) DeleteResponse(ctx context.Context, responseID string) error {
	return m.DeleteResponseIf(ctx, responseID, func(responseapi.ResponseOrigin) error { return nil })
}

func (m *MemoryStore) DeleteResponseIf(_ context.Context, responseID string, authorize func(responseapi.ResponseOrigin) error) error {
	if !m.IsEnabled() {
		return ErrStoreDisabled
	}
	if authorize == nil {
		return ErrInvalidInput
	}
	if responseID == "" {
		return ErrInvalidID
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	current, exists := m.responses[responseID]
	if !exists || (!current.TTL.IsZero() && !time.Now().Before(current.TTL)) {
		return ErrNotFound
	}
	if err := authorize(current.Origin); err != nil {
		return err
	}
	delete(m.responses, responseID)
	return nil
}

func (m *MemoryStore) GetConversationChain(ctx context.Context, responseID string) ([]*responseapi.StoredResponse, error) {
	return m.ReadAuthorizedChain(ctx, responseID, func(responseapi.ResponseOrigin) error { return nil })
}

func (m *MemoryStore) ReadAuthorizedChain(_ context.Context, responseID string, authorize func(responseapi.ResponseOrigin) error) ([]*responseapi.StoredResponse, error) {
	if !m.IsEnabled() {
		return nil, ErrStoreDisabled
	}
	if authorize == nil {
		return nil, ErrInvalidInput
	}
	if responseID == "" {
		return nil, ErrInvalidID
	}
	chain, cycleAt, err := m.walkConversationChain(responseID, authorize)
	if cycleAt != "" {
		logging.Warnf("MemoryStore: circular reference detected at %s", cycleAt)
	}
	return chain, err
}

// walkConversationChain reads the chain, oldest first. A cycle comes back
// as the ID where it closed, so GetConversationChain can log it once the lock is
// released: a blocked log sink would otherwise stall every writer.
func (m *MemoryStore) walkConversationChain(responseID string, authorize func(responseapi.ResponseOrigin) error) ([]*responseapi.StoredResponse, string, error) {
	chain, cycleAt, err := m.collectConversationChain(responseID, authorize)
	if err != nil {
		return nil, cycleAt, err
	}
	// The links are followed from the leaf to the root, so reverse once with the read lock released.
	slices.Reverse(chain)
	return chain, "", nil
}

// collectConversationChain reads the chain under the read lock, appending each
// link as it is read in chain order (newest first).
func (m *MemoryStore) collectConversationChain(responseID string, authorize func(responseapi.ResponseOrigin) error) ([]*responseapi.StoredResponse, string, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	var chain []*responseapi.StoredResponse
	currentID := responseID
	visited := make(map[string]bool)

	// Maximum chain length to prevent infinite loops, mirroring the Redis backend.
	const maxChainLength = 1000

	for currentID != "" && len(chain) < maxChainLength {
		// Prevent circular references from looping forever while holding the read lock.
		// A cycle is corrupt data: the conversation it describes cannot be
		// reconstructed, so it fails instead of serving a prefix of it.
		if visited[currentID] {
			return nil, currentID, fmt.Errorf("response chain loops back to %s", currentID)
		}
		visited[currentID] = true

		response, exists := m.responses[currentID]
		if !exists || (!response.TTL.IsZero() && time.Now().After(response.TTL)) {
			// A gap anywhere in the chain leaves the history incomplete. The
			// caller answers previous_response_not_found instead of continuing
			// with the remainder as if it were the whole conversation.
			return nil, "", ErrNotFound
		}
		if err := authorize(response.Origin); err != nil {
			return nil, "", err
		}
		result := *response
		chain = append(chain, &result)
		currentID = response.PreviousResponseID
	}
	if currentID != "" {
		// The walk stopped at the cap with history still ahead of it.
		return nil, "", fmt.Errorf("response chain is longer than %d entries", maxChainLength)
	}
	if len(chain) == 0 {
		return nil, "", ErrNotFound
	}
	return chain, "", nil
}

func (m *MemoryStore) ListResponsesByConversation(ctx context.Context, conversationID string, opts ListOptions) ([]*responseapi.StoredResponse, error) {
	if !m.IsEnabled() {
		return nil, ErrStoreDisabled
	}
	if conversationID == "" {
		return nil, ErrInvalidID
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	conv, exists := m.conversations[conversationID]
	if !exists {
		return nil, ErrNotFound
	}
	var responses []*responseapi.StoredResponse
	for _, respID := range conv.ResponseIDs {
		if resp, exists := m.responses[respID]; exists {
			if resp.TTL.IsZero() || time.Now().Before(resp.TTL) {
				result := *resp
				responses = append(responses, &result)
			}
		}
	}
	responses = ApplyListOptions(responses, opts)
	return responses, nil
}

func (m *MemoryStore) CreateConversation(ctx context.Context, conversation *responseapi.StoredConversation) error {
	if !m.IsEnabled() {
		return ErrStoreDisabled
	}
	if conversation == nil || conversation.ID == "" {
		return ErrInvalidInput
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, exists := m.conversations[conversation.ID]; exists {
		return ErrAlreadyExists
	}
	if len(m.conversations) >= m.maxConvs {
		m.evictOldestConversation()
	}
	if conversation.TTL.IsZero() {
		conversation.TTL = time.Now().Add(m.ttl)
	}
	stored := *conversation
	m.conversations[conversation.ID] = &stored
	return nil
}

func (m *MemoryStore) GetConversation(ctx context.Context, conversationID string) (*responseapi.StoredConversation, error) {
	if !m.IsEnabled() {
		return nil, ErrStoreDisabled
	}
	if conversationID == "" {
		return nil, ErrInvalidID
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	conv, exists := m.conversations[conversationID]
	if !exists {
		return nil, ErrNotFound
	}
	if !conv.TTL.IsZero() && time.Now().After(conv.TTL) {
		return nil, ErrNotFound
	}
	result := *conv
	return &result, nil
}

func (m *MemoryStore) UpdateConversation(ctx context.Context, conversation *responseapi.StoredConversation) error {
	if !m.IsEnabled() {
		return ErrStoreDisabled
	}
	if conversation == nil || conversation.ID == "" {
		return ErrInvalidInput
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, exists := m.conversations[conversation.ID]; !exists {
		return ErrNotFound
	}
	stored := *conversation
	m.conversations[conversation.ID] = &stored
	return nil
}

func (m *MemoryStore) DeleteConversation(ctx context.Context, conversationID string, deleteResponses bool) error {
	if !m.IsEnabled() {
		return ErrStoreDisabled
	}
	if conversationID == "" {
		return ErrInvalidID
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	conv, exists := m.conversations[conversationID]
	if !exists {
		return ErrNotFound
	}
	if deleteResponses {
		for _, respID := range conv.ResponseIDs {
			delete(m.responses, respID)
		}
	}
	delete(m.conversations, conversationID)
	return nil
}

func (m *MemoryStore) ListConversations(ctx context.Context, opts ListOptions) ([]*responseapi.StoredConversation, error) {
	if !m.IsEnabled() {
		return nil, ErrStoreDisabled
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	var convs []*responseapi.StoredConversation
	for _, conv := range m.conversations {
		if conv.TTL.IsZero() || time.Now().Before(conv.TTL) {
			result := *conv
			convs = append(convs, &result)
		}
	}
	sort.Slice(convs, func(i, j int) bool {
		if opts.Order == "asc" {
			return convs[i].CreatedAt < convs[j].CreatedAt
		}
		return convs[i].CreatedAt > convs[j].CreatedAt
	})
	convs = ApplyConvListOptions(convs, opts)
	return convs, nil
}

func (m *MemoryStore) AddResponseToConversation(ctx context.Context, conversationID, responseID string) error {
	if !m.IsEnabled() {
		return ErrStoreDisabled
	}
	if conversationID == "" || responseID == "" {
		return ErrInvalidID
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	conv, exists := m.conversations[conversationID]
	if !exists {
		return ErrNotFound
	}
	conv.ResponseIDs = append(conv.ResponseIDs, responseID)
	conv.UpdatedAt = time.Now().Unix()
	return nil
}

// Helper methods

func (m *MemoryStore) cleanupExpired() {
	defer close(m.cleanupDone)

	ticker := time.NewTicker(5 * time.Minute)
	defer ticker.Stop()
	for {
		select {
		case <-m.stopCleanup:
			return
		case <-ticker.C:
		}

		m.mu.Lock()
		now := time.Now()
		for id, resp := range m.responses {
			if !resp.TTL.IsZero() && now.After(resp.TTL) {
				delete(m.responses, id)
			}
		}
		for id, conv := range m.conversations {
			if !conv.TTL.IsZero() && now.After(conv.TTL) {
				delete(m.conversations, id)
			}
		}
		m.mu.Unlock()
	}
}

func (m *MemoryStore) evictOldestResponse() {
	var oldestID string
	var oldestTime int64 = 1<<63 - 1
	for id, resp := range m.responses {
		if resp.CreatedAt < oldestTime {
			oldestTime = resp.CreatedAt
			oldestID = id
		}
	}
	if oldestID != "" {
		delete(m.responses, oldestID)
	}
}

func (m *MemoryStore) evictOldestConversation() {
	var oldestID string
	var oldestTime int64 = 1<<63 - 1
	for id, conv := range m.conversations {
		if conv.CreatedAt < oldestTime {
			oldestTime = conv.CreatedAt
			oldestID = id
		}
	}
	if oldestID != "" {
		delete(m.conversations, oldestID)
	}
}
