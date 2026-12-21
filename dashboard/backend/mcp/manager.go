package mcp

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"sync"
	"time"

	"github.com/vllm-project/semantic-router/dashboard/backend/workflowstore"
)

var errManagerClosed = errors.New("MCP manager is closed")

// ErrServerNotFound marks a server ID that is not in the server list. The
// errors that wrap it read "server with ID <id> not found".
var ErrServerNotFound = errors.New("not found")

// ErrServerAlreadyExists marks an attempt to add a server with a duplicate ID.
var ErrServerAlreadyExists = errors.New("already exists")

func serverNotFound(id string) error {
	return fmt.Errorf("server with ID %s %w", id, ErrServerNotFound)
}

// Manager is the MCP client manager. Server configs are persisted in workflowstore;
// active client connections remain in memory only.
type Manager struct {
	mu                 sync.RWMutex
	clients            map[string]*Client
	connectAttempts    map[string]*clientConnectAttempt
	testConnections    map[*Client]context.CancelFunc
	configs            map[string]*ServerConfig
	store              *workflowstore.Store
	closed             bool
	connectWG          sync.WaitGroup
	connectClientFn    func(context.Context, *Client) error
	disconnectClientFn func(*Client) error
}

// NewManager loads persisted server configs from store and returns a new manager.
func NewManager(store *workflowstore.Store) (*Manager, error) {
	m := &Manager{
		clients:         make(map[string]*Client),
		connectAttempts: make(map[string]*clientConnectAttempt),
		testConnections: make(map[*Client]context.CancelFunc),
		configs:         make(map[string]*ServerConfig),
		store:           store,
	}
	if store == nil {
		return m, nil
	}
	if err := m.loadConfigs(); err != nil {
		return nil, fmt.Errorf("load MCP server configs: %w", err)
	}
	return m, nil
}

func (m *Manager) loadConfigs() error {
	if m.store == nil {
		return nil
	}
	rows, err := m.store.ListMCPServerJSON()
	if err != nil {
		return err
	}
	for _, row := range rows {
		var config ServerConfig
		if err := json.Unmarshal([]byte(row), &config); err != nil {
			return fmt.Errorf("decode MCP server config: %w", err)
		}
		if config.ID == "" {
			continue
		}
		m.configs[config.ID] = &config
	}
	return nil
}

func (m *Manager) persistConfig(config *ServerConfig) error {
	if m.store == nil {
		return nil
	}
	data, err := json.Marshal(config)
	if err != nil {
		return fmt.Errorf("encode MCP server config: %w", err)
	}
	return m.store.PutMCPServerJSON(config.ID, string(data))
}

// GetServers returns all server configurations
func (m *Manager) GetServers() []*ServerConfig {
	m.mu.RLock()
	defer m.mu.RUnlock()

	servers := make([]*ServerConfig, 0, len(m.configs))
	for _, config := range m.configs {
		servers = append(servers, config)
	}
	return servers
}

// GetServer returns a single server configuration
func (m *Manager) GetServer(id string) (*ServerConfig, bool) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	config, ok := m.configs[id]
	return config, ok
}

// AddServer adds a server configuration and persists it.
func (m *Manager) AddServer(config *ServerConfig) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	if _, exists := m.configs[config.ID]; exists {
		return fmt.Errorf("server with ID %s %w", config.ID, ErrServerAlreadyExists)
	}
	if err := m.persistConfig(config); err != nil {
		return err
	}
	m.configs[config.ID] = config
	return nil
}

// UpsertServer inserts or replaces a server configuration and persists it.
func (m *Manager) UpsertServer(config *ServerConfig) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	if err := m.persistConfig(config); err != nil {
		return err
	}
	_ = m.disconnectClientLocked(config.ID)

	m.configs[config.ID] = config
	return nil
}

// UpdateServer updates a server configuration and persists it.

func (m *Manager) UpdateServer(config *ServerConfig) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	existing, exists := m.configs[config.ID]
	if !exists {
		return serverNotFound(config.ID)
	}
	merged, err := mergeRedactedServerConfig(existing, config)
	if err != nil {
		return fmt.Errorf("update server config: %w", err)
	}
	// A partial body merges into the stored configuration, so the structural
	// invariants are checked against what the merge produced rather than the
	// request; the security policy is vetted at the API door.
	if err := validateServerStructure(merged); err != nil {
		return err
	}

	if err := m.persistConfig(merged); err != nil {
		return err
	}
	_ = m.disconnectClientLocked(config.ID)

	m.configs[config.ID] = merged
	return nil
}

// DeleteServer deletes a server configuration and removes it from the store.
func (m *Manager) DeleteServer(id string) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	_, exists := m.configs[id]
	if !exists {
		return serverNotFound(id)
	}

	if m.store != nil {
		if err := m.store.DeleteMCPServer(id); err != nil {
			return err
		}
	}
	_ = m.disconnectClientLocked(id)
	delete(m.configs, id)
	return nil
}

// GetServerStatus returns the server status
func (m *Manager) GetServerStatus(id string) (*ServerState, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	config, ok := m.configs[id]
	if !ok {
		return nil, serverNotFound(id)
	}

	client, ok := m.clients[id]
	if !ok {
		return &ServerState{
			Config: config,
			Status: StatusDisconnected,
		}, nil
	}

	return client.GetState(), nil
}

// GetAllServerStates returns all server states
func (m *Manager) GetAllServerStates() []*ServerState {
	m.mu.RLock()
	defer m.mu.RUnlock()

	states := make([]*ServerState, 0, len(m.configs))
	for id, config := range m.configs {
		if client, ok := m.clients[id]; ok {
			states = append(states, client.GetState())
		} else {
			states = append(states, &ServerState{
				Config: config,
				Status: StatusDisconnected,
			})
		}
	}

	return states
}

// GetAllTools returns all tools from connected servers
func (m *Manager) GetAllTools() []Tool {
	m.mu.RLock()
	defer m.mu.RUnlock()

	var tools []Tool
	for id, client := range m.clients {
		if client.GetStatus() != StatusConnected {
			continue
		}

		config := m.configs[id]
		for _, tool := range client.GetTools() {
			tools = append(tools, Tool{
				ToolDefinition: tool,
				ServerID:       id,
				ServerName:     config.Name,
			})
		}
	}

	return tools
}

// ExecuteTool executes a tool
func (m *Manager) ExecuteTool(ctx context.Context, serverID, toolName string, arguments json.RawMessage) (*ToolResult, error) {
	m.mu.RLock()
	client, ok := m.clients[serverID]
	m.mu.RUnlock()

	if !ok {
		return nil, fmt.Errorf("server %s not connected", serverID)
	}

	if client.GetStatus() != StatusConnected {
		return nil, fmt.Errorf("server %s not connected", serverID)
	}

	start := time.Now()
	result, err := client.CallTool(ctx, toolName, arguments)
	elapsed := time.Since(start)

	if err != nil {
		return nil, fmt.Errorf("execute MCP tool: %w", err)
	}

	return &ToolResult{
		Success:         !result.IsError,
		Result:          contentPayload(result),
		ExecutionTimeMs: elapsed.Milliseconds(),
	}, nil
}

// ExecuteToolStreaming executes a tool with streaming
func (m *Manager) ExecuteToolStreaming(ctx context.Context, serverID, toolName string, arguments json.RawMessage, onChunk func(StreamChunk) error) error {
	m.mu.RLock()
	client, ok := m.clients[serverID]
	m.mu.RUnlock()

	if !ok {
		return fmt.Errorf("server %s not connected", serverID)
	}

	if client.GetStatus() != StatusConnected {
		return fmt.Errorf("server %s not connected", serverID)
	}

	return client.CallToolStreaming(ctx, toolName, arguments, onChunk)
}

func (m *Manager) resolveConnectionTestConfig(config *ServerConfig) (*ServerConfig, error) {
	if config == nil {
		return nil, fmt.Errorf("MCP server config is required")
	}

	m.mu.RLock()
	existing, exists := m.configs[config.ID]
	if !exists {
		existing = &ServerConfig{}
	}
	resolved, err := mergeRedactedServerConfig(existing, config)
	m.mu.RUnlock()
	if err != nil {
		return nil, fmt.Errorf("resolve connection test config: %w", err)
	}
	return resolved, nil
}

// TestConnection tests the connection without persisting the submitted config.
// Redacted placeholders from the edit dialog are resolved against the stored
// server before the temporary client is created.
func (m *Manager) TestConnection(ctx context.Context, config *ServerConfig) error {
	resolved, err := m.resolveConnectionTestConfig(config)
	if err != nil {
		return err
	}
	if err = ValidateServerConfig(resolved); err != nil {
		return err
	}
	client, err := NewClient(resolved)
	if err != nil {
		return err
	}
	testCtx, cancel := context.WithCancel(ctx)
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		cancel()
		return errManagerClosed
	}
	// Tests do not replace published clients, and multiple tests of the same
	// server must each be canceled and joined during shutdown.
	m.testConnections[client] = cancel
	m.connectWG.Add(1)
	m.mu.Unlock()
	defer func() {
		cancel()
		_ = m.disconnectClient(client)
		m.mu.Lock()
		delete(m.testConnections, client)
		m.mu.Unlock()
		m.connectWG.Done()
	}()

	return m.connectClient(testCtx, client)
}

// ConnectEnabled connects to all enabled servers
func (m *Manager) ConnectEnabled(ctx context.Context) {
	m.mu.RLock()
	if m.closed {
		m.mu.RUnlock()
		return
	}
	configs := make([]*ServerConfig, 0)
	for _, config := range m.configs {
		if config.Enabled {
			configs = append(configs, config)
		}
	}
	m.mu.RUnlock()

	for _, config := range configs {
		go func(c *ServerConfig) {
			err := m.Connect(ctx, c.ID)
			if err == nil {
				log.Printf("[MCP-Manager] ConnectEnabled succeeded")
				return
			}
			if !errors.Is(err, errManagerClosed) {
				log.Printf("[MCP-Manager] ConnectEnabled failed: error_class=%T", err)
			}
		}(config)
	}
}

// Close permanently stops new connections, cancels active connection attempts,
// disconnects published clients, and waits for all connection goroutines to
// finish their cleanup before returning.
func (m *Manager) Close() {
	m.mu.Lock()
	if !m.closed {
		m.closed = true
		for _, cancel := range m.testConnections {
			cancel()
		}
		for id := range m.clients {
			_ = m.disconnectClientLocked(id)
		}
	}
	m.mu.Unlock()

	// Connect and TestConnection add to connectWG while holding m.mu, and
	// reject work after m.closed is set. Release the lock so in-flight calls
	// can finish their cleanup before the wait completes.
	m.connectWG.Wait()
}

// DisconnectAll disconnects all connections
func (m *Manager) DisconnectAll() {
	m.mu.Lock()
	defer m.mu.Unlock()

	for id := range m.clients {
		_ = m.disconnectClientLocked(id)
	}
}
