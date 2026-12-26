package mcp

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/mark3labs/mcp-go/client"
	"github.com/mark3labs/mcp-go/client/transport"
	"github.com/mark3labs/mcp-go/mcp"
)

const (
	defaultOperationTimeoutMilliseconds = 30_000
	maxOperationTimeoutMilliseconds     = int64((1<<63 - 1) / time.Millisecond)
)

// Client is the MCP client (based on official SDK)
type Client struct {
	config *ServerConfig

	mu sync.RWMutex
	// closeMu serializes calls into the SDK client's Close method. The
	// Streamable HTTP transport checks and closes its channel without
	// synchronization, so initialization cancellation and shutdown must not
	// close the same transport concurrently.
	closeMu sync.Mutex
	status  ServerStatus
	err     error
	tools   []ToolDefinition

	connectedAt *time.Time

	// SDK client
	mcpClient client.MCPClient

	// Cache original InputSchema for filling default values during CallTool
	// key: tool name, value: original InputSchema (map)
	originalSchemas map[string]map[string]interface{}
}

// NewClient creates an MCP client
func NewClient(config *ServerConfig) (*Client, error) {
	return &Client{
		config: config,
		status: StatusDisconnected,
	}, nil
}

func (c *Client) operationTimeout() time.Duration {
	timeoutMS := int64(defaultOperationTimeoutMilliseconds)
	if c.config != nil && c.config.Options != nil && c.config.Options.Timeout > 0 {
		configured := int64(c.config.Options.Timeout)
		if configured <= maxOperationTimeoutMilliseconds {
			timeoutMS = configured
		}
	}
	return time.Duration(timeoutMS) * time.Millisecond
}

func (c *Client) operationContext(ctx context.Context) (context.Context, context.CancelFunc) {
	return context.WithTimeout(ctx, c.operationTimeout())
}

// Connect establishes connection
func (c *Client) Connect(ctx context.Context) error {
	log.Printf("[MCP-Client] Connect() called: transport=%s", c.config.Transport)

	if err := ValidateSecurity(c.config.Security); err != nil {
		c.mu.Lock()
		c.status = StatusError
		c.err = err
		c.mu.Unlock()
		return err
	}

	c.mu.Lock()
	c.status = StatusConnecting
	c.originalSchemas = make(map[string]map[string]interface{}) // Initialize schema cache
	c.mu.Unlock()

	var mcpClient client.MCPClient
	var err error

	switch c.config.Transport {
	case TransportStdio:
		mcpClient, err = c.createStdioClient(ctx)
	case TransportStreamableHTTP:
		mcpClient, err = c.createStreamableHTTPClient(ctx)
	default:
		return fmt.Errorf("unsupported transport type: %s", c.config.Transport)
	}

	if err != nil {
		log.Printf("[MCP-Client] Failed to create client: error_class=%T", err)
		c.mu.Lock()
		c.status = StatusError
		c.err = err
		c.mu.Unlock()
		return err
	}

	c.mu.Lock()
	c.mcpClient = mcpClient
	c.mu.Unlock()

	// Initialize connection
	log.Printf("[MCP-Client] Initializing connection...")
	initReq := mcp.InitializeRequest{}
	initReq.Params.ProtocolVersion = mcp.LATEST_PROTOCOL_VERSION
	initReq.Params.ClientInfo = mcp.Implementation{
		Name:    "semantic-router-mcp-client",
		Version: "1.0.0",
	}

	initializeCtx, cancelInitialize := c.operationContext(ctx)
	_, err = mcpClient.Initialize(initializeCtx, initReq)
	cancelInitialize()
	if err != nil {
		log.Printf("[MCP-Client] Initialize failed: error_class=%T", err)
		_ = c.closeMCPClient(mcpClient)
		c.mu.Lock()
		c.status = StatusError
		c.err = err
		c.mcpClient = nil
		c.mu.Unlock()
		return fmt.Errorf("initialize failed: %w", err)
	}
	log.Printf("[MCP-Client] Initialization complete")

	// Get tool list
	log.Printf("[MCP-Client] Listing tools...")
	tools, err := c.ListTools(ctx)
	if err != nil {
		log.Printf("[MCP-Client] Warning: failed to list tools: error_class=%T", err)
	} else {
		log.Printf("[MCP-Client] Got %d tools", len(tools))
	}

	now := time.Now()
	c.mu.Lock()
	c.status = StatusConnected
	c.err = nil
	c.tools = tools
	c.connectedAt = &now
	c.mu.Unlock()

	log.Printf("[MCP-Client] Connect() completed, status: connected, tools: %d", len(tools))
	return nil
}

// closeMCPClient serializes transport cleanup across all shutdown paths.
//
// The SDK's Streamable HTTP transport performs a check followed by close on
// its internal channel. If initialization is canceled at the same time as a
// manager shutdown, both paths can otherwise execute that sequence together
// and panic with "close of closed channel".
func (c *Client) closeMCPClient(mcpClient client.MCPClient) error {
	if mcpClient == nil {
		return nil
	}

	c.closeMu.Lock()
	defer c.closeMu.Unlock()
	return mcpClient.Close()
}

// createStreamableHTTPClient creates a Streamable HTTP client
func (c *Client) createStreamableHTTPClient(ctx context.Context) (client.MCPClient, error) {
	log.Printf("[MCP-Client] Creating Streamable HTTP client")

	opts := []transport.StreamableHTTPCOption{}

	// Set timeout
	opts = append(opts, transport.WithHTTPTimeout(c.operationTimeout()))

	// Set custom headers
	if len(c.config.Connection.Headers) > 0 {
		opts = append(opts, transport.WithHTTPHeaders(c.config.Connection.Headers))
	}

	mcpClient, err := client.NewStreamableHttpClient(c.config.Connection.URL, opts...)
	if err != nil {
		return nil, fmt.Errorf("failed to create streamable http client: %w", err)
	}

	return mcpClient, nil
}

// Disconnect closes the connection
func (c *Client) Disconnect() error {
	c.mu.Lock()
	defer c.mu.Unlock()

	if c.mcpClient != nil {
		if err := c.closeMCPClient(c.mcpClient); err != nil {
			log.Printf("[MCP-Client] Error closing client: error_class=%T", err)
		}
		c.mcpClient = nil
	}

	c.status = StatusDisconnected
	c.tools = nil
	c.connectedAt = nil

	return nil
}

// transformInputSchema transforms InputSchema, intelligently filtering required fields
// Only keeps truly required parameters (those without default values)
func transformInputSchema(schema map[string]interface{}) map[string]interface{} {
	result := make(map[string]interface{})

	// Copy basic fields
	for k, v := range schema {
		if k != "required" {
			result[k] = v
		}
	}

	// Get properties
	properties, hasProperties := schema["properties"].(map[string]interface{})
	if !hasProperties {
		return result
	}

	// Get original required list
	originalRequired, _ := schema["required"].([]interface{})
	if len(originalRequired) == 0 {
		return result
	}

	// Filter required: only keep parameters without default values
	newRequired := make([]interface{}, 0)
	for _, req := range originalRequired {
		paramName, ok := req.(string)
		if !ok {
			continue
		}

		// Check if this parameter has a default value
		if propSchema, ok := properties[paramName].(map[string]interface{}); ok {
			if _, hasDefault := propSchema["default"]; hasDefault {
				// Has default value, don't mark as required
				continue
			}
		}

		// No default value, keep as required
		newRequired = append(newRequired, req)
	}

	if len(newRequired) > 0 {
		result["required"] = newRequired
	}

	log.Printf("[MCP-Client] transformInputSchema: original required=%d, filtered required=%d",
		len(originalRequired), len(newRequired))

	return result
}

// coerceArgumentTypes converts arguments to correct types based on schema
// Used to handle incorrectly typed arguments generated by LLM (e.g., string should be array)
func coerceArgumentTypes(args map[string]interface{}, schema map[string]interface{}) map[string]interface{} {
	if args == nil {
		return args
	}

	properties, hasProperties := schema["properties"].(map[string]interface{})
	if !hasProperties {
		return args
	}

	for paramName, value := range args {
		propSchema, ok := properties[paramName].(map[string]interface{})
		if !ok {
			continue
		}

		args[paramName] = coerceArgumentValue(value, propSchema)
	}

	return args
}

func coerceArgumentValue(value interface{}, schema map[string]interface{}) interface{} {
	expectedType, _ := schema["type"].(string)

	switch expectedType {
	case "array":
		return coerceArrayArgument(value)
	case "object":
		if nestedMap, ok := value.(map[string]interface{}); ok {
			return coerceArgumentTypes(nestedMap, schema)
		}
	case "string":
		return coerceStringArgument(value)
	case "number", "integer":
		return coerceNumberArgument(value)
	case "boolean":
		return coerceBooleanArgument(value)
	}

	return value
}

func coerceArrayArgument(value interface{}) interface{} {
	switch v := value.(type) {
	case string:
		if v == "" {
			return []interface{}{}
		}
		return []interface{}{v}
	case nil:
		return []interface{}{}
	default:
		return value
	}
}

func coerceStringArgument(value interface{}) interface{} {
	switch v := value.(type) {
	case []interface{}:
		return coerceStringArrayArgument(v)
	case json.Number:
		return v.String()
	case float64:
		return strconv.FormatFloat(v, 'f', -1, 64)
	case int:
		return fmt.Sprintf("%d", v)
	case int64:
		return strconv.FormatInt(v, 10)
	case bool:
		return fmt.Sprintf("%v", v)
	default:
		return value
	}
}

func coerceStringArrayArgument(value []interface{}) interface{} {
	if len(value) == 0 {
		return ""
	}
	if len(value) == 1 {
		if str, ok := value[0].(string); ok {
			return str
		}
	}
	return value
}

const maxSafeFloat64Int = 1 << 53

func coerceNumberArgument(value interface{}) interface{} {
	str, ok := value.(string)
	if !ok {
		return value
	}

	if intVal, err := strconv.ParseInt(str, 10, 64); err == nil {
		if intVal > maxSafeFloat64Int || intVal < -maxSafeFloat64Int {
			return intVal
		}
		return float64(intVal)
	}

	number, err := strconv.ParseFloat(str, 64)
	if err != nil {
		return value
	}
	return number
}

func unmarshalJSONUseNumber(data []byte, dst any) error {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	if err := dec.Decode(dst); err != nil {
		return err
	}
	var trailing any
	if err := dec.Decode(&trailing); err != io.EOF {
		if err == nil {
			return fmt.Errorf("unexpected trailing JSON token")
		}
		return err
	}
	return nil
}

func coerceBooleanArgument(value interface{}) interface{} {
	str, ok := value.(string)
	if !ok {
		return value
	}

	switch strings.ToLower(str) {
	case "true", "1", "yes":
		return true
	case "false", "0", "no", "":
		return false
	default:
		return value
	}
}

// fillDefaultValues fills missing parameters with default values based on original Schema
// Important: Only fills parameters with explicitly defined default values in schema
// No longer generates empty values for parameters without default to avoid API rejecting unknown/deprecated parameters
func fillDefaultValues(args map[string]interface{}, schema map[string]interface{}) map[string]interface{} {
	if args == nil {
		args = make(map[string]interface{})
	}

	properties, hasProperties := schema["properties"].(map[string]interface{})
	if !hasProperties {
		return args
	}

	// Iterate all properties (not just required), fill parameters with default values
	for paramName, propSchemaRaw := range properties {
		propSchema, ok := propSchemaRaw.(map[string]interface{})
		if !ok {
			continue
		}

		// If parameter already exists
		existingValue, exists := args[paramName]
		if exists {
			// If object type, need to recursively check nested fields
			paramType, _ := propSchema["type"].(string)
			if paramType == "object" {
				if existingMap, ok := existingValue.(map[string]interface{}); ok {
					// Recursively fill fields with default values in nested objects
					args[paramName] = fillDefaultValues(existingMap, propSchema)
				}
			}
			continue
		}

		// Only fill parameters with explicit default values
		if defaultValue, hasDefault := propSchema["default"]; hasDefault {
			args[paramName] = defaultValue
		}
		// Note: No longer generate empty values for parameters without default
		// This avoids sending parameters that API doesn't recognize
	}

	return args
}

// ListTools retrieves the tool list
func (c *Client) ListTools(ctx context.Context) ([]ToolDefinition, error) {
	c.mu.RLock()
	mcpClient := c.mcpClient
	c.mu.RUnlock()

	if mcpClient == nil {
		return nil, fmt.Errorf("not connected")
	}

	log.Printf("[MCP-Client] Calling tools/list...")
	operationCtx, cancel := c.operationContext(ctx)
	result, err := mcpClient.ListTools(operationCtx, mcp.ListToolsRequest{})
	cancel()
	if err != nil {
		log.Printf("[MCP-Client] tools/list failed: error_class=%T", err)
		return nil, err
	}

	// Convert to our types
	tools := make([]ToolDefinition, 0, len(result.Tools))
	for _, t := range result.Tools {
		inputSchema, _ := json.Marshal(t.InputSchema)

		// Parse original schema
		var schemaMap map[string]interface{}
		if err := unmarshalJSONUseNumber(inputSchema, &schemaMap); err == nil {
			if properties, ok := schemaMap["properties"]; ok {
				if propsMap, ok := properties.(map[string]interface{}); ok {
					log.Printf("[MCP-Client]   properties count: %d", len(propsMap))
				}
			}

			// Cache original schema for filling default values during CallTool
			c.mu.Lock()
			if c.originalSchemas == nil {
				c.originalSchemas = make(map[string]map[string]interface{})
			}
			c.originalSchemas[t.Name] = schemaMap
			c.mu.Unlock()

			// Transform schema: intelligently filter required
			transformedSchema := transformInputSchema(schemaMap)
			transformedJSON, _ := json.Marshal(transformedSchema)

			// Use transformed schema
			inputSchema = transformedJSON

		}

		tools = append(tools, ToolDefinition{
			Name:        t.Name,
			Description: t.Description,
			InputSchema: inputSchema,
		})
	}

	log.Printf("[MCP-Client] Got %d tools", len(tools))
	return tools, nil
}

// CallTool calls a tool
func (c *Client) CallTool(ctx context.Context, name string, arguments json.RawMessage) (*CallToolResult, error) {
	log.Printf("[MCP-Client] CallTool() called: argument_bytes=%d", len(arguments))

	c.mu.RLock()
	mcpClient := c.mcpClient
	originalSchema := c.originalSchemas[name]
	c.mu.RUnlock()

	if mcpClient == nil {
		log.Printf("[MCP-Client] CallTool() error: not connected")
		return nil, fmt.Errorf("not connected")
	}

	// Parse arguments
	var args map[string]interface{}
	if len(arguments) > 0 {
		if err := unmarshalJSONUseNumber(arguments, &args); err != nil {
			log.Printf("[MCP-Client] CallTool() error: failed to parse arguments: error_class=%T", err)
			return nil, fmt.Errorf("failed to parse arguments: %w", err)
		}
	}
	// Perform type conversion and fill default values based on original schema
	if originalSchema != nil {
		// First convert argument types to schema-required types
		args = coerceArgumentTypes(args, originalSchema)

		// Then fill missing parameters with default values
		args = fillDefaultValues(args, originalSchema)
	}

	// Build request
	req := mcp.CallToolRequest{}
	req.Params.Name = name
	req.Params.Arguments = args

	log.Printf("[MCP-Client] CallTool() sending request to MCP server...")
	operationCtx, cancel := c.operationContext(ctx)
	result, err := mcpClient.CallTool(operationCtx, req)
	cancel()
	if err != nil {
		log.Print(mcpCallFailureLogMessage(err))
		return nil, err
	}
	log.Printf("[MCP-Client] CallTool() success, content items: %d, isError: %v", len(result.Content), result.IsError)

	// Convert result
	content := make([]ContentItem, 0, len(result.Content))
	for _, item := range result.Content {
		contentItem := ContentItem{Type: "text"}
		switch v := item.(type) {
		case mcp.TextContent:
			contentItem.Text = v.Text
		case *mcp.TextContent:
			contentItem.Text = v.Text
		default:
			// Convert other types to JSON
			data, _ := json.Marshal(item)
			contentItem.Text = string(data)
		}
		content = append(content, contentItem)
	}

	return &CallToolResult{
		Content: content,
		IsError: result.IsError,
	}, nil
}

func mcpCallFailureLogMessage(err error) string {
	return fmt.Sprintf(
		"[MCP-Client] CallTool() failed: error_class=%T",
		err,
	)
}

// CallToolStreaming calls a tool and emits one terminal chunk.
// The SDK call is synchronous; the chunk type is complete or error.
// Transport failures are also returned so callers do not treat the callback's nil error as success.
func (c *Client) CallToolStreaming(ctx context.Context, name string, arguments json.RawMessage, onChunk func(StreamChunk) error) error {
	result, err := c.CallTool(ctx, name, arguments)
	if err != nil {
		if chunkErr := onChunk(StreamChunk{Type: "error", Data: "Tool execution failed"}); chunkErr != nil {
			return chunkErr
		}
		return err
	}

	payload := contentPayload(result)
	if result.IsError {
		return onChunk(StreamChunk{Type: "error", Data: payload})
	}
	return onChunk(StreamChunk{Type: "complete", Data: payload, Progress: 100})
}

func contentPayload(result *CallToolResult) interface{} {
	if result == nil || len(result.Content) == 0 {
		return nil
	}
	if len(result.Content) == 1 && result.Content[0].Type == "text" {
		return result.Content[0].Text
	}
	return result.Content
}

// GetStatus returns the status
func (c *Client) GetStatus() ServerStatus {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.status
}

// GetState returns the complete state
func (c *Client) GetState() *ServerState {
	c.mu.RLock()
	defer c.mu.RUnlock()

	errMsg := ""
	if c.err != nil {
		errMsg = "Connection unavailable"
	}

	return &ServerState{
		Config:      c.config,
		Status:      c.status,
		Error:       errMsg,
		Tools:       c.tools,
		ConnectedAt: c.connectedAt,
	}
}

// GetTools returns the cached tool list
func (c *Client) GetTools() []ToolDefinition {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.tools
}

// GetConfig returns the configuration
func (c *Client) GetConfig() *ServerConfig {
	return c.config
}

// ========== Compatible Types ==========

// CallToolResult is the tools/call response result
type CallToolResult struct {
	Content []ContentItem `json:"content"`
	IsError bool          `json:"isError,omitempty"`
}

// ContentItem represents a content item
type ContentItem struct {
	Type string `json:"type"` // "text" | "image" | "resource"
	Text string `json:"text,omitempty"`
}
