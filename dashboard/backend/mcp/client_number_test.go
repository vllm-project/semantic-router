package mcp

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/mark3labs/mcp-go/client"
	sdk "github.com/mark3labs/mcp-go/mcp"
)

type recordingMCPClient struct {
	client.MCPClient
	sent any
}

func (r *recordingMCPClient) CallTool(_ context.Context, req sdk.CallToolRequest) (*sdk.CallToolResult, error) {
	r.sent = req.Params.Arguments
	return &sdk.CallToolResult{}, nil
}

func TestCallToolPreservesLargeNumbers(t *testing.T) {
	cases := []struct {
		name       string
		schemaType string
		in         string
		want       string
	}{
		{"string_1m", "string", `{"id":1000000}`, `{"id":"1000000"}`},
		{"string_gt_2p53", "string", `{"id":9007199254740993}`, `{"id":"9007199254740993"}`},
		{"integer_gt_2p53", "integer", `{"id":9007199254740993}`, `{"id":9007199254740993}`},
		{"integer_from_string_gt_2p53", "integer", `{"id":"9007199254740993"}`, `{"id":9007199254740993}`},
		{"number_float", "number", `{"id":3.14}`, `{"id":3.14}`},
		{"number_from_string_float", "number", `{"id":"3.14"}`, `{"id":3.14}`},
		{"no_schema_gt_2p53", "", `{"id":9007199254740993}`, `{"id":9007199254740993}`},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rec := &recordingMCPClient{}
			c := &Client{mcpClient: rec}
			if tc.schemaType != "" {
				c.originalSchemas = map[string]map[string]interface{}{
					"tool": {
						"properties": map[string]interface{}{
							"id": map[string]interface{}{"type": tc.schemaType},
						},
					},
				}
			}
			if _, err := c.CallTool(context.Background(), "tool", json.RawMessage(tc.in)); err != nil {
				t.Fatalf("CallTool error: %v", err)
			}
			gotBytes, err := json.Marshal(rec.sent)
			if err != nil {
				t.Fatalf("marshal sent args: %v", err)
			}
			if string(gotBytes) != tc.want {
				t.Errorf("got %s, want %s", string(gotBytes), tc.want)
			}
		})
	}
}

func TestCallToolRejectsTrailingJSONTokens(t *testing.T) {
	rec := &recordingMCPClient{}
	c := &Client{mcpClient: rec}

	if _, err := c.CallTool(context.Background(), "tool", json.RawMessage(`{"id":1} {"extra":2}`)); err == nil {
		t.Fatalf("expected error for trailing JSON token, got nil")
	}
}
