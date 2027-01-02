package mcp

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/mark3labs/mcp-go/client"
	sdk "github.com/mark3labs/mcp-go/mcp"
)

type recordingClient struct {
	client.MCPClient
	sent any
}

func (r *recordingClient) CallTool(_ context.Context, req sdk.CallToolRequest) (*sdk.CallToolResult, error) {
	r.sent = req.Params.Arguments
	return &sdk.CallToolResult{}, nil
}

func newRecordingClient(schemaType string) (*Client, *recordingClient) {
	recorder := &recordingClient{}
	return &Client{
		config:    &ServerConfig{},
		mcpClient: recorder,
		originalSchemas: map[string]map[string]interface{}{
			"tool": {"properties": map[string]interface{}{"v": map[string]interface{}{"type": schemaType}}},
		},
	}, recorder
}

func TestCallToolKeepsNumberArguments(t *testing.T) {
	for _, test := range []struct{ name, schemaType, value, want string }{
		{"small number for a string", "string", `42`, `"42"`},
		{"million for a string", "string", `1000000`, `"1000000"`},
		{"large integer for a string", "string", `9007199254740993`, `"9007199254740993"`},
		{"fraction for a string", "string", `1.5`, `"1.5"`},
		{"large integer", "integer", `9007199254740993`, `9007199254740993`},
		{"large integer in a string", "integer", `"9007199254740993"`, `9007199254740993`},
		{"negative large integer", "integer", `-9007199254740993`, `-9007199254740993`},
		{"integer with a zero fraction", "integer", `5.0`, `5`},
		{"integer with an exponent", "integer", `"1e3"`, `1000`},
		{"large integer with a zero fraction", "integer", `9007199254740993.0`, `9007199254740993.0`},
		{"negative large integer with a zero fraction", "integer", `-9007199254740993.0`, `-9007199254740993.0`},
		{"large integer with an exponent", "integer", `"9007199254740993e0"`, `9007199254740993e0`},
		{"number in a string", "number", `"1.25"`, `1.25`},
		{"number with a plus sign", "number", `"+5"`, `5`},
		{"large integer with a plus sign", "integer", `"+9007199254740993"`, `9007199254740993`},
		{"large integer with a leading zero", "integer", `"09007199254740993"`, `9007199254740993`},
		{"negative large integer with a leading zero", "integer", `"-09007199254740993"`, `-9007199254740993`},
		{"integer past int64 with a plus sign", "integer", `"+123456789012345678901234567890"`, `123456789012345678901234567890`},
		{"large number with a plus sign", "number", `"+9007199254740993"`, `9007199254740993`},
		{"large number with a leading zero", "number", `"09007199254740993"`, `9007199254740993`},
		{"fraction with a leading point", "number", `".5"`, `0.5`},
		{"NaN stays a string", "number", `"NaN"`, `"NaN"`},
		{"infinity stays a string", "number", `"Inf"`, `"Inf"`},
		{"large integer in an array", "array", `[9007199254740993]`, `[9007199254740993]`},
	} {
		t.Run(test.name, func(t *testing.T) {
			c, recorder := newRecordingClient(test.schemaType)
			if _, err := c.CallTool(t.Context(), "tool", json.RawMessage(`{"v":`+test.value+`}`)); err != nil {
				t.Fatalf("CallTool() failed: %v", err)
			}
			got, err := json.Marshal(recorder.sent)
			if err != nil {
				t.Fatalf("arguments cannot be sent as JSON: %v", err)
			}
			if want := `{"v":` + test.want + `}`; string(got) != want {
				t.Errorf("sent %s, want %s", got, want)
			}
		})
	}
}

func TestCallToolRejectsMalformedArguments(t *testing.T) {
	for _, arguments := range []string{`{"v":`, `[]`, `{"v":1} {}`, `{"v":1} x`} {
		c, recorder := newRecordingClient("integer")
		if _, err := c.CallTool(t.Context(), "tool", json.RawMessage(arguments)); err == nil {
			t.Errorf("CallTool(%s) succeeded, want an error", arguments)
		}
		if recorder.sent != nil {
			t.Errorf("CallTool(%s) sent %v", arguments, recorder.sent)
		}
	}
}
