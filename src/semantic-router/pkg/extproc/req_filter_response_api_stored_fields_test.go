package extproc

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responsestore"
)

const storedFieldsRichRequest = `{"model":"m","input":"hello","parallel_tool_calls":false,
	"tools":[{"type":"function","name":"lookup","parameters":{"type":"object"}}],
	"tool_choice":"required","max_output_tokens":50,"temperature":0,"top_p":0.9,
	"text":{"format":{"type":"text"}},"reasoning":{"effort":"low"},
	"user":"review-user","prompt_cache_key":"review-cache"}`

// Ingress must snapshot the Responses request echo before routing mutation so
// a later stored response can repeat the settings the client sent.
func TestIngressCapturesResponseRequestEcho(t *testing.T) {
	for _, test := range []struct {
		name string
		body string
		want map[string]string
	}{
		{
			name: "explicit settings",
			body: storedFieldsRichRequest,
			want: map[string]string{
				"parallel_tool_calls": "false",
				"tools":               `[{"type":"function","name":"lookup","parameters":{"type":"object"}}]`,
				"tool_choice":         `"required"`,
				"max_output_tokens":   "50",
				"temperature":         "0",
				"top_p":               "0.9",
				"text":                `{"format":{"type":"text"}}`,
				"reasoning":           `{"effort":"low"}`,
				"user":                `"review-user"`,
				"prompt_cache_key":    `"review-cache"`,
			},
		},
		{
			name: "defaults carry no echo",
			body: `{"model":"m","input":"hello"}`,
			want: nil,
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			router := &OpenAIRouter{}
			ctx := &RequestContext{
				SourceFormat: llmprotocol.OpenAIResponsesV1,
				RequestID:    "request_response_echo",
				TraceContext: t.Context(),
			}
			request, immediate := router.prepareProtocolRequest([]byte(test.body), ctx)
			require.Nil(t, immediate, "ingress rejected the request: %+v", ctx.ImmediateProtocolError)
			require.NotNil(t, request)
			require.NotNil(t, ctx.ResponseObjectState)
			if len(test.want) == 0 {
				require.Empty(t, ctx.ResponseObjectState.RequestEcho, "unset settings must not invent an echo")
				return
			}
			var echo map[string]json.RawMessage
			require.NoError(t, json.Unmarshal(ctx.ResponseObjectState.RequestEcho, &echo))
			for key, want := range test.want {
				require.JSONEq(t, want, string(echo[key]), "echo member %s", key)
			}
		})
	}
}

// GET /v1/responses/{id} must return the response-object defaults for omitted
// settings and the values echoed at creation for explicit settings.
func TestStoredResponseRetrievalRepeatsCreationSettings(t *testing.T) {
	store, err := responsestore.NewMemoryStore(responsestore.StoreConfig{Enabled: true})
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, store.Close()) })

	echo := ingressResponseEcho(t, &OpenAIRouter{}, storedFieldsRichRequest)
	stored := &responseapi.StoredResponse{
		ID: "resp_stored", Object: "response", CreatedAt: 1, Model: "m", Status: "completed",
		RequestEcho: echo,
	}
	require.NoError(t, store.StoreResponse(t.Context(), stored))

	response, err := (&OpenAIRouter{ResponseAPIFilter: NewResponseAPIFilter(store)}).
		getStoredResponse(&RequestContext{TraceContext: t.Context()}, stored.ID)
	require.NoError(t, err)
	require.EqualValues(t, 200, response.GetImmediateResponse().GetStatus().GetCode())
	body := response.GetImmediateResponse().GetBody()

	var object map[string]json.RawMessage
	require.NoError(t, json.Unmarshal(body, &object))
	// The rich settings survive, including false and zero.
	want := map[string]string{
		"parallel_tool_calls": "false",
		"tools":               `[{"type":"function","name":"lookup","parameters":{"type":"object"}}]`,
		"tool_choice":         `"required"`,
		"max_output_tokens":   "50",
		"temperature":         "0",
		"top_p":               "0.9",
		"text":                `{"format":{"type":"text"}}`,
		"reasoning":           `{"effort":"low"}`,
		"user":                `"review-user"`,
		"prompt_cache_key":    `"review-cache"`,
		// Defaults for the members the request did not set.
		"instructions":       "null",
		"metadata":           "{}",
		"error":              "null",
		"incomplete_details": "null",
	}
	for key, value := range want {
		require.JSONEq(t, value, string(object[key]), "GET member %s", key)
	}
	require.NoError(t, func() error {
		_, _, _, decodeErr := protocolcodec.NewBuiltinEngine().DecodeResponse(llmprotocol.OpenAIResponsesV1, body)
		return decodeErr
	}(), "GET must remain a valid Responses object")
}

// A record written before the echo was retained must still retrieve with the
// response-object defaults, keeping the stored instructions and metadata.
func TestStoredResponseRetrievalDefaultsWithoutEcho(t *testing.T) {
	store, err := responsestore.NewMemoryStore(responsestore.StoreConfig{Enabled: true})
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, store.Close()) })
	stored := &responseapi.StoredResponse{
		ID: "resp_legacy", Object: "response", CreatedAt: 1, Model: "m", Status: "completed",
		Instructions: "be brief", Metadata: map[string]string{"session": "s-1"},
	}
	require.NoError(t, store.StoreResponse(t.Context(), stored))

	response, err := (&OpenAIRouter{ResponseAPIFilter: NewResponseAPIFilter(store)}).
		getStoredResponse(&RequestContext{TraceContext: t.Context()}, stored.ID)
	require.NoError(t, err)
	require.EqualValues(t, 200, response.GetImmediateResponse().GetStatus().GetCode())
	var object map[string]json.RawMessage
	require.NoError(t, json.Unmarshal(response.GetImmediateResponse().GetBody(), &object))
	want := map[string]string{
		"tools": "[]", "tool_choice": `"auto"`, "parallel_tool_calls": "true",
		"temperature": "null", "top_p": "null", "instructions": `"be brief"`,
		"metadata": `{"session":"s-1"}`, "error": "null", "incomplete_details": "null",
	}
	for key, value := range want {
		require.JSONEq(t, value, string(object[key]), "GET member %s", key)
	}
}

func ingressResponseEcho(t *testing.T, router *OpenAIRouter, body string) json.RawMessage {
	t.Helper()
	ctx := &RequestContext{
		SourceFormat: llmprotocol.OpenAIResponsesV1,
		RequestID:    "request_response_echo",
		TraceContext: t.Context(),
	}
	request, immediate := router.prepareProtocolRequest([]byte(body), ctx)
	require.Nil(t, immediate, "ingress rejected the request: %+v", ctx.ImmediateProtocolError)
	require.NotNil(t, request)
	require.NotNil(t, ctx.ResponseObjectState)
	return ctx.ResponseObjectState.RequestEcho
}
