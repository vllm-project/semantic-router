package extproc

import (
	"encoding/json"
	"net/http"
	"strconv"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

func TestUpstreamErrorFieldsReadProviderAndGatewayShapes(t *testing.T) {
	for _, check := range []struct {
		name, body                            string
		errorType, code, param, message, keys string
	}{
		{
			name:      "Anthropic",
			body:      `{"type":"error","error":{"type":"invalid_request_error","message":"max_tokens: 64000 > 32000, which is the maximum allowed"},"request_id":"req_1"}`,
			errorType: "invalid_request_error", message: "max_tokens: 64000 > 32000, which is the maximum allowed",
			keys: "error request_id type",
		},
		{
			name:      "OpenAI",
			body:      `{"error":{"message":"Invalid value for 'reasoning_effort': 'xhigh' is not supported.","type":"invalid_request_error","param":"reasoning_effort","code":"unsupported_value"}}`,
			errorType: "invalid_request_error", code: "unsupported_value", param: "reasoning_effort",
			message: "Invalid value for '…': '…' is not supported.", keys: "error",
		},
		{
			name:      "a gateway's envelope around the provider's reply",
			body:      `{"statusCode":400,"deployment":"d1","response":"{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"prompt is too long: 250000 tokens > 200000 maximum\"}}"}`,
			errorType: "invalid_request_error", message: "prompt is too long: 250000 tokens > 200000 maximum",
			keys: "deployment response statusCode",
		},
		{
			name:    "a gateway's own refusal",
			body:    `{"statusCode":400,"message":"The request for \"secret words\" is not allowed"}`,
			message: "The request for \"…\" is not allowed", keys: "message statusCode",
		},
		{
			name:      "a gateway quoting the provider's error in its message",
			body:      `{"error":{"message":"litellm.BadRequestError: AnthropicException - {\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"thinking.budget_tokens: must be at least 1024\"}}","type":"None","param":"None","code":"400"}}`,
			errorType: "invalid_request_error", code: "400",
			message: "litellm.BadRequestError: AnthropicException: thinking.budget_tokens: must be at least 1024", keys: "error",
		},
		{
			name:      "Google",
			body:      `{"error":{"code":400,"message":"Invalid JSON payload received.","status":"INVALID_ARGUMENT"}}`,
			errorType: "INVALID_ARGUMENT", code: "400", message: "Invalid JSON payload received.", keys: "error",
		},
		{
			name:      "vLLM",
			body:      `{"object":"error","message":"This model's maximum context length is 8192 tokens.","type":"BadRequestError","param":null,"code":400}`,
			errorType: "BadRequestError", code: "400", message: "This model's maximum context length is 8192 tokens.",
			keys: "code message object param type",
		},
		{name: "a plain error string", body: `{"error":"model not loaded"}`, message: "model not loaded", keys: "error"},
		{name: "FastAPI", body: `{"detail":"Not Found"}`, message: "Not Found", keys: "detail"},
		{name: "a numeric status is not a type", body: `{"status":503,"message":"busy"}`, message: "busy", keys: "message status"},
		{name: "not JSON", body: `<html><title>Bad Gateway</title></html>`},
	} {
		t.Run(check.name, func(t *testing.T) {
			fields := readUpstreamErrorFields([]byte(check.body))
			got := describeUpstreamError(400, "", []byte(check.body), llmprotocol.AnthropicMessagesV1, false)
			require.Equal(t, check.errorType, got.Type)
			require.Equal(t, check.code, got.Code)
			require.Equal(t, check.param, got.Param)
			require.Equal(t, check.message, got.Message)
			require.Equal(t, check.keys, strings.Join(fields.keys, " "))
			require.Equal(t, check.keys, strings.Join(got.Keys, " "))
		})
	}
}

func TestUpstreamErrorTextDropsWhatItQuotes(t *testing.T) {
	for in, want := range map[string]string{
		`unexpected "tell me a secret" in messages.0`: `unexpected "…" in messages.0`,
		"field `content` is `the prompt`":             "field `…` is `…`",
		"value “quoted” and ‘quoted’ too":             "value “…” and ‘…’ too",
		"can't parse the model's 'private text' here": "can't parse the model's '…' here",
		`unclosed "the rest is the prompt`:            `unclosed "…`,
		"many\n\tlines \x00 and   spaces":             "many lines and spaces",
	} {
		require.Equal(t, want, scrubUpstreamErrorText(in, upstreamErrorMessageRunes), in)
	}
	long := strings.Repeat("abcd ", 60)
	got := scrubUpstreamErrorText(long, upstreamErrorMessageRunes)
	require.Len(t, []rune(got), upstreamErrorMessageRunes)
	require.True(t, strings.HasSuffix(got, "…"))
}

func TestUpstreamErrorKeysAreBounded(t *testing.T) {
	members := make([]string, 0, 20)
	for index := 0; index < 20; index++ {
		members = append(members, `"key_`+string(rune('a'+index))+`":1`)
	}
	members = append(members, `"`+strings.Repeat("k", 100)+`":1`)
	fields := readUpstreamErrorFields([]byte("{" + strings.Join(members, ",") + "}"))
	require.Len(t, fields.keys, upstreamErrorKeys)
	for _, key := range fields.keys {
		require.LessOrEqual(t, len([]rune(key)), upstreamErrorFieldRunes)
	}
}

// upstreamErrorReplayContext is a Messages request for model that the
// upstream answered with status and contentType, recorded in a Replay memory
// store.
func upstreamErrorReplayContext(t *testing.T, status int, contentType string) (*RequestContext, *routerreplay.Recorder, string) {
	t.Helper()
	recorder := routerreplay.NewRecorder(store.NewMemoryStore(10, 0))
	t.Cleanup(func() { _ = recorder.Close() })
	recordID, err := recorder.AddRecord(routerreplay.RoutingRecord{ID: "replay-upstream-error"})
	require.NoError(t, err)
	ctx := &RequestContext{
		SourceFormat: llmprotocol.OpenAIChatV1, TargetFormat: llmprotocol.AnthropicMessagesV1,
		UpstreamStatusCode: status, UpstreamContentType: contentType,
		RequestID: "request_1", RequestModel: "claude-haiku",
		RouterReplayID: recordID, RouterReplayRecorder: recorder,
	}
	return ctx, recorder, recordID
}

// A gateway's own 400, which is no Messages error, reaches Replay and the
// client as its status, size, media type and keys; what it quotes, which can
// be the prompt, reaches neither.
func TestAnUnreadableUpstreamErrorIsRecordedWithoutItsText(t *testing.T) {
	const secret = "the user's private prompt"
	body := []byte(`{"statusCode":400,"message":"Rejected \"` + secret + `\" by policy"}`)
	ctx, recorder, recordID := upstreamErrorReplayContext(t, http.StatusBadRequest, "application/json; charset=utf-8")

	answer := (&OpenAIRouter{}).handleUpstreamTransportError(body, ctx)

	client := string(answer.GetResponseBody().GetResponse().GetBodyMutation().GetBody())
	require.Contains(t, client, "not a readable error ("+strconv.Itoa(len(body))+" bytes of application/json with keys message, statusCode)")
	require.NotContains(t, client, secret)
	record, ok := recorder.GetRecord(recordID)
	require.True(t, ok)
	require.NotNil(t, record.RouteDiagnostics)
	require.Equal(t, &store.UpstreamError{
		Status: 400, ContentType: "application/json", Bytes: len(body), WireFormat: "anthropic.messages.v1",
		Message: `Rejected "…" by policy`, Keys: []string{"message", "statusCode"}, Model: "claude-haiku",
	}, record.RouteDiagnostics.UpstreamError)
	stored, err := json.Marshal(record)
	require.NoError(t, err)
	require.NotContains(t, string(stored), secret)
}

func TestAReadableUpstreamErrorIsRecordedWithItsType(t *testing.T) {
	body := []byte(`{"type":"error","error":{"type":"invalid_request_error","message":"effort 'xhigh' is not supported for this model"}}`)
	ctx, recorder, recordID := upstreamErrorReplayContext(t, http.StatusBadRequest, "application/json")

	answer := (&OpenAIRouter{}).handleUpstreamTransportError(body, ctx)

	client := string(answer.GetResponseBody().GetResponse().GetBodyMutation().GetBody())
	require.Contains(t, client, "effort 'xhigh' is not supported for this model")
	record, ok := recorder.GetRecord(recordID)
	require.True(t, ok)
	require.Equal(t, &store.UpstreamError{
		Status: 400, ContentType: "application/json", Bytes: len(body), WireFormat: "anthropic.messages.v1", Decoded: true,
		Type: "invalid_request_error", Message: "effort '…' is not supported for this model", Model: "claude-haiku",
	}, record.RouteDiagnostics.UpstreamError)
}
