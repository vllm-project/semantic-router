package extproc

import (
	"encoding/json"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/openai/openai-go"
	"github.com/tidwall/gjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

// sendResponse sends a response with proper error handling and logging.
// If response is nil, a CONTINUE BodyResponse is sent as a safe fallback
// to prevent nil pointer dereferences in Envoy or test assertions.
func sendResponse(stream ext_proc.ExternalProcessor_ProcessServer, response *ext_proc.ProcessingResponse, msgType string) error {
	if response == nil {
		logging.Warnf("Nil response for %s stage — sending CONTINUE fallback to avoid nil dereference", msgType)
		response = &ext_proc.ProcessingResponse{
			Response: &ext_proc.ProcessingResponse_RequestBody{
				RequestBody: &ext_proc.BodyResponse{
					Response: &ext_proc.CommonResponse{
						Status: ext_proc.CommonResponse_CONTINUE,
					},
				},
			},
		}
	}

	// Redact credentials (Authorization / x-api-key / ...) before dumping the
	// mutation: the credential resolver injects the upstream provider key as a
	// set-header, so a verbatim %+v would leak it to the log (CWE-532). Gate on
	// the debug level so the clone+redact cost is paid only when it is logged.
	if logging.DebugEnabled() {
		logging.Debugf("Processing at stage [%s]: %+v", msgType, redactResponseForLog(response))
	}

	if err := stream.Send(response); err != nil {
		logging.Errorf("Error sending %s response: %v", msgType, err)
		return err
	}
	return nil
}

// parseOpenAIRequest parses the raw JSON using the OpenAI SDK types
func parseOpenAIRequest(data []byte) (*openai.ChatCompletionNewParams, error) {
	var req openai.ChatCompletionNewParams
	if err := json.Unmarshal(data, &req); err != nil {
		return nil, err
	}
	// The SDK union unmarshal keeps only response_format.type; rebuild the
	// full union from the raw bytes so re-serialized bodies keep json_schema
	// payloads (issue #3024).
	if err := restoreResponseFormat(data, &req); err != nil {
		return nil, err
	}
	// The SDK has no reasoning budget field. Keep it on the body so a Looper
	// hop or a follow-up call projects or refuses it like the client request.
	if budget := gjson.GetBytes(data, "reasoning_budget_tokens"); budget.Exists() {
		req.SetExtraFields(map[string]any{"reasoning_budget_tokens": json.RawMessage(budget.Raw)})
	}
	return &req, nil
}
