package extproc

import (
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

// imageModel is a GPT behind a gateway in front of OpenAI's models that
// generates images as OpenAI's Responses API writes them.
const imageModel = `    - name: image-gpt
      provider_model_id: image-gpt
      api_format: responses
      capabilities: [chat, tools, streaming, image_generation]
      backend_refs: [{name: fake-image-gpt, endpoint: BACKEND, protocol: http, provider: openai-compatible}]
`

func withImageModel(cfg string) string {
	cfg = strings.Replace(cfg, "entrypoints:\n", strings.ReplaceAll(imageModel, "BACKEND", servedBackendAddress(cfg))+"entrypoints:\n", 1)
	return strings.Replace(cfg, "    decisions:\n      - name: block\n",
		`        - {name: imagegpt, operator: OR, keywords: ["IMAGEGPT"], case_sensitive: true}
    decisions:
      - name: imagegpt
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: imagegpt}]}
        modelRefs: [{model: image-gpt}]
      - name: block
`, 1)
}

// gatewayImageItem is an image_generation_call as OpenAI's Responses API
// writes it behind a gateway, with the operation and settings beside the
// result.
const gatewayImageItem = `{"id":"ig_gateway_1","type":"image_generation_call","status":"completed","action":"generate",` +
	`"background":"opaque","output_format":"png","quality":"high","result":"ZmluYWw=","revised_prompt":"A plain red square.","size":"1024x1024"}`

// writeGatewayImageAnswer answers a forced image generation with the
// gateway's item, buffered or streamed.
func writeGatewayImageAnswer(w http.ResponseWriter, body map[string]any) {
	completed := `{"id":"resp_image_1","object":"response","created_at":1,"model":"image-gpt","status":"completed","output":[` + gatewayImageItem + `],` +
		`"usage":{"input_tokens":20,"input_tokens_details":{"cached_tokens":0},"output_tokens":10,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":30}}`
	if body["stream"] != true {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(completed))
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	sequence := 0
	event := func(eventType, data string) {
		_, _ = fmt.Fprintf(w, "event: %s\ndata: {\"type\":%q,\"sequence_number\":%d,%s}\n\n", eventType, eventType, sequence, data)
		w.(http.Flusher).Flush()
		sequence++
	}
	event("response.created", `"response":{"id":"resp_image_1","object":"response","created_at":1,"model":"image-gpt","status":"in_progress","output":[]}`)
	event("response.output_item.added", `"output_index":0,"item":{"id":"ig_gateway_1","type":"image_generation_call","status":"in_progress","action":"generate","result":null}`)
	for _, progress := range []string{"in_progress", "generating", "completed"} {
		event("response.image_generation_call."+progress, `"output_index":0,"item_id":"ig_gateway_1"`)
	}
	event("response.output_item.done", `"output_index":0,"item":`+gatewayImageItem)
	event("response.completed", `"response":`+completed)
}

// A forced image generation on a model behind a gateway reaches the client
// with its image, whatever settings the gateway's item names beside it.
func TestAForcedImageGenerationReturnsTheGatewaysImage(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%t", stream), func(t *testing.T) {
			h := newServedModelHarness(t, withImageModel)
			answer := h.send(t, "/v1/responses", fmt.Sprintf(`{"model":"vllm-sr/auto","stream":%t,"input":"IMAGEGPT Draw a plain red square.",`+
				`"tools":[{"type":"image_generation"}],"tool_choice":{"type":"image_generation"}}`, stream))
			require.Equal(t, http.StatusOK, answer.status, string(answer.body))
			require.Equal(t, []string{"image-gpt"}, answer.called)
			require.Contains(t, string(answer.body), `"type":"image_generation_call"`)
			require.Contains(t, string(answer.body), `"result":"ZmluYWw="`)
		})
	}
}
