/*
Copyright 2025 vLLM Semantic Router.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package looper

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"regexp"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

var taggedToolCallPattern = regexp.MustCompile(`(?s)<tool_call>\s*(\{.*?\})\s*</tool_call>`)

// BaseLooper is a basic implementation that calls models sequentially
// and aggregates their responses. This is the POC implementation.
type BaseLooper struct {
	client       *Client
	clientCloser io.Closer
	cfg          *config.LooperConfig
}

type clientBinding struct {
	client *Client
	closer io.Closer
}

func ownClient(client *Client) clientBinding {
	return clientBinding{client: client, closer: client}
}

func borrowClient(client *Client) clientBinding {
	return clientBinding{client: client}
}

// NewBaseLooper creates a new BaseLooper instance
func NewBaseLooper(cfg *config.LooperConfig) *BaseLooper {
	return newBaseLooper(cfg, ownClient(NewClient(cfg)))
}

func newBaseLooper(cfg *config.LooperConfig, binding clientBinding) *BaseLooper {
	return &BaseLooper{
		client:       binding.client,
		clientCloser: binding.closer,
		cfg:          cfg,
	}
}

// Close releases the client only when this Looper created it. Injected clients
// remain owned by their caller, such as a Router generation.
func (l *BaseLooper) Close() error {
	if l == nil || l.clientCloser == nil {
		return nil
	}
	return l.clientCloser.Close()
}

// Execute calls all models sequentially and aggregates the responses
func (l *BaseLooper) Execute(ctx context.Context, req *Request) (*Response, error) {
	if len(req.ModelRefs) == 0 {
		return nil, fmt.Errorf("no models configured")
	}

	logging.ComponentEvent("looper", "execution_started", map[string]interface{}{
		"looper":           "base",
		"decision":         req.DecisionName,
		"candidate_models": len(req.ModelRefs),
		"streaming":        req.IsStreaming,
	})

	var responses []*ModelResponse
	var modelsUsed []string
	iteration := 0

	// Call each model sequentially
	for _, modelRef := range req.ModelRefs {
		iteration++
		modelName := modelRef.Model
		if modelRef.LoRAName != "" {
			modelName = modelRef.LoRAName
		}

		// Get access key from model params
		accessKey := ""
		if req.ModelParams != nil {
			if params, ok := req.ModelParams[modelRef.Model]; ok {
				accessKey = params.AccessKey
			}
		}

		logging.ComponentDebugEvent("looper", "model_dispatch_started", map[string]interface{}{
			"looper":    "base",
			"decision":  req.DecisionName,
			"model_ref": modelName,
			"iteration": iteration,
		})

		// BaseLooper doesn't need logprobs (no confidence-based routing).
		resp, err := l.dispatchModel(
			ctx,
			req,
			toolFreeLooperRequest(req.OriginalRequest),
			ModelTarget{Name: modelName, AccessKey: accessKey},
			CallOptions{
				DecisionName: req.DecisionName,
				Iteration:    iteration,
				Mode:         responseMode(req.IsStreaming),
			},
		)
		if err != nil {
			logging.ComponentWarnEvent("looper", "model_dispatch_failed", map[string]interface{}{
				"looper":    "base",
				"decision":  req.DecisionName,
				"model_ref": modelName,
				"iteration": iteration,
				"error":     err.Error(),
			})
			continue
		}

		responses = append(responses, resp)
		modelsUsed = append(modelsUsed, modelName)
	}

	if len(responses) == 0 {
		return nil, fmt.Errorf("all models failed")
	}

	// Aggregate responses
	aggregated := l.aggregateResponses(responses, modelsUsed)

	// Format output based on streaming preference.
	if req.IsStreaming {
		return l.formatStreamingResponse(aggregated, modelsUsed, iteration)
	}
	return l.formatJSONResponse(aggregated, modelsUsed, iteration)
}

// aggregateResponses combines multiple model responses into one
// POC: Simply concatenates responses with model labels
func (l *BaseLooper) aggregateResponses(responses []*ModelResponse, models []string) *AggregatedResponse {
	result := &AggregatedResponse{
		Models:     models,
		Responses:  responses,
		FinalModel: models[len(models)-1],
	}

	// Simple aggregation: concatenate all responses
	var combinedContent string
	for i, resp := range responses {
		if i > 0 {
			combinedContent += "\n\n---\n\n"
		}
		combinedContent += fmt.Sprintf("**[%s]:**\n%s", models[i], resp.Content)
	}
	result.CombinedContent = combinedContent

	// Use the last response's logprobs and tool_calls flag for confidence
	if len(responses) > 0 {
		lastResp := responses[len(responses)-1]
		result.AverageLogprob = lastResp.AverageLogprob
		result.HasToolCalls = lastResp.HasToolCalls
	}

	logging.ComponentEvent("looper", "execution_completed", map[string]interface{}{
		"looper":               "base",
		"responses":            len(responses),
		"models_used":          models,
		"selected_model":       result.FinalModel,
		"combined_content_len": len(combinedContent),
	})

	return result
}

// AggregatedResponse holds the combined result from multiple models
type AggregatedResponse struct {
	Models    []string
	Responses []*ModelResponse
	// UsageResponses contains every paid model call when Responses is narrowed
	// to the candidate whose content is safe to publish. Nil means Responses.
	UsageResponses  []*ModelResponse
	CombinedContent string
	FinalModel      string
	AverageLogprob  float64
	HasToolCalls    bool
}

// finishReason is the backend finish_reason of the last response, whose
// answer the aggregate ends with.
func (agg *AggregatedResponse) finishReason() string {
	if len(agg.Responses) == 0 {
		return "stop"
	}
	return backendFinishReason(agg.Responses[len(agg.Responses)-1])
}

// finalCallUsage is the usage of the last response, whose answer the aggregate
// ends with.
func (agg *AggregatedResponse) finalCallUsage() TokenUsage {
	if len(agg.Responses) == 0 {
		return TokenUsage{}
	}
	return agg.Responses[len(agg.Responses)-1].Usage
}

func aggregatedUsageResponses(agg *AggregatedResponse) []*ModelResponse {
	if agg != nil && agg.UsageResponses != nil {
		return agg.UsageResponses
	}
	if agg == nil {
		return nil
	}
	return agg.Responses
}

// formatJSONResponse creates a JSON ChatCompletion response.
// When the final response contains tool_calls, the original raw response
// is preserved (with metadata patched) to avoid dropping tool_calls.
func (l *BaseLooper) formatJSONResponse(agg *AggregatedResponse, modelsUsed []string, iterations int) (*Response, error) {
	usage := SumUsage(aggregatedUsageResponses(agg)...)

	// If the final response has tool_calls, use the original raw response
	// but patch the model name and id to reflect the looper wrapper.
	if agg.HasToolCalls && len(agg.Responses) > 0 {
		last := agg.Responses[len(agg.Responses)-1]
		if last.Raw != nil {
			var raw map[string]interface{}
			if err := json.Unmarshal(last.Raw, &raw); err == nil {
				raw["id"] = fmt.Sprintf("chatcmpl-looper-%d", time.Now().UnixNano())
				raw["model"] = agg.FinalModel
				raw["usage"] = usage.Map()
				normalizeCompletionToolFinishReason(raw)
				body, err := json.Marshal(raw)
				if err == nil {
					return &Response{
						Body:           body,
						ContentType:    "application/json",
						Model:          agg.FinalModel,
						ModelsUsed:     modelsUsed,
						Iterations:     iterations,
						AlgorithmType:  "simple",
						Usage:          usage,
						FinalCallUsage: agg.finalCallUsage(),
					}, nil
				}
			}
		}
	}

	// Fallback compatibility path:
	// Some OpenAI-compatible backends emit "<tool_call>{...}</tool_call>" in content
	// under tool_choice=auto instead of structured tool_calls. Convert that payload
	// to tool_calls so downstream agents can execute tools.
	if len(agg.Responses) > 0 {
		last := agg.Responses[len(agg.Responses)-1]
		if body, ok := rewriteTaggedToolCallResponse(last.Raw, agg.FinalModel, usage); ok {
			return &Response{
				Body:           body,
				ContentType:    "application/json",
				Model:          agg.FinalModel,
				ModelsUsed:     modelsUsed,
				Iterations:     iterations,
				AlgorithmType:  "simple",
				Usage:          usage,
				FinalCallUsage: agg.finalCallUsage(),
			}, nil
		}
	}

	completion := map[string]interface{}{
		"id":      fmt.Sprintf("chatcmpl-looper-%d", time.Now().UnixNano()),
		"object":  "chat.completion",
		"created": time.Now().Unix(),
		"model":   agg.FinalModel,
		"choices": []map[string]interface{}{
			{
				"index": 0,
				"message": map[string]interface{}{
					"role":    "assistant",
					"content": agg.CombinedContent,
				},
				"finish_reason": agg.finishReason(),
			},
		},
		"usage": usage.Map(),
	}

	body, err := json.Marshal(completion)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal response: %w", err)
	}

	return &Response{
		Body:           body,
		ContentType:    "application/json",
		Model:          agg.FinalModel,
		ModelsUsed:     modelsUsed,
		Iterations:     iterations,
		AlgorithmType:  "simple",
		Usage:          usage,
		FinalCallUsage: agg.finalCallUsage(),
	}, nil
}

func rewriteTaggedToolCallResponse(raw []byte, finalModel string, usage ...TokenUsage) ([]byte, bool) {
	if len(raw) == 0 {
		return nil, false
	}

	var completion map[string]interface{}
	if err := json.Unmarshal(raw, &completion); err != nil {
		return nil, false
	}

	choices, ok := completion["choices"].([]interface{})
	if !ok || len(choices) == 0 {
		return nil, false
	}

	firstChoice, ok := choices[0].(map[string]interface{})
	if !ok {
		return nil, false
	}

	message, ok := firstChoice["message"].(map[string]interface{})
	if !ok {
		return nil, false
	}

	content, _ := message["content"].(string)
	toolName, argsJSON, ok := parseTaggedToolCall(content)
	if !ok {
		return nil, false
	}

	message["content"] = ""
	message["tool_calls"] = []map[string]interface{}{
		{
			"id":   fmt.Sprintf("chatcmpl-tool-%d", time.Now().UnixNano()),
			"type": "function",
			"function": map[string]interface{}{
				"name":      toolName,
				"arguments": argsJSON,
			},
		},
	}
	reason, _ := firstChoice["finish_reason"].(string)
	firstChoice["finish_reason"] = toolCallFinishReason(reason)
	completion["id"] = fmt.Sprintf("chatcmpl-looper-%d", time.Now().UnixNano())
	completion["model"] = finalModel
	if len(usage) > 0 {
		completion["usage"] = usage[0].Map()
	}

	body, err := json.Marshal(completion)
	if err != nil {
		return nil, false
	}
	return body, true
}

func parseTaggedToolCall(content string) (string, string, bool) {
	matches := taggedToolCallPattern.FindStringSubmatch(content)
	if len(matches) < 2 {
		return "", "", false
	}

	var parsed struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	}
	if err := json.Unmarshal([]byte(matches[1]), &parsed); err != nil {
		return "", "", false
	}
	if strings.TrimSpace(parsed.Name) == "" {
		return "", "", false
	}

	argsJSON := strings.TrimSpace(string(parsed.Arguments))
	if argsJSON == "" || argsJSON == "null" {
		argsJSON = "{}"
	} else if strings.HasPrefix(argsJSON, "\"") {
		var decoded string
		if err := json.Unmarshal(parsed.Arguments, &decoded); err == nil {
			argsJSON = decoded
		}
	}

	if !json.Valid([]byte(argsJSON)) {
		fallback, _ := json.Marshal(map[string]string{"input": argsJSON})
		argsJSON = string(fallback)
	}

	return parsed.Name, argsJSON, true
}

// formatStreamingResponse creates an SSE streaming response
func (l *BaseLooper) formatStreamingResponse(agg *AggregatedResponse, modelsUsed []string, iterations int) (*Response, error) {
	// If we have real SSE streams from the underlying model(s), preserve the SSE
	// framing instead of simulating it. This still returns a single response body,
	// but avoids the "fake streaming" behavior where we pre-split text.
	usage := SumUsage(aggregatedUsageResponses(agg)...)
	if len(agg.Responses) > 0 && agg.Responses[0].IsStreaming {
		body := concatModelSSEStreams(agg.Responses)
		resp := streamingLooperResponse(body, agg.FinalModel, modelsUsed, iterations, "simple")
		resp.Usage = usage
		resp.FinalCallUsage = agg.finalCallUsage()
		return resp, nil
	}

	timestamp := time.Now().Unix()
	id := fmt.Sprintf("chatcmpl-looper-%d", timestamp)
	toolCalls, tagged := resolveToolCallsForStreaming(agg)
	chunks := splitIntoChunks(agg.CombinedContent, 50)
	if tagged {
		chunks = nil
	}
	sseBody := buildSimulatedChatCompletionSSE(
		id, timestamp, agg.FinalModel, chunks, toolCalls, agg.finishReason(),
	)
	resp := streamingLooperResponse(sseBody, agg.FinalModel, modelsUsed, iterations, "simple")
	resp.Usage = usage
	resp.FinalCallUsage = agg.finalCallUsage()
	return resp, nil
}

func concatModelSSEStreams(responses []*ModelResponse) []byte {
	if len(responses) == 0 {
		return []byte("data: [DONE]\n\n")
	}

	// Join the raw SSE streams sequentially, stripping intermediate [DONE] markers
	// so the client sees a single terminal [DONE].
	var out []byte
	for i, resp := range responses {
		if resp == nil || len(resp.Raw) == 0 {
			continue
		}
		body := resp.Raw
		if i < len(responses)-1 {
			body = bytes.ReplaceAll(body, []byte("data: [DONE]\n\n"), []byte{})
			body = bytes.ReplaceAll(body, []byte("data: [DONE]\r\n\r\n"), []byte{})
		}
		out = append(out, body...)
	}
	if !bytes.Contains(out, []byte("data: [DONE]")) {
		out = append(out, []byte("data: [DONE]\n\n")...)
	}
	return out
}

func resolveToolCallsForStreaming(agg *AggregatedResponse) ([]map[string]interface{}, bool) {
	if len(agg.Responses) == 0 {
		return nil, false
	}

	last := agg.Responses[len(agg.Responses)-1]
	var completion struct {
		Choices []struct {
			Message struct {
				ToolCalls []map[string]interface{} `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
	}
	if json.Unmarshal(last.Raw, &completion) == nil && len(completion.Choices) > 0 {
		calls := completion.Choices[0].Message.ToolCalls
		if len(calls) > 0 {
			return prepareToolCallsForStreaming(calls), false
		}
	}

	if name, args, ok := parseTaggedToolCall(agg.CombinedContent); ok {
		return []map[string]interface{}{{
			"index":    0,
			"id":       fmt.Sprintf("chatcmpl-tool-%d", time.Now().UnixNano()),
			"type":     "function",
			"function": map[string]interface{}{"name": name, "arguments": args},
		}}, true
	}
	return nil, false
}

// prepareToolCallsForStreaming adapts a decoded completion to delta indexes.
// Its maps are owned by this formatter, so candidate response history stays intact.
func prepareToolCallsForStreaming(calls []map[string]interface{}) []map[string]interface{} {
	for index, call := range calls {
		if call == nil {
			return nil
		}
		call["index"] = index
		// Retain compatible-provider defaults for every call while preserving
		// IDs and arguments supplied upstream.
		if callID, _ := call["id"].(string); strings.TrimSpace(callID) == "" {
			call["id"] = fmt.Sprintf("chatcmpl-tool-%d-%d", time.Now().UnixNano(), index)
		}
		if callType, _ := call["type"].(string); callType == "" {
			call["type"] = "function"
		}
		if function, ok := call["function"].(map[string]interface{}); ok {
			if arguments, _ := function["arguments"].(string); strings.TrimSpace(arguments) == "" {
				function["arguments"] = "{}"
			}
		}
	}
	return calls
}

// splitIntoChunks splits a string into chunks of approximately the given size
func splitIntoChunks(s string, chunkSize int) []string {
	if len(s) == 0 {
		return nil
	}

	var chunks []string
	runes := []rune(s)

	for i := 0; i < len(runes); i += chunkSize {
		end := i + chunkSize
		if end > len(runes) {
			end = len(runes)
		}
		chunks = append(chunks, string(runes[i:end]))
	}

	return chunks
}
