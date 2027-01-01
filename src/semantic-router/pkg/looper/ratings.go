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
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

// RatingsLooper executes all models concurrently and returns multiple choices for comparison.
// Useful for arena-style ratings where you want responses from multiple models side by side.
type RatingsLooper struct {
	*BaseLooper
}

// NewRatingsLooper creates a new RatingsLooper instance
func NewRatingsLooper(cfg *config.LooperConfig) *RatingsLooper {
	return newRatingsLooper(cfg, ownClient(NewClient(cfg)))
}

func newRatingsLooper(cfg *config.LooperConfig, binding clientBinding) *RatingsLooper {
	return &RatingsLooper{
		BaseLooper: newBaseLooper(cfg, binding),
	}
}

// Execute calls all models concurrently and returns multiple choices
func (l *RatingsLooper) Execute(ctx context.Context, req *Request) (*Response, error) {
	if len(req.ModelRefs) == 0 {
		return nil, fmt.Errorf("no models configured")
	}

	// Get config from algorithm
	maxConcurrent := len(req.ModelRefs)
	onError := "skip"
	if req.Algorithm != nil {
		if req.Algorithm.Ratings != nil && req.Algorithm.Ratings.MaxConcurrent > 0 {
			maxConcurrent = req.Algorithm.Ratings.MaxConcurrent
		}
		if req.Algorithm.OnError != "" {
			onError = req.Algorithm.OnError
		}
	}

	logging.ComponentEvent("looper", "execution_started", map[string]interface{}{
		"looper":           "ratings",
		"decision":         req.DecisionName,
		"candidate_models": len(req.ModelRefs),
		"max_concurrent":   maxConcurrent,
		"on_error":         onError,
		"streaming":        req.IsStreaming,
	})

	// Use semaphore to limit concurrency
	sem := make(chan struct{}, maxConcurrent)
	var wg sync.WaitGroup
	var mu sync.Mutex

	responses := make([]*ModelResponse, len(req.ModelRefs))
	modelsUsed := make([]string, len(req.ModelRefs))
	errors := make([]error, len(req.ModelRefs))

	for i, modelRef := range req.ModelRefs {
		wg.Add(1)
		go func(idx int, ref config.ModelRef) {
			defer wg.Done()

			modelName := ref.Model
			if ref.LoRAName != "" {
				modelName = ref.LoRAName
			}

			select {
			case sem <- struct{}{}:
			case <-ctx.Done():
				recordRatingsFailure(req.DecisionName, modelName, idx, ctx.Err(), &mu, errors)
				return
			}
			defer func() { <-sem }()

			// Re-check after acquiring the semaphore: when ctx.Done() is already
			// closed, select may choose the semaphore send at random.
			if err := ctx.Err(); err != nil {
				recordRatingsFailure(req.DecisionName, modelName, idx, err, &mu, errors)
				return
			}

			// Get access key from model params
			accessKey := ""
			if req.ModelParams != nil {
				if params, ok := req.ModelParams[ref.Model]; ok {
					accessKey = params.AccessKey
				}
			}

			logging.ComponentDebugEvent("looper", "model_dispatch_started", map[string]interface{}{
				"looper":    "ratings",
				"decision":  req.DecisionName,
				"model_ref": modelName,
				"slot":      idx + 1,
			})

			// Use idx+1 as iteration number for concurrent requests.
			// RatingsLooper doesn't need logprobs (no confidence-based routing).
			resp, err := l.dispatchModel(
				ctx,
				req,
				toolFreeLooperRequest(req.OriginalRequest),
				ModelTarget{Name: modelName, AccessKey: accessKey},
				CallOptions{
					DecisionName: req.DecisionName,
					Iteration:    idx + 1,
					Mode:         responseMode(req.IsStreaming),
				},
			)

			if err != nil {
				recordRatingsFailure(req.DecisionName, modelName, idx, err, &mu, errors)
				return
			}
			mu.Lock()
			responses[idx] = resp
			modelsUsed[idx] = modelName
			mu.Unlock()
		}(i, modelRef)
	}

	wg.Wait()

	// Check for fail-fast mode
	if onError == "fail" {
		for i, err := range errors {
			if err != nil {
				return nil, fmt.Errorf("model %d failed: %w", i, err)
			}
		}
	}

	// Collect successful responses
	var successResponses []*ModelResponse
	var successModels []string

	for i := range responses {
		if responses[i] != nil {
			successResponses = append(successResponses, responses[i])
			successModels = append(successModels, modelsUsed[i])
		}
	}

	if len(successResponses) == 0 {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return nil, fmt.Errorf("all models failed: %w", ctxErr)
		}
		return nil, fmt.Errorf("all models failed")
	}

	logging.ComponentEvent("looper", "execution_completed", map[string]interface{}{
		"looper":            "ratings",
		"decision":          req.DecisionName,
		"successful_models": len(successResponses),
		"total_models":      len(req.ModelRefs),
		"models_used":       successModels,
	})

	// Iterations = total calls made (including failures)
	iterations := len(req.ModelRefs)

	if req.IsStreaming {
		return l.formatRatingsStreamingResponse(successResponses, successModels, iterations)
	}
	return l.formatRatingsJSONResponse(successResponses, successModels, iterations)
}

func recordRatingsFailure(decisionName, modelName string, idx int, err error, mu *sync.Mutex, errs []error) {
	mu.Lock()
	defer mu.Unlock()
	logging.ComponentWarnEvent("looper", "model_dispatch_failed", map[string]interface{}{
		"looper":    "ratings",
		"decision":  decisionName,
		"model_ref": modelName,
		"slot":      idx + 1,
		"error":     err.Error(),
	})
	errs[idx] = err
}

// formatRatingsJSONResponse creates a response with multiple choices (one per model)
func (l *RatingsLooper) formatRatingsJSONResponse(responses []*ModelResponse, modelsUsed []string, iterations int) (*Response, error) {
	body, err := ratingsCompletionBody(responses, modelsUsed,
		fmt.Sprintf("chatcmpl-looper-%d", time.Now().UnixNano()), time.Now().Unix())
	if err != nil {
		return nil, err
	}
	return &Response{
		Body: body, ContentType: "application/json", Model: modelsUsed[len(modelsUsed)-1],
		ModelsUsed: modelsUsed, Iterations: iterations, AlgorithmType: "ratings", Usage: SumUsage(responses...),
	}, nil
}

func ratingsCompletionBody(responses []*ModelResponse, modelsUsed []string, id string, timestamp int64) ([]byte, error) {
	// Build choices array - one choice per model response
	choices := make([]map[string]interface{}, len(responses))
	for i, resp := range responses {
		choices[i] = map[string]interface{}{
			"index": i,
			"message": map[string]interface{}{
				"role":    "assistant",
				"content": resp.Content,
			},
			"finish_reason": backendFinishReason(resp),
		}
	}

	usage := SumUsage(responses...)
	completion := map[string]interface{}{
		"id":      id,
		"object":  "chat.completion",
		"created": timestamp,
		"model":   strings.Join(modelsUsed, ","), // Combined model names
		"choices": choices,
		"usage":   usage.Map(),
	}

	body, err := json.Marshal(completion)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal response: %w", err)
	}

	return body, nil
}

// formatRatingsStreamingResponse creates an SSE streaming response with multiple choices
func (l *RatingsLooper) formatRatingsStreamingResponse(responses []*ModelResponse, modelsUsed []string, iterations int) (*Response, error) {
	timestamp := time.Now().Unix()
	id := fmt.Sprintf("chatcmpl-looper-%d", timestamp)

	var sseChunks []string

	// First chunk: role delta for each choice
	firstChunk := map[string]interface{}{
		"id":      id,
		"object":  "chat.completion.chunk",
		"created": timestamp,
		"model":   strings.Join(modelsUsed, ","),
		"choices": func() []map[string]interface{} {
			choices := make([]map[string]interface{}, len(responses))
			for i := range responses {
				choices[i] = map[string]interface{}{
					"index": i,
					"delta": map[string]interface{}{
						"role": "assistant",
					},
				}
			}
			return choices
		}(),
	}
	firstChunkBytes, _ := json.Marshal(firstChunk)
	sseChunks = append(sseChunks, fmt.Sprintf("data: %s\n\n", firstChunkBytes))

	// Split on rune boundaries before JSON encoding so each delta preserves
	// the original UTF-8 text, including CJK and emoji at chunk boundaries.
	chunks := make([][]string, len(responses))
	maxChunks := 0
	for i, resp := range responses {
		chunks[i] = splitIntoChunks(resp.Content, 50)
		if len(chunks[i]) > maxChunks {
			maxChunks = len(chunks[i])
		}
	}

	for offset := 0; offset < maxChunks; offset++ {
		choices := make([]map[string]interface{}, len(responses))
		for i := range responses {
			content := ""
			if offset < len(chunks[i]) {
				content = chunks[i][offset]
			}
			choices[i] = map[string]interface{}{
				"index": i,
				"delta": map[string]interface{}{
					"content": content,
				},
			}
		}

		contentChunk := map[string]interface{}{
			"id":      id,
			"object":  "chat.completion.chunk",
			"created": timestamp,
			"model":   strings.Join(modelsUsed, ","),
			"choices": choices,
		}
		contentChunkBytes, _ := json.Marshal(contentChunk)
		sseChunks = append(sseChunks, fmt.Sprintf("data: %s\n\n", contentChunkBytes))
	}

	// Final chunk: finish_reason for each choice
	finalChunk := map[string]interface{}{
		"id":      id,
		"object":  "chat.completion.chunk",
		"created": timestamp,
		"model":   strings.Join(modelsUsed, ","),
		"choices": func() []map[string]interface{} {
			choices := make([]map[string]interface{}, len(responses))
			for i, resp := range responses {
				choices[i] = map[string]interface{}{
					"index":         i,
					"delta":         map[string]interface{}{},
					"finish_reason": backendFinishReason(resp),
				}
			}
			return choices
		}(),
	}
	finalChunkBytes, _ := json.Marshal(finalChunk)
	sseChunks = append(sseChunks, fmt.Sprintf("data: %s\n\n", finalChunkBytes))
	usageChunk := map[string]interface{}{
		"id": id, "object": "chat.completion.chunk", "created": timestamp,
		"model": strings.Join(modelsUsed, ","), "choices": []interface{}{}, "usage": SumUsage(responses...).Map(),
	}
	usageChunkBytes, _ := json.Marshal(usageChunk)
	sseChunks = append(sseChunks, fmt.Sprintf("data: %s\n\n", usageChunkBytes))
	sseChunks = append(sseChunks, "data: [DONE]\n\n")
	bufferedBody, err := ratingsCompletionBody(responses, modelsUsed, id, timestamp)
	if err != nil {
		return nil, err
	}

	return &Response{
		Body:          []byte(strings.Join(sseChunks, "")),
		BufferedBody:  bufferedBody,
		ContentType:   "text/event-stream",
		Model:         modelsUsed[len(modelsUsed)-1],
		ModelsUsed:    modelsUsed,
		Iterations:    iterations,
		AlgorithmType: "ratings",
		Usage:         SumUsage(responses...),
	}, nil
}
