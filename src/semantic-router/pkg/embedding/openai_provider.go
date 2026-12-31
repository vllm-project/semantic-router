package embedding

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelruntime/connector"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing/budget"
	httputil "github.com/vllm-project/semantic-router/src/semantic-router/pkg/utils/http"
)

const (
	maxErrorBodyBytes       = 4096
	defaultTimeoutSeconds   = 10
	defaultMaxResponseBytes = 16 * 1024 * 1024
	baseRetryDelay          = 50 * time.Millisecond
	maxRetryDelay           = 500 * time.Millisecond
)

// DefaultOpenAIRequestBytes is the request body limit for an OpenAI-compatible
// embedding connector when the deployment leaves it unset.
const DefaultOpenAIRequestBytes = 16 * 1024 * 1024

type OpenAICompatibleConfig struct {
	APIKey            string `json:"-"`
	BaseURL           string
	Model             string
	APIKeyEnv         string
	TimeoutSeconds    float64
	MaxRetries        int
	MaxResponseBytes  int64
	Dimensions        int
	ExpectedDimension int
	HTTPClient        *http.Client
	// Deployment, when set, is the openai_embeddings deployment whose
	// connection block (auth, headers, tls, limits) every call uses.
	Deployment *config.ModelDeployment
}

type OpenAICompatibleProvider struct {
	connector         *connector.Client
	apiKey            string
	endpoint          string
	model             string
	apiKeyEnv         string
	timeout           time.Duration
	maxRetries        int
	maxResponseBytes  int64
	dimensions        int
	expectedDimension int
	client            *http.Client
}

// EmbedFullInput relies on the OpenAI embeddings contract: an input beyond the
// model's limit is rejected. The client sends the complete text and never asks
// the server to truncate it; endpoint errors remain errors for the consumer.
func (p *OpenAICompatibleProvider) EmbedFullInput(ctx context.Context, text string) ([]float32, error) {
	return p.Embed(ctx, text)
}

type embeddingsRequest struct {
	Model      string   `json:"model"`
	Input      []string `json:"input"`
	Dimensions int      `json:"dimensions,omitempty"`
}

type embeddingsResponse struct {
	Usage *struct {
		PromptTokens int `json:"prompt_tokens"`
	} `json:"usage"`
	Data  []embeddingDatum `json:"data"`
	Error *providerError   `json:"error,omitempty"`
}

type embeddingDatum struct {
	Index     int       `json:"index"`
	Embedding []float64 `json:"embedding"`
}

type providerError struct {
	Message string `json:"message"`
	Type    string `json:"type,omitempty"`
	Code    string `json:"code,omitempty"`
}

func NewOpenAICompatibleProvider(cfg OpenAICompatibleConfig) (*OpenAICompatibleProvider, error) {
	endpoint, err := embeddingsEndpoint(cfg.BaseURL)
	if err != nil {
		return nil, err
	}
	model := strings.TrimSpace(cfg.Model)
	if model == "" {
		return nil, fmt.Errorf("embedding endpoint model is required for backend %q", config.EmbeddingBackendOpenAICompatible)
	}
	if cfg.ExpectedDimension > 0 && cfg.Dimensions > 0 && cfg.ExpectedDimension != cfg.Dimensions {
		return nil, fmt.Errorf("embedding endpoint dimensions (%d) must match the expected dimension (%d)", cfg.Dimensions, cfg.ExpectedDimension)
	}
	if cfg.TimeoutSeconds < 0 {
		return nil, fmt.Errorf("embedding endpoint timeout_seconds must be non-negative")
	}
	maxResponseBytes, err := resolveMaxResponseBytes(cfg.MaxResponseBytes)
	if err != nil {
		return nil, err
	}

	timeout := config.DurationFromSeconds(cfg.TimeoutSeconds)
	if timeout == 0 {
		timeout = time.Duration(defaultTimeoutSeconds) * time.Second
	}
	client := cfg.HTTPClient
	if client == nil {
		client = &http.Client{Timeout: timeout}
	} else if client.Timeout == 0 && timeout > 0 {
		copyClient := *client
		copyClient.Timeout = timeout
		client = &copyClient
	}

	provider := &OpenAICompatibleProvider{
		endpoint:          endpoint,
		apiKey:            cfg.APIKey,
		model:             model,
		apiKeyEnv:         strings.TrimSpace(cfg.APIKeyEnv),
		timeout:           timeout,
		maxRetries:        max(0, cfg.MaxRetries),
		maxResponseBytes:  maxResponseBytes,
		dimensions:        cfg.Dimensions,
		expectedDimension: cfg.ExpectedDimension,
		client:            client,
	}
	if cfg.HTTPClient == nil && cfg.Deployment != nil {
		deployment := *cfg.Deployment
		deployment.Endpoint = endpoint
		remote, err := connector.ForDeployment(deployment, connector.Options{AttemptTimeout: timeout, MaxRetries: provider.maxRetries, MaxRequestBytes: DefaultOpenAIRequestBytes, MaxResponseBytes: maxResponseBytes, MaxErrorBytes: maxErrorBodyBytes})
		if err != nil {
			return nil, err
		}
		provider.connector, provider.apiKey, provider.apiKeyEnv = remote, "", ""
		provider.maxRetries = 0 // The deployment connector owns transport retries.
		return provider, nil
	}
	if cfg.HTTPClient == nil {
		remote, err := connector.New(endpoint, func(_ context.Context, req *http.Request) error {
			key, err := provider.resolveAPIKey()
			if err != nil {
				return err
			}
			if key != "" {
				req.Header.Set("Authorization", "Bearer "+key)
			}
			return nil
		}, connector.Options{AttemptTimeout: timeout, MaxRetries: 0, MaxRequestBytes: DefaultOpenAIRequestBytes, MaxResponseBytes: maxResponseBytes, MaxErrorBytes: maxErrorBodyBytes})
		if err != nil {
			return nil, err
		}
		provider.connector = remote
	}
	return provider, nil
}

func resolveMaxResponseBytes(maxResponseBytes int64) (int64, error) {
	if maxResponseBytes < 0 {
		return 0, fmt.Errorf("embedding endpoint max_response_bytes must be non-negative")
	}
	if maxResponseBytes == 0 {
		return defaultMaxResponseBytes, nil
	}
	return maxResponseBytes, nil
}

func (p *OpenAICompatibleProvider) Embed(ctx context.Context, text string) ([]float32, error) {
	embeddings, err := p.EmbedBatch(ctx, []string{text})
	if err != nil {
		return nil, err
	}
	return embeddings[0], nil
}

func (p *OpenAICompatibleProvider) EmbedBatch(ctx context.Context, texts []string) ([][]float32, error) {
	if len(texts) == 0 {
		return [][]float32{}, nil
	}
	apiKey, err := p.resolveAPIKey()
	if err != nil {
		return nil, err
	}

	var lastErr error
	attempts := 0
	for attempt := 1; ; attempt++ {
		embeddings, callAttempts, callErr := p.embedBatchOnce(ctx, texts, apiKey)
		if callErr == nil {
			return embeddings, nil
		}
		attempts += callAttempts
		lastErr = callErr
		if attempt > p.maxRetries || !shouldRetryEmbeddingError(callErr) {
			break
		}
		if waitErr := waitBeforeRetry(ctx, attempt); waitErr != nil {
			lastErr = waitErr
			break
		}
	}
	if isTimeoutError(lastErr) {
		return nil, fmt.Errorf("embedding provider request timed out after %d attempt(s): %w", attempts, lastErr)
	}
	return nil, fmt.Errorf("embedding provider request failed after %d attempt(s): %w", attempts, lastErr)
}

func waitBeforeRetry(ctx context.Context, attempt int) error {
	delay := baseRetryDelay << max(0, attempt-1)
	if delay > maxRetryDelay {
		delay = maxRetryDelay
	}
	timer := time.NewTimer(delay)
	defer timer.Stop()
	select {
	case <-timer.C:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (p *OpenAICompatibleProvider) Dimension() int {
	if p.expectedDimension > 0 {
		return p.expectedDimension
	}
	return p.dimensions
}

func (p *OpenAICompatibleProvider) Backend() string {
	return config.EmbeddingBackendOpenAICompatible
}

// meteredCall is an embeddings call and whether the provider replied: a call
// no provider answered, whose connection failed or timed out before any
// reply, charged nothing and is no call to price.
type meteredCall struct {
	modelservice.ModelCall
	replied bool
}

func (p *OpenAICompatibleProvider) embedBatchOnce(ctx context.Context, texts []string, apiKey string) ([][]float32, int, error) {
	call := meteredCall{ModelCall: modelservice.ModelCall{Kind: "embeddings", Model: p.model}}
	defer func() {
		if call.replied {
			modelservice.RecordModelCall(ctx, call.ModelCall)
		}
	}()
	body, err := json.Marshal(embeddingsRequest{Model: p.model, Input: texts, Dimensions: p.dimensions})
	if err != nil {
		return nil, 0, err
	}

	if p.connector != nil {
		return p.embeddingConnectorOnce(ctx, body, texts, &call)
	}
	embeddings, err := p.embeddingHTTPOnce(ctx, body, texts, apiKey, &call)
	return embeddings, 1, err
}

func (p *OpenAICompatibleProvider) embeddingConnectorOnce(ctx context.Context, body []byte, texts []string, call *meteredCall) ([][]float32, int, error) {
	operation := connector.Operation{Name: "embedding.v1", Method: http.MethodPost, RetrySafe: true}
	response, callErr := p.connector.DoRequest(ctx, operation, connector.Request{Body: body})
	if callErr != nil {
		var transport *connector.Error
		if !errors.As(callErr, &transport) {
			return nil, 0, callErr
		}
		call.replied = transport.StatusCode != 0
		if transport.StatusCode == http.StatusUnauthorized || transport.StatusCode == http.StatusForbidden {
			return nil, transport.Attempt, fmt.Errorf("embedding provider authentication failed: %w", callErr)
		}
		return nil, transport.Attempt, callErr
	}
	call.replied = true
	decoded, decodeErr := decodeEmbeddingResponse(bytes.NewReader(response.Body), p.maxResponseBytes)
	if decoded.Usage != nil {
		call.HasUsage, call.InputTokens = true, decoded.Usage.PromptTokens
	}
	if decodeErr != nil {
		return nil, response.Attempts, decodeErr
	}
	if decoded.Error != nil && decoded.Error.Message != "" {
		return nil, response.Attempts, fmt.Errorf("embedding provider error: %s", decoded.Error.Message)
	}
	embeddings, err := p.parseEmbeddings(decoded.Data, len(texts))
	return embeddings, response.Attempts, err
}

func (p *OpenAICompatibleProvider) embeddingHTTPOnce(ctx context.Context, body []byte, texts []string, apiKey string, call *meteredCall) ([][]float32, error) {
	attemptCtx := ctx
	var cancel context.CancelFunc
	if p.timeout > 0 {
		attemptCtx, cancel = context.WithTimeout(ctx, p.timeout)
	}
	if cancel != nil {
		defer cancel()
	}

	resp, err := p.sendEmbeddingHTTP(attemptCtx, body, apiKey)
	if err != nil {
		return nil, err
	}
	call.replied = true
	defer resp.Body.Close()

	if resp.StatusCode < http.StatusOK || resp.StatusCode >= http.StatusMultipleChoices {
		return nil, responseError(resp)
	}

	decoded, err := decodeEmbeddingResponse(resp.Body, p.maxResponseBytes)
	if decoded.Usage != nil {
		call.HasUsage, call.InputTokens = true, decoded.Usage.PromptTokens
	}
	if err != nil {
		return nil, err
	}
	if decoded.Error != nil && decoded.Error.Message != "" {
		return nil, fmt.Errorf("embedding provider error: %s", decoded.Error.Message)
	}
	return p.parseEmbeddings(decoded.Data, len(texts))
}

func (p *OpenAICompatibleProvider) sendEmbeddingHTTP(ctx context.Context, body []byte, apiKey string) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, p.endpoint, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	if apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}

	// The normal connector path accounts for its own calls. Only this
	// mutually exclusive injected-client path needs a reservation here.
	if budgetErr := budget.Consume(ctx); budgetErr != nil {
		_ = req.Body.Close()
		return nil, budgetErr
	}
	return p.client.Do(req)
}

func decodeEmbeddingResponse(body io.Reader, maxResponseBytes int64) (embeddingsResponse, error) {
	responseBody, err := httputil.ReadLimitedBody(body, maxResponseBytes)
	if err != nil {
		return embeddingsResponse{}, fmt.Errorf("read embedding response: %w", err)
	}

	decoder := json.NewDecoder(bytes.NewReader(responseBody))
	var decoded embeddingsResponse
	if err = decoder.Decode(&decoded); err != nil {
		return embeddingsResponse{}, fmt.Errorf("decode embedding response: %w", err)
	}
	// Decode consumes only the first JSON value, so a response body that
	// continues after the embeddings object would otherwise be accepted as
	// long as that first value parsed. Require the stream to end here.
	var trailing json.RawMessage
	err = decoder.Decode(&trailing)
	switch {
	case err == nil:
		return embeddingsResponse{}, fmt.Errorf("decode embedding response: unexpected second JSON value after embeddings object")
	case errors.Is(err, io.EOF):
		return decoded, nil
	default:
		return embeddingsResponse{}, fmt.Errorf("decode embedding response: unexpected trailing data after embeddings object: %w", err)
	}
}

func (p *OpenAICompatibleProvider) parseEmbeddings(data []embeddingDatum, expectedCount int) ([][]float32, error) {
	if len(data) != expectedCount {
		return nil, fmt.Errorf("embedding provider returned %d embedding(s), expected %d", len(data), expectedCount)
	}

	result := make([][]float32, expectedCount)
	for sequentialIndex, item := range data {
		index, err := resolveEmbeddingIndex(item, sequentialIndex, expectedCount)
		if err != nil {
			return nil, err
		}
		if result[index] != nil {
			return nil, fmt.Errorf("embedding provider returned duplicate embedding index %d", index)
		}
		converted, err := p.convertEmbedding(item.Embedding)
		if err != nil {
			return nil, fmt.Errorf("embedding index %d: %w", index, err)
		}
		result[index] = converted
	}
	if err := ensureCompleteEmbeddings(result); err != nil {
		return nil, err
	}
	return result, nil
}

func resolveEmbeddingIndex(item embeddingDatum, sequentialIndex int, expectedCount int) (int, error) {
	index := item.Index
	if expectedCount == 1 && index == 0 {
		return 0, nil
	}
	if index == 0 && sequentialIndex > 0 {
		index = sequentialIndex
	}
	if index < 0 || index >= expectedCount {
		return 0, fmt.Errorf("embedding provider returned invalid embedding index %d", item.Index)
	}
	return index, nil
}

func ensureCompleteEmbeddings(result [][]float32) error {
	for i, embedding := range result {
		if embedding == nil {
			return fmt.Errorf("embedding provider omitted embedding index %d", i)
		}
	}
	return nil
}

func (p *OpenAICompatibleProvider) convertEmbedding(values []float64) ([]float32, error) {
	if len(values) == 0 {
		return nil, fmt.Errorf("empty embedding vector")
	}
	if p.expectedDimension > 0 && len(values) != p.expectedDimension {
		return nil, fmt.Errorf("embedding dimension mismatch: got %d, want %d", len(values), p.expectedDimension)
	}
	embedding := make([]float32, len(values))
	for i, value := range values {
		converted := float32(value)
		// A float64 that is finite in its own range can still overflow to
		// infinity when rounded to float32, so validate the converted value
		// instead of the decoded one.
		if math.IsInf(float64(converted), 0) {
			return nil, fmt.Errorf("component %d value %v overflows float32", i, value)
		}
		embedding[i] = converted
	}
	return embedding, nil
}

func (p *OpenAICompatibleProvider) resolveAPIKey() (string, error) {
	if p.apiKey != "" {
		return p.apiKey, nil
	}
	if p.apiKeyEnv == "" {
		return "", nil
	}
	value := os.Getenv(p.apiKeyEnv)
	if value == "" {
		return "", fmt.Errorf("embedding API key env %q is not set", p.apiKeyEnv)
	}
	return value, nil
}

func embeddingsEndpoint(baseURL string) (string, error) {
	baseURL = strings.TrimSpace(baseURL)
	if baseURL == "" {
		return "", fmt.Errorf("embedding endpoint base_url is required for backend %q", config.EmbeddingBackendOpenAICompatible)
	}
	parsed, err := url.Parse(baseURL)
	if err != nil {
		return "", fmt.Errorf("invalid embedding endpoint base_url %q: %w", baseURL, err)
	}
	if parsed.Scheme == "" || parsed.Host == "" {
		return "", fmt.Errorf("embedding endpoint base_url %q must include scheme and host", baseURL)
	}
	// Trim only literal separators. EscapedPath is valid, and trimming '/' preserves every escape.
	parsed.RawPath = strings.TrimRight(parsed.EscapedPath(), "/")
	parsed.Path, _ = url.PathUnescape(parsed.RawPath)
	if !strings.HasSuffix(parsed.Path, "/embeddings") {
		parsed.RawPath += "/embeddings"
		parsed.Path += "/embeddings"
	}
	parsed.RawQuery = ""
	return parsed.String(), nil
}

type embeddingHTTPError struct {
	statusCode int
	message    string
	retryable  bool
}

func (e *embeddingHTTPError) Error() string {
	return e.message
}

func responseError(resp *http.Response) error {
	body, _ := io.ReadAll(io.LimitReader(resp.Body, maxErrorBodyBytes))
	bodyText := strings.TrimSpace(string(body))
	if bodyText == "" {
		bodyText = http.StatusText(resp.StatusCode)
	}
	message := fmt.Sprintf("embedding provider returned status %d: %s", resp.StatusCode, bodyText)
	if resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden {
		message = fmt.Sprintf("embedding provider authentication failed with status %d: %s", resp.StatusCode, bodyText)
	}
	return &embeddingHTTPError{
		statusCode: resp.StatusCode,
		message:    message,
		retryable:  resp.StatusCode == http.StatusTooManyRequests || resp.StatusCode >= http.StatusInternalServerError,
	}
}

func shouldRetryEmbeddingError(err error) bool {
	var transport *connector.Error
	if errors.As(err, &transport) {
		return transport.Retryable
	}
	var httpErr *embeddingHTTPError
	if errors.As(err, &httpErr) {
		return httpErr.retryable
	}
	return isTimeoutError(err) || isTemporaryNetworkError(err)
}

func isTimeoutError(err error) bool {
	if errors.Is(err, context.DeadlineExceeded) {
		return true
	}
	var netErr net.Error
	return errors.As(err, &netErr) && netErr.Timeout()
}

func isTemporaryNetworkError(err error) bool {
	var netErr net.Error
	return errors.As(err, &netErr) && netErr.Temporary()
}

// Close releases idle owned connections without stopping the remote service.
func (p *OpenAICompatibleProvider) Close() error {
	if p.connector != nil {
		return p.connector.Close()
	}
	p.client.CloseIdleConnections()
	return nil
}
