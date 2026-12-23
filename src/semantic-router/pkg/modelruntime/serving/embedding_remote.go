package serving

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"
	"sync/atomic"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/embedding"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelruntime/binding"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelruntime/tasks"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
)

// RemoteEmbeddingProvider serves an embedding binding from an external
// OpenAI-compatible endpoint. It owns the connector and an admission
// reference, never the external model, and shares the vector cache.
type RemoteEmbeddingProvider struct {
	call      *binding.Resolved[embeddingRequest, []tasks.EmbeddingResult]
	recipe    string
	model     string
	dimension int
	space     string
	// delegated embeds with the requesting user's credential: no warmup,
	// which would be a Router-own call, and no vector shared across requests.
	delegated bool
	closed    atomic.Bool
}

// RemoteEmbedding prepares and warms a binding on an OpenAI-compatible endpoint.
func (r *Runtime) RemoteEmbedding(ctx context.Context, spec config.ResolvedModelBinding, cfg embedding.OpenAICompatibleConfig) (_ *RemoteEmbeddingProvider, callErr error) {
	defer func() { observePreparationFailure(spec, callErr) }()
	if spec.Deployment.Input.MaxTokens > 0 {
		return nil, fmt.Errorf("%w: a remote embedding endpoint does not report tokenizer counts", binding.ErrCapability)
	}
	if cfg.APIKeyEnv != "" {
		cfg.APIKey = os.Getenv(cfg.APIKeyEnv)
		if cfg.APIKey == "" {
			return nil, fmt.Errorf("embedding API key environment is unset")
		}
		cfg.APIKeyEnv = ""
	}
	space, err := remoteVectorSpace(cfg)
	if err != nil {
		return nil, err
	}
	execution := remoteExecutionIdentity(cfg, space)
	task, err := r.embeddingTask()
	if err != nil {
		return nil, err
	}
	identity := binding.ResourceIdentity{Artifact: cfg.BaseURL, Revision: cfg.Model, Provider: "http", Device: "external", Precision: "external", Execution: execution}
	budget, gate := resourceAdmission(spec)
	resource, err := r.Pool.Acquire(ctx, identity, budget, gate, func(context.Context) (io.Closer, error) {
		// A nil *OpenAICompatibleProvider in an io.Closer is not a nil
		// Closer: return the error without it.
		provider, buildErr := embedding.NewOpenAICompatibleProvider(cfg)
		if buildErr != nil {
			return nil, buildErr
		}
		return provider, nil
	})
	if err != nil {
		return nil, err
	}
	delegated := cfg.Deployment != nil && cfg.Deployment.Auth.Delegated()
	var warm []float32
	if delegated {
		// The deployment declares its width; configuration requires it.
		if cfg.Deployment.Capabilities != nil {
			warm = make([]float32, cfg.Deployment.Capabilities.Dimensions)
		}
	} else {
		err = resource.Use(ctx, func(value io.Closer) error {
			vectors, callErr := value.(*embedding.OpenAICompatibleProvider).EmbedBatch(ctx, []string{"semantic router embedding warmup"})
			if callErr != nil {
				return callErr
			}
			warm = vectors[0]
			return validateEmbeddingResults(embeddingRequest{Inputs: []modelservice.EmbedInput{{Text: "warmup"}}}, []tasks.EmbeddingResult{{Embedding: warm}})
		})
	}
	if err != nil || len(warm) == 0 {
		_ = resource.Close()
		if err == nil {
			err = fmt.Errorf("%w: a delegated embedding deployment declares capabilities.dimensions", binding.ErrCapability)
		}
		return nil, err
	}
	capability := binding.Capability{
		Contract: embeddingContract, Provider: "http", Device: "external", Precision: "external",
		Embedding: &binding.EmbeddingCapability{Dimension: len(warm), Modalities: []string{"text"}},
	}
	call, err := task.Resolve(taskIdentity(spec), capability, resource, func(ctx context.Context, value io.Closer, request embeddingRequest) ([]tasks.EmbeddingResult, error) {
		texts := make([]string, len(request.Inputs))
		for i, input := range request.Inputs {
			if input.Text == "" {
				return nil, fmt.Errorf("%w: a remote embedding endpoint embeds text only", binding.ErrCapability)
			}
			texts[i] = input.Text
		}
		ctx = modelservice.WithMeterDeployment(ctx, spec.Binding.Deployment)
		vectors, embedErr := value.(*embedding.OpenAICompatibleProvider).EmbedBatch(ctx, texts)
		if embedErr != nil {
			return nil, embedErr
		}
		results := make([]tasks.EmbeddingResult, len(vectors))
		for i, vector := range vectors {
			results[i] = tasks.EmbeddingResult{Embedding: vector}
		}
		return results, nil
	})
	if err != nil {
		_ = resource.Close()
		return nil, err
	}
	call.Ready()
	return &RemoteEmbeddingProvider{call: call, recipe: string(spec.Recipe), model: cfg.Model, dimension: len(warm), space: space, delegated: delegated}, nil
}

// remoteExecutionIdentity scopes connector reuse to its effective request policy.
func remoteExecutionIdentity(cfg embedding.OpenAICompatibleConfig, space string) string {
	deployment := cfg.Deployment
	if deployment == nil || cfg.HTTPClient != nil {
		return space
	}
	limit := deployment.RequestLimitOr(embedding.DefaultOpenAIRequestBytes)
	if len(deployment.ForwardRequestHeaders) == 0 && limit == embedding.DefaultOpenAIRequestBytes {
		return space
	}
	forward := make([]string, len(deployment.ForwardRequestHeaders))
	for i, name := range deployment.ForwardRequestHeaders {
		forward[i] = strings.ToLower(name)
	}
	slices.Sort(forward)
	return fmt.Sprintf("%s:%d:%q", space, limit, slices.Compact(forward))
}

// remoteVectorSpace preserves the existing fingerprint for comparable vectors.
// The API key enters only as a digest and HTTPClient contributes its identity.
func remoteVectorSpace(cfg embedding.OpenAICompatibleConfig) (string, error) {
	auth := sha256.Sum256([]byte(cfg.APIKey))
	var connection []byte
	if cfg.Deployment != nil {
		connection, _ = json.Marshal(struct {
			Auth    *config.DeploymentAuth
			Headers map[string]string
			TLS     *config.DeploymentTLS
		}{cfg.Deployment.Auth, cfg.Deployment.Headers, cfg.Deployment.TLS})
	}
	encoded, err := json.Marshal(struct {
		Endpoint, Model, Auth, Client         string
		TimeoutSeconds                        float64
		Retries, Dimension, ExpectedDimension int
		MaxResponseBytes                      int64
		Connection                            []byte
	}{cfg.BaseURL, cfg.Model, hex.EncodeToString(auth[:]), fmt.Sprintf("%p", cfg.HTTPClient), cfg.TimeoutSeconds, cfg.MaxRetries, cfg.Dimensions, cfg.ExpectedDimension, cfg.MaxResponseBytes, connection})
	if err != nil {
		return "", err
	}
	digest := sha256.Sum256(encoded)
	return hex.EncodeToString(digest[:]), nil
}

// Close releases the connector reference. A closed provider fails every
// call, cached inputs included.
func (p *RemoteEmbeddingProvider) Close() error {
	p.closed.Store(true)
	return p.call.Close()
}

// Backend names the serving path.
func (p *RemoteEmbeddingProvider) Backend() string { return config.EmbeddingBackendOpenAICompatible }

// Dimension is the endpoint's vector length.
func (p *RemoteEmbeddingProvider) Dimension() int { return p.dimension }

// EmbeddingInfo describes the endpoint's text vectors.
func (p *RemoteEmbeddingProvider) EmbeddingInfo() embedding.ModelInfo {
	return embedding.ModelInfo{Artifact: p.model, Backend: p.Backend(), Dimension: p.dimension, Modalities: []string{"text"}}
}

// CacheIdentity names the endpoint's vector space for request-local caches.
func (p *RemoteEmbeddingProvider) CacheIdentity() string { return "remote:" + p.space }

// Embed embeds one text.
func (p *RemoteEmbeddingProvider) Embed(ctx context.Context, text string) ([]float32, error) {
	vectors, err := p.EmbedBatch(ctx, []string{text})
	if err != nil {
		return nil, err
	}
	return vectors[0], nil
}

// EmbedBatch embeds texts in one endpoint call, answering repeated texts from
// the shared vector cache.
func (p *RemoteEmbeddingProvider) EmbedBatch(ctx context.Context, texts []string) ([][]float32, error) {
	if len(texts) == 0 {
		return nil, nil
	}
	if p.closed.Load() {
		return nil, binding.ErrClosed
	}
	keys := make([]embedding.VectorKey, len(texts))
	for i, text := range texts {
		keys[i] = embedding.NewVectorKey(p.CacheIdentity(), embedding.Options{}, []byte(text))
	}
	resolve := sharedVectors.Resolve
	if p.delegated {
		resolve = resolveUncached
	}
	embedded, err := resolve(ctx, keys, func(ctx context.Context, missing []int) ([]embedding.Embedded, error) {
		inputs := make([]modelservice.EmbedInput, len(missing))
		for j, i := range missing {
			inputs[j] = modelservice.EmbedInput{Text: texts[i]}
		}
		results, err := p.call.Call(ctx, p.recipe, embeddingRequest{Inputs: inputs})
		if err != nil {
			return nil, err
		}
		vectors := make([]embedding.Embedded, len(results))
		for i, result := range results {
			vectors[i] = embedding.Embedded{Vector: result.Embedding}
		}
		return vectors, nil
	})
	if err != nil {
		return nil, err
	}
	vectors := make([][]float32, len(embedded))
	for i := range embedded {
		vectors[i] = embedded[i].Vector
	}
	return vectors, nil
}

// resolveUncached embeds every input with the caller's own call, sharing no
// vector with another request.
func resolveUncached(ctx context.Context, keys []embedding.VectorKey, embed func(context.Context, []int) ([]embedding.Embedded, error)) ([]embedding.Embedded, error) {
	missing := make([]int, len(keys))
	for i := range missing {
		missing[i] = i
	}
	return embed(ctx, missing)
}
