package extproc

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/memory"
)

type mockChatRequest struct {
	Model    string            `json:"model"`
	Messages []mockChatMessage `json:"messages"`
}

type mockChatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type mockChatResponse struct {
	ID      string           `json:"id"`
	Choices []mockChatChoice `json:"choices"`
}

type mockChatChoice struct {
	Message mockChatMessage `json:"message"`
}

// createMockRouterConfig names the mock chat server as the memory query
// rewrite's openai_chat deployment.
func createMockRouterConfig(serverURL string) *config.RouterConfig {
	cfg := &config.RouterConfig{}
	cfg.ModelDeployments = map[string]config.ModelDeployment{"rewriter": {
		Provider: config.OpenAIChatProvider, Endpoint: serverURL + "/v1", Model: "test-model", TimeoutMs: 5000,
	}}
	cfg.Memory.QueryRewrite = &config.MemoryQueryRewriteConfig{Deployment: "rewriter"}
	return cfg
}

func TestBuildSearchQuery_NoExternalModel(t *testing.T) {
	history := []ConversationMessage{
		{Role: "user", Content: "Planning vacation to Hawaii"},
	}

	result, err := BuildSearchQuery(context.Background(), history, "How much?", nil)
	require.NoError(t, err)
	assert.Equal(t, "How much?", result, "should return original when no routerCfg")

	routerCfg := &config.RouterConfig{}
	result, err = BuildSearchQuery(context.Background(), nil, "test query", routerCfg)
	require.NoError(t, err)
	assert.Equal(t, "test query", result, "should return original when no external models")
}

func TestBuildSearchQuery_WithMockLLM(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assert.Equal(t, "/v1/chat/completions", r.URL.Path)
		assert.Equal(t, "application/json", r.Header.Get("Content-Type"))

		var req mockChatRequest
		err := json.NewDecoder(r.Body).Decode(&req)
		require.NoError(t, err)

		assert.Equal(t, "test-model", req.Model)
		assert.Len(t, req.Messages, 2)
		assert.Equal(t, "system", req.Messages[0].Role)
		assert.Equal(t, "user", req.Messages[1].Role)
		assert.Contains(t, req.Messages[1].Content, "How much?")
		assert.Contains(t, req.Messages[1].Content, "Hawaii")

		resp := mockChatResponse{
			ID: "chatcmpl-rewrite",
			Choices: []mockChatChoice{
				{Message: mockChatMessage{Role: "assistant", Content: "What is the budget for the Hawaii vacation?"}},
			},
		}

		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer server.Close()

	routerCfg := createMockRouterConfig(server.URL)

	history := []ConversationMessage{
		{Role: "user", Content: "Planning vacation to Hawaii"},
		{Role: "assistant", Content: "Hawaii sounds great! What's your budget?"},
	}

	result, err := BuildSearchQuery(context.Background(), history, "How much?", routerCfg)
	require.NoError(t, err)
	assert.Equal(t, "What is the budget for the Hawaii vacation?", result)
}

func TestBuildSearchQuery_ResponseLimit(t *testing.T) {
	responseBody, err := json.Marshal(mockChatResponse{
		ID: "chatcmpl-rewrite",
		Choices: []mockChatChoice{
			{Message: mockChatMessage{Role: "assistant", Content: "rewritten query"}},
		},
	})
	require.NoError(t, err)

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write(responseBody)
	}))
	defer server.Close()

	tests := []struct {
		name  string
		limit int64
		want  string
	}{
		{name: "at limit is parsed", limit: int64(len(responseBody)), want: "rewritten query"},
		{name: "one byte over falls back", limit: int64(len(responseBody) - 1), want: "original query"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			routerCfg := createMockRouterConfig(server.URL)
			rewriter := routerCfg.ModelDeployments["rewriter"]
			rewriter.Limits = &config.DeploymentLimits{MaxResponseBytes: tt.limit}
			routerCfg.ModelDeployments["rewriter"] = rewriter

			result, err := BuildSearchQuery(context.Background(), nil, "original query", routerCfg)
			require.NoError(t, err)
			assert.Equal(t, tt.want, result)
		})
	}
}

func TestBuildSearchQuery_SelfContainedQuery(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		resp := mockChatResponse{
			ID: "chatcmpl-rewrite",
			Choices: []mockChatChoice{
				{Message: mockChatMessage{Role: "assistant", Content: "What is the capital of France?"}},
			},
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer server.Close()

	routerCfg := createMockRouterConfig(server.URL)

	result, err := BuildSearchQuery(context.Background(), nil, "What is the capital of France?", routerCfg)
	require.NoError(t, err)
	assert.Equal(t, "What is the capital of France?", result, "self-contained query should remain unchanged")
}

func TestBuildSearchQuery_LLMError_FallbackToOriginal(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer server.Close()

	routerCfg := createMockRouterConfig(server.URL)
	result, err := BuildSearchQuery(context.Background(), nil, "original query", routerCfg)
	require.NoError(t, err)
	assert.Equal(t, "original query", result, "should fallback to original on error")
}

func TestBuildSearchQuery_CleanupQuotes(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		resp := mockChatResponse{
			ID: "chatcmpl-rewrite",
			Choices: []mockChatChoice{
				{Message: mockChatMessage{Role: "assistant", Content: `"What is my budget for Hawaii?"`}},
			},
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer server.Close()

	routerCfg := createMockRouterConfig(server.URL)
	result, err := BuildSearchQuery(context.Background(), nil, "How much?", routerCfg)
	require.NoError(t, err)
	assert.Equal(t, "What is my budget for Hawaii?", result, "should strip quotes")
}

func TestBuildSearchQuery_CleanupWhitespace(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		resp := mockChatResponse{
			ID: "chatcmpl-rewrite",
			Choices: []mockChatChoice{
				{Message: mockChatMessage{Role: "assistant", Content: "  What is the budget?  \n"}},
			},
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer server.Close()

	routerCfg := createMockRouterConfig(server.URL)

	result, err := BuildSearchQuery(context.Background(), nil, "How much?", routerCfg)
	require.NoError(t, err)
	assert.Equal(t, "What is the budget?", result, "should trim whitespace")
}

func TestBuildSearchQuery_EmptyChoices(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		resp := mockChatResponse{
			Choices: []mockChatChoice{},
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer server.Close()

	routerCfg := createMockRouterConfig(server.URL)

	result, err := BuildSearchQuery(context.Background(), nil, "original query", routerCfg)
	require.NoError(t, err)
	assert.Equal(t, "original query", result, "should fallback on empty choices")
}

type rewriteQueryStore struct {
	noopMemoryStore
	queries []string
}

func (s *rewriteQueryStore) Retrieve(_ context.Context, opts memory.RetrieveOptions) ([]*memory.RetrieveResult, error) {
	s.queries = append(s.queries, opts.Query)
	return []*memory.RetrieveResult{{
		Memory: &memory.Memory{Content: "The user's deadline is Friday."}, Score: 0.9,
	}}, nil
}

func TestMemoryRetrievalAfterQueryRewriteCleanup(t *testing.T) {
	const original = "What is my deadline?"
	for _, tc := range []struct {
		name    string
		content string
		want    string
	}{
		{"whitespace", " \t\n", original},
		{"quotes only", "\"\"", original},
		{"quoted whitespace", "\"   \"", original},
		{"thinking only", "<think>checking context</think>", original},
		{"valid rewrite", "<think>checking context</think>\n\"Project deadline?\"", "Project deadline?"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				_ = json.NewEncoder(w).Encode(mockChatResponse{
					ID:      "chatcmpl-rewrite",
					Choices: []mockChatChoice{{Message: mockChatMessage{Role: "assistant", Content: tc.content}}},
				})
			}))
			defer server.Close()

			cfg := createMockRouterConfig(server.URL)
			cfg.GlobalPlugins = []config.DecisionPlugin{memoryTestPlugin()}
			cfg.Memory.InUse, cfg.Memory.Backend = true, "milvus"
			store := &rewriteQueryStore{}
			router := &OpenAIRouter{Config: cfg, MemoryStore: store}
			request := testNeutralRequest("entrypoint", original)
			ctx := &RequestContext{
				Headers:         map[string]string{"x-authz-user-id": "user-1"},
				TraceContext:    context.Background(),
				SemanticRequest: request,
			}

			require.NoError(t, router.retrieveContextSources(ctx, original, request))
			assert.Equal(t, []string{tc.want}, store.queries)
			assert.Equal(t, "injected", ctx.MemoryReason)
			assert.False(t, ctx.MemoryFailOpen)
		})
	}
}
