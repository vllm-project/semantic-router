package serving

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/embedding"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelruntime/binding"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/principal"
)

// embedServices serves embedding cards. A vector is [len(input), dimension,
// layer, 1, 1, ...] truncated to the requested dimension.
type embedServices struct {
	mu       sync.Mutex
	cards    map[string]modelservice.ModelCard
	embeds   []modelservice.EmbedRequest
	fail     string
	inFlight int
	peak     int
	hold     time.Duration
}

func (f *embedServices) Card(_ context.Context, deployment string) (modelservice.ModelCard, error) {
	card, ok := f.cards[deployment]
	if !ok {
		return modelservice.ModelCard{}, modelservice.ErrUnknownDeployment
	}
	return card, nil
}

func (f *embedServices) CurrentCard(deployment string) (modelservice.ModelCard, bool) {
	card, ok := f.cards[deployment]
	return card, ok
}

func (f *embedServices) Embed(_ context.Context, deployment string, request modelservice.EmbedRequest) (modelservice.EmbedResponse, error) {
	f.mu.Lock()
	f.embeds = append(f.embeds, request)
	fail, hold := f.fail, f.hold
	f.inFlight++
	f.peak = max(f.peak, f.inFlight)
	f.mu.Unlock()
	time.Sleep(hold)
	defer func() {
		f.mu.Lock()
		f.inFlight--
		f.mu.Unlock()
	}()
	full := f.cards[deployment].Embedding.Dimensions[0]
	dimension := full
	if request.Dimensions > 0 {
		dimension = request.Dimensions
	}
	response := modelservice.EmbedResponse{Embeddings: make([][]float32, len(request.Inputs)), Inputs: make([]*modelservice.InputUsage, len(request.Inputs)), Errors: make([]string, len(request.Inputs))}
	for i, input := range request.Inputs {
		if fail != "" {
			response.Errors[i] = fail
			continue
		}
		vector := make([]float32, dimension)
		for j := range vector {
			vector[j] = 1
		}
		vector[0] = float32(len(input.Text))
		vector[1] = float32(dimension)
		vector[2] = float32(request.Layer)
		response.Embeddings[i] = vector
		response.Inputs[i] = &modelservice.InputUsage{Tokens: 4, ProcessedTokens: 4, Truncated: len(strings.Fields(input.Text)) > 8}
	}
	return response, nil
}

func (f *embedServices) embedCalls() []modelservice.EmbedRequest {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]modelservice.EmbedRequest(nil), f.embeds...)
}

func embeddingCard(id string, modalities ...string) modelservice.ModelCard {
	return modelservice.ModelCard{
		ID: id, Repo: "vllm-sr/" + id, ModelSHA256: strings.Repeat("ab", 32), Revision: strings.Repeat("1", 40),
		Surfaces: []string{"embeddings"}, MaxInputTokens: 512, MaxInputs: 3, Device: "cpu", Dtype: "float32", Engine: "native",
		Embedding: &modelservice.EmbeddingCard{Dimensions: []int{8, 4}, Layers: []int{6, 22}, Modalities: modalities, Normalized: true, Pooling: "mean"},
	}
}

func embeddingSpec(deployment string) config.ResolvedModelBinding {
	return config.ResolvedModelBinding{
		Recipe: config.DefaultRecipeName, Name: "embedding", Contract: embeddingContract,
		Binding:    config.ModelBinding{Deployment: deployment},
		Deployment: config.ModelDeployment{Provider: config.ModelRuntimeProvider, Endpoint: "http://runtime:8100", Device: "cpu", Input: config.ModelInputBudget{Overflow: "truncate"}},
	}
}

func TestEmbeddingServesViewsBatchesAndCaches(t *testing.T) {
	services := &embedServices{cards: map[string]modelservice.ModelCard{"emb-views": embeddingCard("emb-views", "text")}}
	runtime := New(services, nil)
	ctx := context.Background()
	provider, err := runtime.Embedding(ctx, embeddingSpec("emb-views"), 4, 6)
	if err != nil {
		t.Fatal(err)
	}
	defer provider.Close()
	if provider.Dimension() != 4 || provider.Backend() != Provider {
		t.Fatalf("dimension %d backend %s", provider.Dimension(), provider.Backend())
	}
	vector, err := provider.Embed(ctx, "hello there")
	if err != nil || len(vector) != 4 || vector[0] != 11 || vector[2] != 6 {
		t.Fatalf("default view: %v, %v", vector, err)
	}
	full, err := provider.EmbedWithOptions(ctx, "hello there", embedding.Options{})
	if err != nil || len(full) != 8 || full[2] != 0 {
		t.Fatalf("full view: %v, %v", full, err)
	}
	before := len(services.embedCalls())
	texts := []string{"a", "bb", "hello there", "ccc", "dddd", "a"}
	vectors, err := provider.EmbedBatch(ctx, texts)
	if err != nil || len(vectors) != len(texts) {
		t.Fatalf("batch: %v, %v", vectors, err)
	}
	for i, text := range texts {
		if vectors[i][0] != float32(len(text)) {
			t.Fatalf("batch vector %d = %v for %q", i, vectors[i], text)
		}
	}
	calls := services.embedCalls()[before:]
	embedded := 0
	for _, call := range calls {
		if len(call.Inputs) > 3 || call.Dimensions != 4 || call.Layer != 6 || call.Overflow != "truncate" {
			t.Fatalf("call %+v", call)
		}
		embedded += len(call.Inputs)
	}
	// "hello there" is cached from the first call; the repeated "a" is embedded once.
	if embedded != 4 || len(calls) != 2 {
		t.Fatalf("%d inputs in %d calls, want 4 in 2", embedded, len(calls))
	}
	vectors[0][0] = -1
	again, _ := provider.Embed(ctx, "a")
	if again[0] != 1 || len(services.embedCalls()) != before+2 {
		t.Fatalf("cached vector changed or recomputed: %v", again)
	}
}

// The semantic cache asks whether a query is read whole through its view;
// the answer comes from the call that embeds the query next.
func TestFitsInputSharesTheViewsCall(t *testing.T) {
	services := &embedServices{cards: map[string]modelservice.ModelCard{"emb-fits": embeddingCard("emb-fits", "text")}}
	ctx := context.Background()
	provider, err := New(services, nil).Embedding(ctx, embeddingSpec("emb-fits"), 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer provider.Close()
	view := embedding.WithOptions(provider, embedding.Options{Dimension: 4, Layer: 6})
	checker, ok := view.(embedding.InputChecker)
	if !ok {
		t.Fatal("an output view does not report input truncation")
	}
	long := strings.Repeat("fits long ", 5)
	before := len(services.embedCalls())
	for text, want := range map[string]bool{"fits short query": true, long: false} {
		fits, checkErr := checker.FitsInput(ctx, text)
		if checkErr != nil || fits != want {
			t.Fatalf("FitsInput(%q) = %v, %v", text, fits, checkErr)
		}
	}
	vector, err := view.Embed(ctx, long)
	calls := services.embedCalls()[before:]
	if err != nil || len(vector) != 4 || len(calls) != 2 || calls[1].Dimensions != 4 || calls[1].Layer != 6 {
		t.Fatalf("the view's vector was not shared with its truncation check: %v %v %+v", vector, err, calls)
	}
	fixed, err := embedding.NewFuncProvider("test", 2, func(context.Context, string) ([]float32, error) { return []float32{1, 0}, nil })
	if err != nil {
		t.Fatal(err)
	}
	if _, err = embedding.WithOptions(fixed, embedding.Options{}).(embedding.InputChecker).FitsInput(ctx, long); !errors.Is(err, binding.ErrCapability) {
		t.Fatalf("a provider that cannot tell reported %v", err)
	}
}

// Inputs beyond the card's limit go out in concurrent batches, at most
// eight at a time, and come back in input order.
func TestEmbeddingBatchesRunConcurrentlyInOrder(t *testing.T) {
	services := &embedServices{cards: map[string]modelservice.ModelCard{"emb-waves": embeddingCard("emb-waves", "text")}}
	provider, err := New(services, nil).Embedding(context.Background(), embeddingSpec("emb-waves"), 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer provider.Close()
	services.mu.Lock()
	services.hold, services.peak = 20*time.Millisecond, 0
	services.mu.Unlock()
	texts := make([]string, 30)
	for i := range texts {
		texts[i] = strings.Repeat("w", i+1) + " waves"
	}
	vectors, err := provider.EmbedBatch(context.Background(), texts)
	if err != nil {
		t.Fatal(err)
	}
	for i, text := range texts {
		if vectors[i][0] != float32(len(text)) {
			t.Fatalf("vector %d belongs to another input: %v", i, vectors[i])
		}
	}
	services.mu.Lock()
	defer services.mu.Unlock()
	if services.peak < 2 || services.peak > concurrentEmbedBatches {
		t.Fatalf("%d batches in flight at once, want between 2 and %d", services.peak, concurrentEmbedBatches)
	}
}

func TestEmbeddingRejectsUndeclaredViewsAndSurfaces(t *testing.T) {
	classify := modelservice.ModelCard{ID: "classify-only", Surfaces: []string{"classify"}, Device: "cpu"}
	services := &embedServices{cards: map[string]modelservice.ModelCard{"emb": embeddingCard("emb"), "cls": classify}}
	runtime := New(services, nil)
	for _, tc := range []struct {
		deployment       string
		dimension, layer int
	}{{"emb", 5, 0}, {"emb", 0, 7}, {"cls", 0, 0}, {"missing", 0, 0}} {
		if provider, err := runtime.Embedding(context.Background(), embeddingSpec(tc.deployment), tc.dimension, tc.layer); err == nil {
			_ = provider.Close()
			t.Fatalf("%+v must be rejected", tc)
		}
	}
	if _, err := New(nil, nil).Embedding(context.Background(), embeddingSpec("emb"), 0, 0); !errors.Is(err, ErrNotConfigured) {
		t.Fatalf("no services: %v", err)
	}
}

func TestEmbeddingMapsItemErrors(t *testing.T) {
	services := &embedServices{cards: map[string]modelservice.ModelCard{"emb-errors": embeddingCard("emb-errors")}}
	provider, err := New(services, nil).Embedding(context.Background(), embeddingSpec("emb-errors"), 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer provider.Close()
	services.mu.Lock()
	services.fail = "max_length_exceeded"
	services.mu.Unlock()
	if _, err := provider.Embed(context.Background(), "a text too long"); !errors.Is(err, binding.ErrInputLimit) {
		t.Fatalf("item error: %v", err)
	}
	if _, err := provider.Embed(context.Background(), "   "); !errors.Is(err, binding.ErrInvalidInput) {
		t.Fatalf("blank text: %v", err)
	}
}

// A multimodal model's card lists its modalities, which the binding reports;
// recall embeds its text.
func TestEmbeddingReportsTheModalitiesOfItsCard(t *testing.T) {
	services := &embedServices{cards: map[string]modelservice.ModelCard{"omni": embeddingCard("omni", "text", "image", "audio")}}
	provider, err := New(services, nil).Embedding(context.Background(), embeddingSpec("omni"), 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer provider.Close()
	if info := provider.EmbeddingInfo(); len(info.Modalities) != 3 {
		t.Fatalf("info %+v", info)
	}
	if _, err = provider.Embed(context.Background(), "the passport page"); err != nil {
		t.Fatal(err)
	}
}

func TestEmbeddingRepresentationIdentity(t *testing.T) {
	services := &embedServices{cards: map[string]modelservice.ModelCard{"a": embeddingCard("a"), "b": embeddingCard("b")}}
	services.cards["b"] = func(card modelservice.ModelCard) modelservice.ModelCard {
		card.ModelSHA256 = strings.Repeat("cd", 32)
		return card
	}(services.cards["b"])
	runtime := New(services, nil)
	a, err := runtime.Embedding(context.Background(), embeddingSpec("a"), 4, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	b, err := runtime.Embedding(context.Background(), embeddingSpec("b"), 4, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	view, _ := a.RepresentationIdentity(embedding.Options{Dimension: 4}, "memory-v1")
	same, _ := a.RepresentationIdentity(embedding.Options{Dimension: 4}, "memory-v1")
	full, _ := a.RepresentationIdentity(embedding.Options{}, "memory-v1")
	policy, _ := a.RepresentationIdentity(embedding.Options{Dimension: 4}, "cache-v1")
	other, _ := b.RepresentationIdentity(embedding.Options{Dimension: 4}, "memory-v1")
	if view.Fingerprint == "" || view.Fingerprint != same.Fingerprint || view.Descriptor.Dimension != 4 || full.Descriptor.Dimension != 8 {
		t.Fatalf("view %+v full %+v", view, full)
	}
	for _, distinct := range []embedding.ContentIdentity{full, policy, other} {
		if distinct.Fingerprint == view.Fingerprint {
			t.Fatalf("distinct representations share %s", view.Fingerprint)
		}
	}
}

func TestDiagnoseEmbedding(t *testing.T) {
	services := &embedServices{cards: map[string]modelservice.ModelCard{"emb-diag": embeddingCard("emb-diag")}}
	runtime := New(services, nil)
	provider, err := runtime.Embedding(context.Background(), embeddingSpec("emb-diag"), 4, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer provider.Close()
	result, err := runtime.DiagnoseEmbedding(context.Background(), string(config.DefaultRecipeName), "embedding", "diagnose me")
	if err != nil || len(result.Result.Embedding) != 4 || result.Binding.Identity.Deployment != "emb-diag" {
		t.Fatalf("diagnostic %+v, %v", result, err)
	}
}

func TestRemoteEmbeddingBatchesAndCaches(t *testing.T) {
	var mu sync.Mutex
	var requests [][]string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Input []string `json:"input"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		mu.Lock()
		requests = append(requests, body.Input)
		mu.Unlock()
		data := make([]map[string]interface{}, len(body.Input))
		for i, text := range body.Input {
			data[i] = map[string]interface{}{"index": i, "embedding": []float64{float64(len(text)), 1, 1}}
		}
		_ = json.NewEncoder(w).Encode(map[string]interface{}{"data": data})
	}))
	defer server.Close()
	spec := embeddingSpec("embedding:remote")
	spec.Deployment = config.ModelDeployment{Provider: "http"}
	provider, err := New(nil, nil).RemoteEmbedding(context.Background(), spec, embedding.OpenAICompatibleConfig{BaseURL: server.URL, Model: "remote-model"})
	if err != nil {
		t.Fatal(err)
	}
	defer provider.Close()
	vectors, err := provider.EmbedBatch(context.Background(), []string{"x", "yy", "x"})
	if err != nil || len(vectors) != 3 || vectors[1][0] != 2 || vectors[2][0] != 1 {
		t.Fatalf("vectors %v, %v", vectors, err)
	}
	if _, err := provider.Embed(context.Background(), "yy"); err != nil {
		t.Fatal(err)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(requests) != 2 || len(requests[1]) != 2 || provider.Dimension() != 3 {
		t.Fatalf("endpoint requests %v (warmup, then one batch of distinct texts)", requests)
	}
}

func TestRemoteEmbeddingPoolsByRequestPolicy(t *testing.T) {
	limited := config.ModelDeployment{Limits: &config.DeploymentLimits{MaxRequestBytes: 200}}
	firstHeader := config.ModelDeployment{ForwardRequestHeaders: []string{"X-Example-One"}}
	secondHeader := config.ModelDeployment{ForwardRequestHeaders: []string{"X-Example-Two"}}
	for _, tc := range []struct {
		name          string
		first, second config.ModelDeployment
		shared        bool
	}{
		{name: "request_limit", first: limited},
		{name: "forward_headers", first: firstHeader, second: secondHeader},
		{name: "forward_headers_reverse_order", first: secondHeader, second: firstHeader},
		{name: "identical", first: firstHeader, second: firstHeader, shared: true},
		{name: "zero_request_limit", second: config.ModelDeployment{Limits: &config.DeploymentLimits{}}, shared: true},
		{
			name:   "equivalent_header_names",
			first:  config.ModelDeployment{ForwardRequestHeaders: []string{"X-Example-One", "X-Example-Two"}},
			second: config.ModelDeployment{ForwardRequestHeaders: []string{"x-example-two", "x-example-one"}},
			shared: true,
		},
		{
			name: "explicit_default",
			second: config.ModelDeployment{
				ForwardRequestHeaders: []string{},
				Limits:                &config.DeploymentLimits{MaxRequestBytes: 16 << 20},
			},
			shared: true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var mu sync.Mutex
			var last http.Header
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				mu.Lock()
				last = r.Header.Clone()
				mu.Unlock()
				_, _ = io.WriteString(w, `{"data":[{"embedding":[1,0]}]}`)
			}))
			t.Cleanup(server.Close)
			ctx := t.Context()
			runtime := New(nil, nil)
			prepare := func(name string, deployment config.ModelDeployment) *RemoteEmbeddingProvider {
				t.Helper()
				deployment.Provider, deployment.Endpoint, deployment.Model = config.OpenAIEmbeddingsProvider, server.URL, "m"
				spec := embeddingSpec(name)
				spec.Deployment = deployment
				provider, err := runtime.RemoteEmbedding(ctx, spec, embedding.OpenAICompatibleConfig{
					BaseURL: deployment.Endpoint, Model: deployment.Model, Dimensions: 2, ExpectedDimension: 2, Deployment: &deployment,
				})
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { _ = provider.Close() })
				return provider
			}
			first := prepare("remote-one", tc.first)
			second := prepare("remote-two", tc.second)
			if first.CacheIdentity() != second.CacheIdentity() {
				t.Fatal("matching embedding models use different vector-space identities")
			}
			bindings := runtime.PreparedBindings()
			if len(bindings) != 2 {
				t.Fatalf("got %d prepared bindings, want 2", len(bindings))
			}
			if shared := bindings[0].ResourceID == bindings[1].ResourceID; shared != tc.shared {
				t.Errorf("shared resource = %t, want %t", shared, tc.shared)
			}
			if tc.shared {
				return
			}
			if tc.name == "request_limit" {
				text := strings.Repeat("a long text ", 40)
				const overLimit = "request body is 521 bytes, exceeding the limit of 200 bytes"
				if _, err := first.Embed(ctx, text); err == nil || !strings.Contains(err.Error(), overLimit) {
					t.Fatalf("200-byte limit: got %v", err)
				}
				if _, err := second.Embed(ctx, text); err != nil {
					t.Fatalf("default request limit: %v", err)
				}
				return
			}
			checkHeader := func(provider *RemoteEmbeddingProvider, name string) {
				t.Helper()
				headers := map[string]string{strings.ToLower(name): "listed", "x-example-unlisted": "unlisted"}
				callCtx := principal.ForRequestWithHeaders(ctx, "", headers)
				if _, err := provider.Embed(callCtx, t.Name()+"/"+name); err != nil {
					t.Fatal(err)
				}
				mu.Lock()
				defer mu.Unlock()
				if got, extra := last.Get(name), last.Get("X-Example-Unlisted"); got != "listed" || extra != "" {
					t.Errorf("upstream %s = %q, unlisted header = %q", name, got, extra)
				}
			}
			checkHeader(first, tc.first.ForwardRequestHeaders[0])
			checkHeader(second, tc.second.ForwardRequestHeaders[0])
		})
	}
}

func TestRemoteEmbeddingBatchIndexes(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Input []string `json:"input"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		calls.Add(1)
		var response string
		switch {
		case len(body.Input) == 1:
			response = `{"data":[{"index":0,"embedding":[1,1,1]}]}`
		case slices.Equal(body.Input, []string{"x", "yy"}):
			response = `{"data":[{"index":1,"embedding":[2,1,1]},{"index":0,"embedding":[1,1,1]}]}`
		case slices.Equal(body.Input, []string{"p", "qq"}):
			response = `{"data":[{"index":0,"embedding":[1,1,1]},{"index":0,"embedding":[2,1,1]}]}`
		default:
			http.Error(w, "unexpected batch", http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(response))
	}))
	defer server.Close()

	ctx := t.Context()
	spec := embeddingSpec("embedding:remote")
	spec.Deployment = config.ModelDeployment{Provider: "http"}
	cfg := embedding.OpenAICompatibleConfig{BaseURL: server.URL, Model: t.Name()}
	provider, err := New(nil, nil).RemoteEmbedding(ctx, spec, cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer provider.Close()

	vectors, err := provider.EmbedBatch(ctx, []string{"x", "yy", "x"})
	want := [][]float32{{1, 1, 1}, {2, 1, 1}, {1, 1, 1}}
	if err != nil || !slices.EqualFunc(vectors, want, slices.Equal[[]float32]) {
		t.Errorf("EmbedBatch() = %v, %v; want %v", vectors, err, want)
	} else if cached, cacheErr := provider.Embed(ctx, "yy"); cacheErr != nil || !slices.Equal(cached, want[1]) {
		t.Errorf("cached Embed() = %v, %v; want %v", cached, cacheErr, want[1])
	}
	vectors, err = provider.EmbedBatch(ctx, []string{"p", "qq", "p"})
	if err == nil || !strings.Contains(err.Error(), "duplicate embedding index 0") || vectors != nil {
		t.Errorf("EmbedBatch() = %v, %v; want nil vectors and duplicate embedding index 0", vectors, err)
	}
	if got := calls.Load(); got != 3 {
		t.Errorf("got %d requests, want one warmup and two batches", got)
	}
}
