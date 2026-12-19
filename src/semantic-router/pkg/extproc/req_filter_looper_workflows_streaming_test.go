package extproc

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/looper"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/masking"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/principal"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing/budget"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing/graph"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

type workflowStreamingCalls struct {
	mu     sync.Mutex
	models []string
}

func (c *workflowStreamingCalls) seen() []string {
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([]string(nil), c.models...)
}

func newWorkflowStreamingUpstream(t *testing.T, status int) (*httptest.Server, *workflowStreamingCalls) {
	t.Helper()
	calls := &workflowStreamingCalls{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var request struct {
			Model string `json:"model"`
		}
		require.NoError(t, json.NewDecoder(r.Body).Decode(&request))
		calls.mu.Lock()
		calls.models = append(calls.models, request.Model)
		calls.mu.Unlock()
		if status != http.StatusOK {
			http.Error(w, `{"error":{"message":"worker failed"}}`, status)
			return
		}
		writeFusionReplayCompletion(w, request.Model, []map[string]interface{}{{
			"index":         0,
			"message":       map[string]interface{}{"role": "assistant", "content": "answer from " + request.Model},
			"finish_reason": "stop",
		}}, map[string]int64{"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
	}))
	t.Cleanup(server.Close)
	return server, calls
}

func newWorkflowStreamingRouter(t *testing.T, endpoint string) (*OpenAIRouter, *RequestContext, *llmprotocol.Request) {
	t.Helper()
	looperCfg := newWorkflowLooperConfig(t, endpoint, config.WorkflowStateBackendMemory)
	enabled := true
	looperCfg.Streaming.Enabled = &enabled
	router := newWorkflowRouter(t, looperCfg)
	router.Config.ClearRouteCache = true
	router.Config.BackendModels = config.BackendModels{ModelConfig: map[string]config.ModelParams{
		"worker-model":   {Capabilities: []string{"chat"}},
		"verifier-model": {Capabilities: []string{"chat"}},
	}}
	router.ReplayRecorder = routerreplay.NewRecorder(store.NewMemoryStore(10, 0))

	replayConfig := config.DefaultRouterReplayPluginConfig()
	request := testNeutralRequest("vllm-sr/flow", "solve this task")
	request.Stream = true
	reqCtx := &RequestContext{
		RequestID:                "workflow-native-stream",
		Headers:                  map[string]string{},
		TraceContext:             context.Background(),
		SourceFormat:             llmprotocol.OpenAIChatV1,
		SemanticRequest:          request,
		ExpectStreamingResponse:  true,
		RouterReplayPluginConfig: &replayConfig,
	}
	return router, reqCtx, request
}

func requireWorkflowStateServiceCloses(t *testing.T, svc *looper.WorkflowStateService) {
	t.Helper()
	closed := make(chan error, 1)
	go func() { closed <- svc.Close() }()
	select {
	case err := <-closed:
		require.NoError(t, err)
	case <-time.After(2 * time.Second):
		t.Fatal("WorkflowStateService.Close blocked: the request leaked its workflow lease")
	}
}

func TestLooperStreamingDispatch_WorkflowsStaticFinalStreamsThroughEnvoy(t *testing.T) {
	server, calls := newWorkflowStreamingUpstream(t, http.StatusOK)
	router, reqCtx, request := newWorkflowStreamingRouter(t, server.URL)
	decision := workflowTestDecision()
	reqCtx.VSRSelectedDecision = &decision

	response, err := router.handleLooperExecution(context.Background(), request, &decision, reqCtx)
	require.NoError(t, err)
	require.Nil(t, response.GetImmediateResponse())
	common := response.GetRequestBody().GetResponse()
	require.Equal(t, ext_proc.CommonResponse_CONTINUE, common.GetStatus())

	var body map[string]interface{}
	require.NoError(t, json.Unmarshal(common.GetBodyMutation().GetBody(), &body))
	require.Equal(t, "verifier-model", body["model"])
	require.Equal(t, true, body["stream"])
	require.Equal(t, []string{"worker-model"}, calls.seen(), "Envoy, not Looper, calls the final model")

	require.True(t, reqCtx.LooperStreamingActive)
	require.Equal(t, "verifier-model", reqCtx.LooperTargetModel)
	require.Equal(t, config.DecisionAlgorithmWorkflows, reqCtx.VSRSelectionMethod)
	require.Equal(t, []string{"worker-model", "verifier-model"}, reqCtx.LooperModelsUsed)
	require.Equal(t, 2, reqCtx.LooperIterations)
	require.Equal(t, int64(15), reqCtx.LooperIntermediateUsage.TotalTokens)

	replay := attachLooperTraceToReplaySnapshot(reqCtx, []byte(`{"id":"replay"}`))
	var snapshot map[string]json.RawMessage
	require.NoError(t, json.Unmarshal(replay, &snapshot))
	require.Contains(t, snapshot, "flow")
	require.Contains(t, string(snapshot["flow"]), "answer from worker-model")

	requireWorkflowStateServiceCloses(t, router.WorkflowStateService)
}

func TestLooperStreamingDispatch_WorkflowsDynamicStreamsThePlannedFinalProducer(t *testing.T) {
	calls := &workflowStreamingCalls{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var request struct {
			Model string `json:"model"`
		}
		require.NoError(t, json.NewDecoder(r.Body).Decode(&request))
		calls.mu.Lock()
		calls.models = append(calls.models, request.Model)
		calls.mu.Unlock()
		content := "answer from " + request.Model
		if request.Model == "verifier-model" {
			content = `{"steps":[{"id":"solve","role":"worker","models":["worker-model"],"prompt":"solve"}],"final":{"model":"worker-model","prompt":"merge"}}`
		}
		writeFusionReplayCompletion(w, request.Model, []map[string]interface{}{{
			"index":         0,
			"message":       map[string]interface{}{"role": "assistant", "content": content},
			"finish_reason": "stop",
		}}, map[string]int64{"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
	}))
	t.Cleanup(server.Close)
	router, reqCtx, request := newWorkflowStreamingRouter(t, server.URL)
	decision := workflowTestDecision()
	decision.Algorithm.Workflows = &config.WorkflowsAlgorithmConfig{
		Mode:        config.WorkflowModeDynamic,
		Planner:     config.WorkflowPlannerConfig{Model: "verifier-model"},
		MaxSteps:    2,
		MaxParallel: 1,
	}
	reqCtx.VSRSelectedDecision = &decision

	response, err := router.handleLooperExecution(context.Background(), request, &decision, reqCtx)
	require.NoError(t, err)
	require.Nil(t, response.GetImmediateResponse())
	var body map[string]interface{}
	require.NoError(t, json.Unmarshal(response.GetRequestBody().GetResponse().GetBodyMutation().GetBody(), &body))
	require.Equal(t, "worker-model", body["model"])
	require.Equal(t, []string{"verifier-model", "worker-model"}, calls.seen())
	require.Equal(t, "worker-model", reqCtx.LooperTargetModel)
	require.Equal(t, 3, reqCtx.LooperIterations)
	require.Equal(t, int64(30), reqCtx.LooperIntermediateUsage.TotalTokens)

	requireWorkflowStateServiceCloses(t, router.WorkflowStateService)
}

// ledgerHopCaller consumes the request's call ledger before each hop, as the
// upstream transport does, so a test's direct hops see the call cap.
type ledgerHopCaller struct{ next graph.Caller }

func (c ledgerHopCaller) Call(ctx context.Context, req *graph.HopRequest) (*graph.HopResponse, error) {
	if err := budget.Consume(ctx); err != nil {
		return nil, err
	}
	return c.next.Call(ctx, req)
}

func TestLooperStreamingDispatch_WorkflowsPrepareKeepsThePerRequestCallCap(t *testing.T) {
	server, calls := newWorkflowStreamingUpstream(t, http.StatusOK)
	router, reqCtx, request := newWorkflowStreamingRouter(t, server.URL)
	router.hopCaller = ledgerHopCaller{next: directLooperHops(server.URL)}
	decision := workflowTestDecision()
	roles := make([]config.WorkflowRoleConfig, config.MaxUpstreamCallsPerRequest+8)
	for i := range roles {
		roles[i] = config.WorkflowRoleConfig{Name: fmt.Sprintf("role-%d", i), Models: []string{"worker-model"}}
	}
	decision.Algorithm.Workflows.Roles = roles
	decision.Algorithm.Workflows.MaxSteps = len(roles)
	reqCtx.VSRSelectedDecision = &decision

	response, err := router.handleLooperExecution(context.Background(), request, &decision, reqCtx)
	require.NoError(t, err)
	require.NotNil(t, response.GetImmediateResponse(), "a run past the call cap must not dispatch its final stage")
	require.False(t, reqCtx.LooperStreamingActive)
	// Envoy's final dispatch is the request's last allowed call.
	require.Len(t, calls.seen(), config.MaxUpstreamCallsPerRequest-1)

	requireWorkflowStateServiceCloses(t, router.WorkflowStateService)
}

func TestLooperStreamingDispatch_WorkflowsReleasesLeaseOnPrepareFailure(t *testing.T) {
	server, calls := newWorkflowStreamingUpstream(t, http.StatusInternalServerError)
	router, reqCtx, request := newWorkflowStreamingRouter(t, server.URL)
	decision := workflowTestDecision()
	reqCtx.VSRSelectedDecision = &decision

	response, err := router.handleLooperExecution(context.Background(), request, &decision, reqCtx)
	require.NoError(t, err)
	require.NotNil(t, response.GetImmediateResponse())
	require.Equal(t, int32(502), int32(response.GetImmediateResponse().GetStatus().GetCode()))
	require.False(t, reqCtx.LooperStreamingActive)
	require.NotContains(t, calls.seen(), "verifier-model")

	requireWorkflowStateServiceCloses(t, router.WorkflowStateService)
}

func TestLooperStreamingDispatch_WorkflowsReleasesLeaseOnClientCancel(t *testing.T) {
	server, _ := newWorkflowStreamingUpstream(t, http.StatusOK)
	router, reqCtx, request := newWorkflowStreamingRouter(t, server.URL)
	decision := workflowTestDecision()
	reqCtx.VSRSelectedDecision = &decision
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	response, err := router.handleLooperExecution(ctx, request, &decision, reqCtx)
	require.NoError(t, err)
	require.NotNil(t, response.GetImmediateResponse())
	// Envoy's HttpStatus has no 499; Replay keeps the client-cancelled status.
	require.EqualValues(t, 500, response.GetImmediateResponse().GetStatus().GetCode())
	record, ok := router.ReplayRecorder.GetRecord(reqCtx.RouterReplayID)
	require.True(t, ok)
	require.Equal(t, 499, record.ResponseStatus)
	require.Equal(t, routerreplay.LifecycleAborted, record.LifecycleState)

	requireWorkflowStateServiceCloses(t, router.WorkflowStateService)
}

func TestLooperStreamingBufferingReason_WorkflowsReportsSourceFormat(t *testing.T) {
	decision := &config.Decision{Algorithm: &config.AlgorithmConfig{Type: config.DecisionAlgorithmWorkflows}}
	reason := looperStreamingBufferingReason(
		looper.StageOwnership{Eligibility: looper.StreamingEligible},
		&RequestContext{SourceFormat: llmprotocol.AnthropicMessagesV1},
		decision,
	)
	require.Equal(t, "unsupported_source_format", reason)
}

// strictPlannerFinalRouter runs a dynamic workflow under strict candidate
// requirements whose planner, declared outside the decision's modelRefs,
// becomes the final producer because neither config nor plan names one.
func strictPlannerFinalRouter(t *testing.T, workerAnswer string, planner config.ModelParams) (*OpenAIRouter, *RequestContext, *llmprotocol.Request, *config.Decision) {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var request struct {
			Model string `json:"model"`
		}
		require.NoError(t, json.NewDecoder(r.Body).Decode(&request))
		content := workerAnswer
		if request.Model == "planner-model" {
			content = `{"steps":[{"id":"solve","role":"worker","models":["worker-model"],"prompt":"solve"}],"final":{"prompt":"merge"}}`
		}
		writeFusionReplayCompletion(w, request.Model, []map[string]interface{}{{
			"index":         0,
			"message":       map[string]interface{}{"role": "assistant", "content": content},
			"finish_reason": "stop",
		}}, map[string]int64{"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
	}))
	t.Cleanup(server.Close)
	router, reqCtx, request := newWorkflowStreamingRouter(t, server.URL)
	router.Config.CandidateRequirements = &config.CandidateRequirements{Context: config.CandidateContextKnownLimits}
	request.Sampling.MaxOutputTokens = llmprotocol.Int64(64)
	params := config.ModelParams{Capabilities: []string{"chat"}, ContextWindowSize: 100000, MaxOutputTokens: 4096, PreferredEndpoints: []string{"model-backend"}}
	planner.Capabilities, planner.PreferredEndpoints = params.Capabilities, params.PreferredEndpoints
	router.Config.BackendModels = config.BackendModels{
		ModelConfig: map[string]config.ModelParams{"worker-model": params, "verifier-model": params, "planner-model": planner},
		VLLMEndpoints: []config.VLLMEndpoint{{
			Name: "model-backend", Address: "127.0.0.1", Port: 8000, Type: "vllm", Weight: 1,
		}},
	}
	router.hopCaller = directLooperHops(server.URL)
	router.CredentialResolver = newTestCredentialResolver(router.Config)
	decision := workflowTestDecision()
	decision.Algorithm.Workflows = &config.WorkflowsAlgorithmConfig{
		Mode:        config.WorkflowModeDynamic,
		Planner:     config.WorkflowPlannerConfig{Model: "planner-model"},
		MaxSteps:    2,
		MaxParallel: 1,
	}
	reqCtx.VSRSelectedDecision = &decision
	return router, reqCtx, request, &decision
}

func TestLooperStreamingDispatch_WorkflowsStrictDispatchAdmitsTheDeclaredPlannerAsFinalProducer(t *testing.T) {
	router, reqCtx, request, decision := strictPlannerFinalRouter(t, "answer from worker-model",
		config.ModelParams{ContextWindowSize: 100000, MaxOutputTokens: 4096})

	response, err := router.handleLooperExecution(context.Background(), request, decision, reqCtx)
	require.NoError(t, err)
	require.Nil(t, response.GetImmediateResponse(), "the decision declares the planner, so strict dispatch admits it as the final producer")
	var body map[string]interface{}
	require.NoError(t, json.Unmarshal(response.GetRequestBody().GetResponse().GetBodyMutation().GetBody(), &body))
	require.Equal(t, "planner-model", body["model"])
	require.True(t, reqCtx.LooperStreamingActive)

	requireWorkflowStateServiceCloses(t, router.WorkflowStateService)
}

func TestLooperStreamingDispatch_WorkflowsStrictDispatchStillChecksTheSynthesizedPromptFits(t *testing.T) {
	router, reqCtx, request, decision := strictPlannerFinalRouter(t, strings.Repeat("worker evidence ", 2000),
		config.ModelParams{ContextWindowSize: 4400, MaxOutputTokens: 4096})

	response, err := router.handleLooperExecution(context.Background(), request, decision, reqCtx)
	require.NoError(t, err)
	require.NotNil(t, response.GetImmediateResponse(), "admission does not skip the demand check on the synthesized prompt")
	require.EqualValues(t, http.StatusBadRequest, response.GetImmediateResponse().GetStatus().GetCode())
	require.False(t, reqCtx.LooperStreamingActive)

	requireWorkflowStateServiceCloses(t, router.WorkflowStateService)
}

type hopContextSeen struct {
	entrypoint *config.EntrypointMapping
	credential string
	forUser    bool
	scope      masking.Scope
	runParent  *replayRunParent
}

// contextRecordingHopCaller records the context each hop is called with.
type contextRecordingHopCaller struct {
	next     graph.Caller
	mu       sync.Mutex
	contexts []hopContextSeen
}

func (c *contextRecordingHopCaller) Call(ctx context.Context, req *graph.HopRequest) (*graph.HopResponse, error) {
	seen := hopContextSeen{entrypoint: hopEntrypointFrom(ctx), runParent: replayRunParentFrom(ctx)}
	seen.credential, seen.forUser = principal.RequestCredential(ctx)
	seen.scope, _ = masking.RequestScope(ctx)
	c.mu.Lock()
	c.contexts = append(c.contexts, seen)
	c.mu.Unlock()
	return c.next.Call(ctx, req)
}

func TestLooperStreamingDispatch_WorkflowsPreparedHopsActForTheClientRequest(t *testing.T) {
	server, _ := newWorkflowStreamingUpstream(t, http.StatusOK)
	router, reqCtx, request := newWorkflowStreamingRouter(t, server.URL)
	hops := &contextRecordingHopCaller{next: directLooperHops(server.URL)}
	router.hopCaller = hops
	entrypoint := &config.EntrypointMapping{}
	reqCtx.entrypoint = entrypoint
	reqCtx.TraceContext = masking.WithRequestScope(
		principal.ForRequest(context.Background(), "client-credential"),
		masking.Scope{Principal: "client", RootSession: "root"},
	)
	decision := workflowTestDecision()
	reqCtx.VSRSelectedDecision = &decision

	response, err := router.handleLooperExecution(context.Background(), request, &decision, reqCtx)
	require.NoError(t, err)
	require.Nil(t, response.GetImmediateResponse())
	require.NotEmpty(t, hops.contexts)
	for _, seen := range hops.contexts {
		require.Same(t, entrypoint, seen.entrypoint, "a hop keeps the client's entrypoint policy")
		require.True(t, seen.forUser)
		require.Equal(t, "client-credential", seen.credential)
		require.Equal(t, masking.Scope{Principal: "client", RootSession: "root"}, seen.scope)
		require.NotNil(t, seen.runParent)
		require.Equal(t, reqCtx.RequestID, seen.runParent.requestID)
	}

	requireWorkflowStateServiceCloses(t, router.WorkflowStateService)
}

func TestLooperStreamingDispatch_WorkflowsUnreportedStepUsageSettlesACompletedStreamWithoutPartialTotals(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var request struct {
			Model string `json:"model"`
		}
		require.NoError(t, json.NewDecoder(r.Body).Decode(&request))
		writeFusionReplayCompletion(w, request.Model, []map[string]interface{}{{
			"index":         0,
			"message":       map[string]interface{}{"role": "assistant", "content": "answer from " + request.Model},
			"finish_reason": "stop",
		}}, nil)
	}))
	t.Cleanup(server.Close)
	sessiontelemetry.ResetLastModelForTesting()
	t.Cleanup(sessiontelemetry.ResetLastModelForTesting)
	router, reqCtx, request := newWorkflowStreamingRouter(t, server.URL)
	decision := workflowTestDecision()
	reqCtx.VSRSelectedDecision = &decision
	reqCtx.VSRSelectedDecisionName = decision.Name
	reqCtx.SessionID = "workflow-session"

	response, err := router.handleLooperExecution(context.Background(), request, &decision, reqCtx)
	require.NoError(t, err)
	require.Nil(t, response.GetImmediateResponse())
	require.True(t, reqCtx.LooperStreamingActive)
	require.True(t, reqCtx.LooperIntermediateUsage.Unreported, "the worker omitted usage")

	_, err = router.handleResponseHeaders(&ext_proc.ProcessingRequest_ResponseHeaders{
		ResponseHeaders: &ext_proc.HttpHeaders{Headers: &core.HeaderMap{Headers: []*core.HeaderValue{
			{Key: ":status", Value: "200"},
			{Key: "content-type", Value: "text/event-stream"},
		}}},
	}, reqCtx)
	require.NoError(t, err)
	chunks := []string{
		"data: {\"id\":\"chatcmpl-final\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"verifier-model\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"merged\"},\"finish_reason\":\"stop\"}]}\n\n",
		"data: {\"id\":\"chatcmpl-final\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"verifier-model\",\"choices\":[],\"usage\":{\"prompt_tokens\":18,\"completion_tokens\":7,\"total_tokens\":25}}\n\ndata: [DONE]\n\n",
	}
	for i, chunk := range chunks {
		_, err = router.handleResponseBody(&ext_proc.ProcessingRequest_ResponseBody{
			ResponseBody: &ext_proc.HttpBody{Body: []byte(chunk), EndOfStream: i == len(chunks)-1},
		}, reqCtx)
		require.NoError(t, err)
	}

	require.False(t, reqCtx.StreamingAborted, "the final stream itself completed")
	require.True(t, reqCtx.LooperUsageSettled)
	record, ok := router.ReplayRecorder.GetRecord(reqCtx.RouterReplayID)
	require.True(t, ok)
	require.NotEqual(t, routerreplay.LifecycleFailed, record.LifecycleState)
	require.NotEqual(t, "upstream_stream_incomplete", record.TerminalReason)
	require.Nil(t, record.PromptTokens, "the final call's usage alone is not the run's usage")
	require.Nil(t, record.CompletionTokens)
	require.Nil(t, record.TotalTokens)
	model, ok := sessiontelemetry.GetLastModel(routingSessionStateKey(reqCtx))
	require.True(t, ok, "the served turn still sets session continuity")
	require.Equal(t, reqCtx.RequestModel, model)
}
