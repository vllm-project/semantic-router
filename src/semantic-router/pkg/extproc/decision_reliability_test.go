package extproc

import (
	"testing"
	"time"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

func reliableDecision(r config.DecisionReliability) *config.Decision {
	return &config.Decision{Name: "slow_route", Reliability: &r}
}

func headerValues(options []*core.HeaderValueOption) map[string]string {
	out := map[string]string{}
	for _, option := range options {
		out[option.GetHeader().GetKey()] = string(option.GetHeader().GetRawValue())
	}
	return out
}

func TestCallReliabilityConvertsTheDecisionBlock(t *testing.T) {
	require.Nil(t, callReliability(nil))
	require.Nil(t, callReliability(&config.Decision{Name: "plain"}))

	zero := 0
	got := callReliability(reliableDecision(config.DecisionReliability{
		TotalTimeout: "90s", PerTryTimeout: "0s", FirstByteTimeout: "5s", RetryCount: &zero,
		RetryOn: " reset, 5xx ,", RetriableStatusCodes: []int{429}, RetryAfterMax: "10s",
	}))
	require.Equal(t, 90*time.Second, *got.TotalTimeout)
	require.Equal(t, time.Duration(0), *got.PerTryTimeout)
	require.Equal(t, 5*time.Second, *got.FirstByteTimeout)
	require.Nil(t, got.IdleTimeout)
	require.Equal(t, 0, *got.RetryCount)
	require.Equal(t, []string{"reset", "5xx"}, got.RetryOn)
	require.Equal(t, []int{429}, got.RetriableStatusCodes)
	require.Equal(t, 10*time.Second, *got.RetryAfterMax)
	require.Nil(t, got.RetryBackOffBase)
}

func TestEnvoyReliabilityHeadersFollowEnvoysPerRequestHeaders(t *testing.T) {
	three := 3
	total, perTry := 90*time.Second, time.Duration(0)
	override := &routing.Reliability{
		TotalTimeout: &total, PerTryTimeout: &perTry, RetryCount: &three, RetriableStatusCodes: []int{429, 503},
	}
	require.Equal(t, map[string]string{
		"x-envoy-upstream-rq-timeout-ms":         "90000",
		"x-envoy-upstream-rq-per-try-timeout-ms": "0",
		"x-envoy-max-retries":                    "3",
		"x-envoy-retriable-status-codes":         "429,503",
	}, headerValues(envoyReliabilityHeaders(override, true)), "a route with retries keeps its own conditions")

	got := headerValues(envoyReliabilityHeaders(override, false))
	require.Equal(t, config.DefaultProviderRetryOn, got["x-envoy-retry-on"],
		"without a route retry policy the count needs conditions to apply to")

	override.RetryOn = []string{"reset", "retriable-status-codes"}
	require.Equal(t, "reset,retriable-status-codes", headerValues(envoyReliabilityHeaders(override, false))["x-envoy-retry-on"])
	require.Empty(t, envoyReliabilityHeaders(&routing.Reliability{IdleTimeout: &total}, false),
		"Envoy has no per-request idle timeout")
}

func TestEnvoyReliabilityHeadersAreTheConfiguredOnes(t *testing.T) {
	one, total := 1, time.Second
	full := &routing.Reliability{
		TotalTimeout: &total, PerTryTimeout: &total, RetryCount: &one,
		RetryOn: []string{"reset", "unavailable"}, RetriableStatusCodes: []int{503},
	}
	names := make([]string, 0, len(config.ReliabilityHeaders))
	for name := range headerValues(envoyReliabilityHeaders(full, true)) {
		names = append(names, name)
	}
	require.ElementsMatch(t, config.ReliabilityHeaders, names,
		"the Envoy rules allow exactly config.ReliabilityHeaders")
}

func TestEnvoyReliabilityHeadersRideTheRouteMutation(t *testing.T) {
	router := &OpenAIRouter{Config: &config.RouterConfig{BackendModels: config.BackendModels{
		ModelConfig: map[string]config.ModelParams{
			"model-a": {Reliability: config.ProviderReliability{RetryCount: intPtr(2)}},
		},
	}}}
	routeTo := func(model string) *ext_proc.HeaderMutation {
		return &ext_proc.HeaderMutation{SetHeaders: []*core.HeaderValueOption{{
			Header: &core.HeaderValue{Key: routing.RouteHeader, RawValue: []byte(model)},
		}}}
	}
	ctx := &RequestContext{VSRSelectedDecision: reliableDecision(config.DecisionReliability{TotalTimeout: "2s", RetryCount: new(int)})}

	buffered := &ext_proc.ProcessingResponse{Response: &ext_proc.ProcessingResponse_RequestBody{
		RequestBody: &ext_proc.BodyResponse{Response: &ext_proc.CommonResponse{HeaderMutation: routeTo("model-a")}},
	}}
	router.addEnvoyReliabilityHeaders(buffered, ctx)
	got := headerValues(buffered.GetRequestBody().GetResponse().GetHeaderMutation().GetSetHeaders())
	require.Equal(t, "2000", got["x-envoy-upstream-rq-timeout-ms"])
	require.Equal(t, "0", got["x-envoy-max-retries"])
	require.NotContains(t, got, "x-envoy-retry-on", "model-a's route has its own retry policy")

	hold := &fullDuplexHeaderHold{routeMutation: routeTo("model-b")}
	ctx.fullDuplexHold = hold
	streamed := &ext_proc.ProcessingResponse{Response: &ext_proc.ProcessingResponse_RequestBody{RequestBody: &ext_proc.BodyResponse{}}}
	router.addEnvoyReliabilityHeaders(streamed, ctx)
	got = headerValues(hold.routeMutation.GetSetHeaders())
	require.Equal(t, "2000", got["x-envoy-upstream-rq-timeout-ms"])
	require.Equal(t, config.DefaultProviderRetryOn, got["x-envoy-retry-on"],
		"model-b sets no retry count, so an Envoy the CLI did not configure has no route retry policy for the decision's")
	require.Nil(t, streamed.GetRequestBody().GetResponse(), "Envoy ignores header mutations on full-duplex body replies")

	ctx.fullDuplexHold = nil
	immediate := &ext_proc.ProcessingResponse{Response: &ext_proc.ProcessingResponse_ImmediateResponse{
		ImmediateResponse: &ext_proc.ImmediateResponse{},
	}}
	router.addEnvoyReliabilityHeaders(immediate, ctx)
	require.Nil(t, immediate.GetImmediateResponse().GetHeaders(), "an immediate answer never goes upstream")

	plain := &ext_proc.ProcessingResponse{Response: &ext_proc.ProcessingResponse_RequestBody{RequestBody: &ext_proc.BodyResponse{}}}
	router.addEnvoyReliabilityHeaders(plain, &RequestContext{VSRSelectedDecision: &config.Decision{Name: "plain"}})
	require.Nil(t, plain.GetRequestBody().GetResponse(), "a decision without reliability changes nothing")
}

func TestRoutingSessionReportsTheDecisionsReliability(t *testing.T) {
	session := &routingSession{ctx: &RequestContext{VSRSelectedDecision: reliableDecision(config.DecisionReliability{TotalTimeout: "2s"})}}
	got := session.Reliability()
	require.NotNil(t, got)
	require.Equal(t, 2*time.Second, *got.TotalTimeout)
	require.Nil(t, (&routingSession{ctx: &RequestContext{}}).Reliability())
}

// A model that names retry conditions without retries has no route retry
// policy, so the decision's count carries the model's conditions, as the
// native merge applies them.
func TestEnvoyReliabilityHeadersCarryAZeroRetryModelsConditions(t *testing.T) {
	router := &OpenAIRouter{Config: &config.RouterConfig{BackendModels: config.BackendModels{
		ModelConfig: map[string]config.ModelParams{
			"limited": {Reliability: config.ProviderReliability{
				RetryCount: intPtr(0), RetryOn: "retriable-status-codes", RetriableStatusCodes: []int{429},
			}},
		},
	}}}
	ctx := &RequestContext{VSRSelectedDecision: reliableDecision(config.DecisionReliability{RetryCount: intPtr(1)})}
	response := &ext_proc.ProcessingResponse{Response: &ext_proc.ProcessingResponse_RequestBody{
		RequestBody: &ext_proc.BodyResponse{Response: &ext_proc.CommonResponse{HeaderMutation: &ext_proc.HeaderMutation{
			SetHeaders: []*core.HeaderValueOption{{Header: &core.HeaderValue{Key: routing.RouteHeader, RawValue: []byte("limited")}}},
		}}},
	}}
	router.addEnvoyReliabilityHeaders(response, ctx)
	got := headerValues(response.GetRequestBody().GetResponse().GetHeaderMutation().GetSetHeaders())
	require.Equal(t, "1", got["x-envoy-max-retries"])
	require.Equal(t, "retriable-status-codes", got["x-envoy-retry-on"])
	require.Equal(t, "429", got["x-envoy-retriable-status-codes"])
}

func TestWithModelRetryConditionsAddsToTheDecisionsOwn(t *testing.T) {
	model := config.ProviderReliability{RetryCount: intPtr(0), RetryOn: "retriable-status-codes", RetriableStatusCodes: []int{429}}
	got := withModelRetryConditions(&routing.Reliability{RetryOn: []string{"reset", "retriable-status-codes"}, RetriableStatusCodes: []int{503}}, model)
	require.Equal(t, []string{"retriable-status-codes", "reset"}, got.RetryOn)
	require.Equal(t, []int{429, 503}, got.RetriableStatusCodes)

	total := time.Second
	timeoutOnly := &routing.Reliability{TotalTimeout: &total}
	require.Same(t, timeoutOnly, withModelRetryConditions(timeoutOnly, model), "an override that starts no retries is sent as is")

	codesOnly := withModelRetryConditions(&routing.Reliability{RetryCount: intPtr(1)}, config.ProviderReliability{RetryCount: intPtr(0), RetriableStatusCodes: []int{429}})
	require.Equal(t, []string{"connect-failure", "refused-stream"}, codesOnly.RetryOn,
		"status codes alone keep the default conditions, as the native merge does")
	require.Equal(t, []int{429}, codesOnly.RetriableStatusCodes)

	count := &routing.Reliability{RetryCount: intPtr(1)}
	require.Same(t, count, withModelRetryConditions(count, config.ProviderReliability{RetriableStatusCodes: []int{429}}),
		"a model with the default retries is left to its route, as before")
}

// Envoy reads gRPC retry conditions from x-envoy-retry-grpc-on only, so a
// zero-retry model's gRPC condition goes there, and the decision's count on a
// route without a retry policy keeps the default HTTP conditions.
func TestEnvoyReliabilityHeadersSendGRPCConditionsApart(t *testing.T) {
	router := &OpenAIRouter{Config: &config.RouterConfig{BackendModels: config.BackendModels{
		ModelConfig: map[string]config.ModelParams{
			"grpc": {Reliability: config.ProviderReliability{RetryCount: intPtr(0), RetryOn: "unavailable"}},
		},
	}}}
	ctx := &RequestContext{VSRSelectedDecision: reliableDecision(config.DecisionReliability{RetryCount: intPtr(1)})}
	response := &ext_proc.ProcessingResponse{Response: &ext_proc.ProcessingResponse_RequestBody{
		RequestBody: &ext_proc.BodyResponse{Response: &ext_proc.CommonResponse{HeaderMutation: &ext_proc.HeaderMutation{
			SetHeaders: []*core.HeaderValueOption{{Header: &core.HeaderValue{Key: routing.RouteHeader, RawValue: []byte("grpc")}}},
		}}},
	}}
	router.addEnvoyReliabilityHeaders(response, ctx)
	got := headerValues(response.GetRequestBody().GetResponse().GetHeaderMutation().GetSetHeaders())
	require.Equal(t, "1", got["x-envoy-max-retries"])
	require.Equal(t, "connect-failure,refused-stream", got["x-envoy-retry-on"])
	require.Equal(t, "unavailable", got["x-envoy-retry-grpc-on"])

	mixed := headerValues(envoyReliabilityHeaders(&routing.Reliability{RetryOn: []string{"reset", "cancelled"}}, true))
	require.Equal(t, "reset", mixed["x-envoy-retry-on"])
	require.Equal(t, "cancelled", mixed["x-envoy-retry-grpc-on"])
}
