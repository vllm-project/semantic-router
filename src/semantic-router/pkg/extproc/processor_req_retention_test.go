package extproc

import (
	"context"
	"net/http"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/retention"
)

type retentionHintStub struct{}

func (retentionHintStub) Capability() retention.Capability {
	return retention.Capability{Backend: "fake", Version: "v1", Features: []retention.Feature{retention.FeaturePreferPrefixRetention}}
}

func (a retentionHintStub) Translate(_ retention.Directive) retention.Translation {
	return retention.Translation{Capability: a.Capability(), Status: retention.StatusTranslated, Actions: []retention.Action{{Feature: retention.FeaturePreferPrefixRetention, Value: "true"}}}
}

func (retentionHintStub) Encode(_ []byte, session string, _ retention.Translation) ([]byte, error) {
	return []byte(session), nil
}

func TestRetentionDispatchScopeAndRetry(t *testing.T) {
	t.Setenv("USER_SCOPE_NAMESPACE_SECRET", "test-only")
	ctx := routingTestContext(llmprotocol.OpenAIChatV1, testNeutralRequest("worker", "private text"))
	ctx.SessionID, ctx.SessionProvenance, ctx.AuthenticatedPrincipal = "s", SessionProvenanceHeader, "alice"
	applyDecisionRetention(&config.Decision{Retention: &config.DecisionRetention{PreferPrefixRetention: retBool(true)}}, ctx)
	target := RetentionTarget{Endpoint: "one", Address: "host:8000", Model: "worker"}
	r := &OpenAIRouter{RetentionAdapters: map[RetentionTarget]retention.Binding{target: {Backend: "fake", Version: "v1", Adapter: retentionHintStub{}}}}
	d := &providerDispatch{backendName: target.Endpoint, backendAddress: target.Address, backendModel: target.Model, targetFormat: llmprotocol.OpenAIChatV1}
	send := func() string { return string(r.dispatchRetention(t.Context(), ctx, d, []byte("original"))) }
	first := send()
	require.Equal(t, retention.StatusTranslated, ctx.RetentionOutcome.Status)
	require.Nil(t, ctx.RetentionOutcome.Acknowledged)
	require.Equal(t, first, send())
	ctx.AuthenticatedPrincipal = "bob"
	require.NotEqual(t, first, send())
	ctx.SessionProvenance = SessionProvenanceMessageHash
	require.Equal(t, "original", send())
	require.Equal(t, retention.StatusUnsupported, ctx.RetentionOutcome.Status)
	ctx.SessionProvenance = SessionProvenanceHeader
	d.backendModel = "other"
	require.Equal(t, "original", send())
	require.Nil(t, ctx.RetentionOutcome.Translated)
	d.backendModel = target.Model
	d.backendAddress = "unverified:8000"
	require.Equal(t, "original", send())
	d.backendAddress = target.Address
	d.targetFormat = llmprotocol.AnthropicMessagesV1
	require.Equal(t, "original", send())
	applyDecisionRetention(nil, ctx)
	require.Nil(t, ctx.RetentionOutcome)
}

func TestRetentionRestoreAfterNativeFallback(t *testing.T) {
	primary := &retention.Outcome{Status: retention.StatusUnsupported}
	ctx := &RequestContext{RetentionOutcome: &retention.Outcome{Status: retention.StatusTranslated}}
	f := sessionFallback{session: &routingSession{ctx: ctx}, primary: &dispatchState{retention: primary}}
	f.restore()
	require.Same(t, primary, ctx.RetentionOutcome)
}

func TestRetentionRestoreAfterFailedFallbackDispatch(t *testing.T) {
	router, _ := setupFallbackTestRouter(t, fallback.DefaultEnabledPolicy())
	ctx := testFallbackRequestContext("model-primary", []string{"model-primary", "model-fallback-1"})
	ctx.UpstreamStatusCode = http.StatusServiceUnavailable
	ctx.Retention = &config.DecisionRetention{PreferPrefixRetention: retBool(true)}
	primary := &retention.Outcome{Status: retention.StatusTranslated}
	ctx.RetentionOutcome = primary
	router.RetentionAdapters = map[RetentionTarget]retention.Binding{
		{Endpoint: "backend-primary", Address: "127.0.0.1:8001", Model: "model-primary"}: {
			Backend: "fake", Version: "v1", Adapter: retentionHintStub{},
		},
	}

	var candidate *retention.Outcome
	router.fallbackCaller = func(context.Context, string, []byte, map[string]string) ([]byte, int, error) {
		candidate = ctx.RetentionOutcome
		return nil, http.StatusServiceUnavailable, nil
	}
	router.handleUpstreamTransportError([]byte("upstream 503"), ctx)

	require.NotNil(t, candidate)
	require.Equal(t, retention.StatusUnsupported, candidate.Status)
	require.Equal(t, "no_retention_adapter", candidate.Reason)
	require.Same(t, primary, ctx.RetentionOutcome)
}
