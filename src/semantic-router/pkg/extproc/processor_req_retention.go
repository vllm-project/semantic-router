package extproc

import (
	"context"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"strings"

	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/retention"
)

// RetentionTarget identifies an admitted destination, including the resolved
// address so a rollout to a different backend cannot inherit a previous pin.
type RetentionTarget struct {
	Endpoint string
	Address  string
	Model    string
}

// dispatchRetention runs once per committed attempt, after request projection,
// admission and fallback snapshots. It must never influence model selection.
func (r *OpenAIRouter) dispatchRetention(callCtx context.Context, ctx *RequestContext, d *providerDispatch, body []byte) []byte {
	if len(r.RetentionAdapters) == 0 || ctx.Retention == nil {
		return body
	}
	target := RetentionTarget{Endpoint: d.backendName, Address: d.backendAddress, Model: d.effectiveBackendModel()}
	var binding retention.Binding
	if target.Endpoint != "" && target.Address != "" && target.Model != "" &&
		d.targetFormat == llmprotocol.OpenAIChatV1 && !ctx.LooperRequest && ctx.structuredOutputPass == nil {
		binding = r.RetentionAdapters[target]
	}
	var session string
	if binding.Adapter != nil {
		session = retentionSession(ctx, target)
	}
	result, outcome := binding.Dispatch(callCtx, ctx.Retention, session, body)
	ctx.RetentionOutcome = &outcome
	logging.ComponentEvent("extproc", "retention_dispatch", map[string]any{
		"request_id": ctx.RequestID, "vsr.retention.status": string(outcome.Status), "vsr.retention.reason": outcome.Reason,
	})
	trace.SpanFromContext(callCtx).SetAttributes(
		attribute.String("vsr.retention.status", string(outcome.Status)),
		attribute.String("vsr.retention.reason", outcome.Reason),
	)
	return result
}

// Session IDs are unauthenticated on the upstream wire. Only a trusted
// principal plus an explicit session may establish a scoped hint identity.
func retentionSession(ctx *RequestContext, target RetentionTarget) string {
	secret := strings.TrimSpace(os.Getenv("USER_SCOPE_NAMESPACE_SECRET"))
	if secret == "" || strings.TrimSpace(ctx.AuthenticatedPrincipal) == "" || strings.TrimSpace(ctx.SessionID) == "" ||
		!isTrustedStickySessionProvenance(ctx.SessionProvenance) {
		return ""
	}
	mac := hmac.New(sha256.New, []byte(secret))
	// An array keeps boundaries unambiguous even for IDs containing delimiters.
	_ = json.NewEncoder(mac).Encode([]string{"vsr/retention/v1", ctx.AuthenticatedPrincipal, ctx.SessionID, string(ctx.Routing.RecipeName()), target.Endpoint, target.Address, target.Model})
	return hex.EncodeToString(mac.Sum(nil))
}
