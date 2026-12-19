package extproc

import (
	"context"
	"fmt"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
)

// ToolReplayCodec reuses the ingress field allowlist and request limits.
func (r *OpenAIRouter) ToolReplayCodec() (*protocolcodec.Engine, error) {
	return r.protocolEngine(nil)
}

// ReplayToolTurn evaluates and commits one assumed dispatch, without dispatching
// to a backend. Use only in an isolated offline process with a distinct session
// per policy and source stream. It advances the router's real session memory.
// Diagnostics are nil for policies without a tool window.
func (r *OpenAIRouter) ReplayToolTurn(public, session, id string, req *llmprotocol.Request) (string, string, *routerreplay.ToolWindowDiagnostics, error) {
	return r.ReplayToolTurnWithClass(public, session, id, req, "")
}

// ReplayToolTurnWithClass restores only the normalized value of the configured
// request-class header. Never forward an arbitrary set of replay headers.
func (r *OpenAIRouter) ReplayToolTurnWithClass(public, session, id string, req *llmprotocol.Request, class string) (string, string, *routerreplay.ToolWindowDiagnostics, error) {
	if req == nil || public == "" || req.Model != public || session == "" || id == "" {
		return "", "", nil, fmt.Errorf("missing or inconsistent replay identity")
	}
	ctx := &RequestContext{
		RequestID: id, SessionID: session, SessionProvenance: SessionProvenanceHeader,
		TraceContext: context.Background(), Headers: map[string]string{}, SemanticRequest: req,
	}
	if class != "" {
		name := r.Config.RoutingInput.RequestClassHeader
		if name == "" || config.AgentRequestClass(class) != class {
			return "", "", nil, fmt.Errorf("invalid replay request class")
		}
		ctx.Headers[name] = class
	}
	history := signalConversationHistoryFromRequest(req, extractSemanticRequestSignalsWith(req, nil))
	decision, _, _, model, err := r.performDecisionEvaluation(public, history, ctx)
	if err != nil {
		return "", "", nil, err
	}
	if err := commitAgenticSessionDecision(ctx); err != nil {
		return "", "", nil, err
	}
	if p := ctx.committedSessionDecision; p == nil || p.SelectedModel != model || model == "" {
		return "", "", nil, fmt.Errorf("missing or inconsistent replay dispatch")
	}
	return decision, model, replayToolWindow(ctx), nil
}
