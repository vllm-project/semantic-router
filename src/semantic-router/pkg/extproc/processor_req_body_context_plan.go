package extproc

import (
	"context"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/contextcompression"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func captureOriginalContextHistory(ctx *RequestContext) {
	if ctx.OriginalContextHistory == nil {
		ctx.OriginalContextHistory = contextcompression.CaptureHistory(ctx.SemanticRequest)
	}
}

func contextRequestIR(ctx *RequestContext, request *llmprotocol.Request) *contextcompression.RequestIR {
	if ctx.ContextRequestIR == nil {
		ctx.ContextRequestIR = contextcompression.ParseSemanticRequest(request, contextcompression.Provenance{
			RAGToolCallIDs:    ctx.RAGToolCallIDs,
			MemoryToolCallIDs: ctx.MemoryToolCallIDs,
			OriginalHistory:   ctx.OriginalContextHistory,
			ProtectedMessages: ctx.ProtectedContextMessages,
		})
	}
	return ctx.ContextRequestIR
}

// applyContextTransformationPlan runs after RAG and Memory enrichment. Child
// policies register history steps in canonical order (optional #3343 reset,
// then #3344 complete-turn selection); compression is always last and
// continues to use the existing plugin configuration.
func (r *OpenAIRouter) applyContextTransformationPlan(ctx *RequestContext, request *llmprotocol.Request) error {
	ir := contextRequestIR(ctx, request)
	callContext := ctx.TraceContext
	if callContext == nil {
		callContext = context.Background()
	}
	action, selectStep := r.prepareTurnSelectionStep(callContext, ctx, request)
	steps := orderedHistorySteps(ctx.ContextHistorySteps, selectStep)
	started := time.Now()
	applyErr := ir.ApplySteps(callContext, steps)
	if action != nil {
		applyErr = r.reconcileTurnSelectionOutcome(ctx, request, ir, action, applyErr, time.Since(started))
	}
	if applyErr != nil {
		return applyErr
	}
	if err := r.applySemanticContextCompression(ctx, request); err != nil {
		return err
	}
	return ir.SkipCompression(callContext)
}
