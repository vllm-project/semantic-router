package extproc

import (
	"os"
	"strconv"
	"strings"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/tidwall/sjson"
)

// selectOnlyEnabled enables "model selection only" mode for external gateways
// (e.g. Higress). The gateway owns caller credentials, upstream backends, the
// wire :path and ALL protocol translation (request and response, streaming and
// non-streaming). In this mode the router still evaluates recipe signals and
// picks a target model from the entrypoint decision, but never translates the
// request body across wire formats, never rewrites :path, and never sets a
// response-body ModeOverride.
func selectOnlyEnabled() bool {
	v := strings.ToLower(strings.TrimSpace(os.Getenv("VLLM_SR_SELECT_ONLY")))
	return v == "1" || v == "true" || v == "yes"
}

// handleSelectOnlyEntrypoint applies a recipe's chosen target model to the
// caller's original wire-format JSON bytes without running provider dispatch
// preparation (no protocol translation, reasoning rewrite, credential injection
// or :path rewrite). Every non-model field of the original body is preserved.
func (r *OpenAIRouter) handleSelectOnlyEntrypoint(selectedModel, originalModel, decisionName string, ctx *RequestContext) (*ext_proc.ProcessingResponse, error) {
	target := strings.TrimSpace(selectedModel)
	if target == "" {
		target = originalModel
	}
	raw := ctx.rawRequestBody
	newBody, err := sjson.SetBytes(raw, "model", target)
	if err != nil {
		return nil, err
	}
	ctx.VSRSelectedModel = target
	ctx.VSRSelectedDecisionName = decisionName
	ctx.TargetFormat = ctx.SourceFormat
	r.recordRoutingLatency(ctx)
	return &ext_proc.ProcessingResponse{
		Response: &ext_proc.ProcessingResponse_RequestBody{
			RequestBody: &ext_proc.BodyResponse{
				Response: &ext_proc.CommonResponse{
					Status: ext_proc.CommonResponse_CONTINUE,
					HeaderMutation: &ext_proc.HeaderMutation{
						SetHeaders: []*core.HeaderValueOption{
							overwriteRequestHeader("content-length", strconv.Itoa(len(newBody))),
						},
					},
					BodyMutation: &ext_proc.BodyMutation{
						Mutation: &ext_proc.BodyMutation_Body{Body: newBody},
					},
				},
			},
		},
	}, nil
}
