package extproc

import (
	"regexp"
	"slices"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routinginput"
)

// An agent opens an image with a tool of its own, and sends it again with every
// later request. Where it knows that its model reads no images, it puts a line of
// text in the image's place. Behind the Router it can't know that, and a session
// whose requests are refused for an image is over: nobody can take it out of the
// agent's history. So the Router does what the agent would.

// projectUnreadableImages sends model a line of text in place of each image when
// neither it nor another model the request can go to reads images. An image that
// the user sends just now stays, and the request is refused for it: that the user
// can act on.
func (r *OpenAIRouter) projectUnreadableImages(
	ctx *RequestContext,
	request llmprotocol.Request,
	model string,
	target llmprotocol.WireFormat,
) (llmprotocol.Request, llmprotocol.Diagnostics) {
	if ctx == nil || r.readsImages(model) || r.goesToImageReader(ctx) || userSendsImage(request.Messages, ctx.turnAuthors()) {
		return request, nil
	}
	return llmprotocol.ProjectUnreadableImages(request, target)
}

// readsImages reports a model that takes image input, as far as its declared
// capabilities say.
func (r *OpenAIRouter) readsImages(model string) bool {
	declared, annotated := r.declaredModelCapabilities(model)
	return !annotated || declared.Supports(llmprotocol.CapabilityImageInput)
}

// goesToImageReader reports whether the request can still go to a model that reads
// images: until one is chosen, any of its decision's. A model that the client names
// itself has no other beside it.
func (r *OpenAIRouter) goesToImageReader(ctx *RequestContext) bool {
	return ctx.VSRSelectedDecision != nil && ctx.VSRSelectedCandidate == nil &&
		slices.ContainsFunc(ctx.VSRSelectedDecision.ModelRefs, func(ref config.ModelRef) bool { return r.readsImages(ref.Model) })
}

// goOnWithoutImages adds the candidates that read no images to those of the
// fallback, once all that do have failed, and reports whether there are any. A
// selector's own limits have not been applied to them, so with those there are none.
func (ctx *RequestContext) goOnWithoutImages() bool {
	if len(ctx.withoutImages) == 0 || ctx.VSRPolicyEligibleModelRefs != nil {
		return false
	}
	ctx.VSREligibleModelRefs = append(cloneModelRefs(ctx.VSREligibleModelRefs), ctx.withoutImages...)
	ctx.withoutImages = nil
	return true
}

// servesIfChosen reports whether ref can take the request once it is to go there:
// without its images, where ref reads none.
func (r *OpenAIRouter) servesIfChosen(ctx *RequestContext, request *llmprotocol.Request, ref config.ModelRef) bool {
	view := *ctx
	view.VSRSelectedCandidate = &ref
	return r.candidateCapabilityMismatch(&view, ref, request, ctx.VSRSelectedDecision, r.candidateRequirements(ctx),
		ctx.AutomaticCandidateDemands, contextReservesCounted(ctx)) == nil
}

// hasOtherCandidates reports whether a fallback has a candidate beside the model
// the request went to.
func (ctx *RequestContext) hasOtherCandidates() bool {
	return len(ctx.VSREligibleModelRefs) > 1 || len(ctx.withoutImages) > 0 && ctx.VSRPolicyEligibleModelRefs == nil
}

// userSendsImage reports whether the user's newest message has an image, and the
// request ends with that message. An image that came with tool results is a step of
// the agent's loop, which must not end for it, and one further back has been
// refused or answered before, as has one before the summary of a compaction.
func userSendsImage(messages []llmprotocol.Message, authors turnAuthors) bool {
	for index := len(messages) - 1; index >= 0; index-- {
		message := messages[index]
		switch {
		case isInstructionRole(message.Role):
		case message.Role != llmprotocol.RoleUser || message.WithToolResults,
			messageWriter(message, authors) == routinginput.Summary:
			return false
		case userMessageTurnKind(message, authors) == headers.TurnKindInstruction:
			return bringsImage(message.Content, authors)
		}
	}
	return false
}

// claudeCodeImageNote opens what Claude Code writes behind an image of the user's:
// where it is from and how large it was.
var claudeCodeImageNote = regexp.MustCompile(`^\s*\[Image(?: source)?: `)

// bringsImage reports whether the contents of a user message have an image that is
// as new as the message. Claude Code joins a message that was refused with the next
// one, so words of the user's behind an image there are of a later message. It
// writes them before the images of their own message. This was checked with Claude
// Code 2.1.358.
func bringsImage(contents []llmprotocol.Content, authors turnAuthors) bool {
	brings := false
	for _, content := range contents {
		switch {
		case content.Kind == llmprotocol.ContentImage:
			brings = true
		case authors.harness == store.HarnessClaudeCode && content.Kind == llmprotocol.ContentText &&
			!claudeCodeImageNote.MatchString(content.Text) && harnessTextKind(content.Text, authors) == headers.TurnKindInstruction:
			brings = false
		}
	}
	return brings
}
