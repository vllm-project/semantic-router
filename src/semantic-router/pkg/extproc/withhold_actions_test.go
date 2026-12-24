package extproc

import (
	"fmt"
	"strings"
	"testing"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// The three things an operator can do with a credential an agent's tool
// returned (#5539), each run through the request phases as a harness sends
// it: a Messages conversation inside a tool loop whose history carries the
// thinking an Anthropic backend signed.

const credentialToolLoopSignature = "EqQBCkYIBxgCKkBexample"

// credentialToolLoopTurn is the turn after a tool returned text: the tool
// result holds result, and the assistant message before it holds signed
// thinking and the tool call.
const credentialToolLoopTurn = `{"model":"vllm-sr/auto","max_tokens":64,"messages":[
	{"role":"user","content":"read the config"},
	{"role":"assistant","content":[{"type":"thinking","thinking":"I should read the file","signature":"` + credentialToolLoopSignature + `"},{"type":"tool_use","id":"toolu_1","name":"read_file","input":{"path":".env"}}]},
	{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":%q}]}]}`

const credentialFirstTurn = `{"model":"vllm-sr/auto","max_tokens":64,"messages":[{"role":"user","content":"read the config"}]}`

// credentialActionsRouter is a recipe with a cloud model that speaks Messages
// and a self-hosted model that speaks Chat, protection on, the credential
// rule, and the given recipe plugins and decisions before the catch-all.
func credentialActionsRouter(t *testing.T, recipePlugins, decisions, lossy string) *OpenAIRouter {
	t.Helper()
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
	cfg, err := config.ParseYAMLBytes([]byte(fmt.Sprintf(`
version: v0.5
providers:
  defaults:
    model: cloud
  models:
    - name: cloud
      provider_model_id: cloud
      api_format: anthropic
      backend_refs: [{name: cloud, provider: anthropic, endpoint: "https://api.example.com/v1"}]
    - name: self-hosted
      provider_model_id: self-hosted
      api_format: openai
      backend_refs: [{name: self-hosted, provider: openai, endpoint: "https://llm.example.internal/v1"}]
recipes:
  - name: default
%s    signals:
      keywords:
        - name: credentials
          operator: OR
          method: regex
          case_sensitive: true
          keywords: ['\bAKIA[0-9A-Z]{16}\b']
          input: {tool_results: true, request: false}
    decisions:
%s      - name: general
        priority: 10
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: cloud}]
global:
  router:
    allow_lossy_translation: %s
    learning:
      enabled: true
      adaptation: {enabled: false}
      protection:
        enabled: true
        scope: conversation
        identity:
          headers: {session: x-session-id, conversation: x-conversation-id}
`, recipePlugins, decisions, lossy)))
	require.NoError(t, err)
	router, err := buildOpenAIRouterFromConfig(cfg)
	require.NoError(t, err)
	t.Cleanup(func() { _ = router.Close() })
	router.CredentialResolver = newTestCredentialResolver(cfg)
	return router
}

// sendCredentialTurn runs one turn of the session through the request phases
// and returns the request-body reply.
func sendCredentialTurn(t *testing.T, router *OpenAIRouter, body string) (*ext_proc.ProcessingResponse, *RequestContext) {
	t.Helper()
	ctx := &RequestContext{Headers: map[string]string{}}
	requestHeaders := newRequestHeaders("POST", "/v1/messages")
	requestHeaders.RequestHeaders.Headers.Headers = append(requestHeaders.RequestHeaders.Headers.Headers,
		&core.HeaderValue{Key: "x-session-id", Value: "credential-session"},
		&core.HeaderValue{Key: "x-conversation-id", Value: "credential-conversation"},
	)
	require.NoError(t, router.processRequestHeaders(NewMockStream(nil), requestHeaders, ctx))
	stream := NewMockStream(nil)
	require.NoError(t, router.processRequestBody(stream, &ext_proc.ProcessingRequest_RequestBody{
		RequestBody: &ext_proc.HttpBody{Body: []byte(body), EndOfStream: true},
	}, ctx))
	require.Len(t, stream.Responses, 1)
	return stream.Responses[0], ctx
}

// credentialTurnDispatch is what the turn sent to its backend.
func credentialTurnDispatch(t *testing.T, reply *ext_proc.ProcessingResponse) string {
	t.Helper()
	require.Nil(t, reply.GetImmediateResponse(), "the turn was answered instead of dispatched: %s", reply.GetImmediateResponse().GetBody())
	body := reply.GetRequestBody().GetResponse().GetBodyMutation().GetBody()
	require.NotEmpty(t, body, "the turn was forwarded as the client sent it")
	return string(body)
}

const withholdCredentialsPlugin = `    plugins:
      - type: withhold
        configuration:
          enabled: true
          rules: [{type: keyword, name: credentials}]
          notice: "This tool result was withheld. Tell the user."
`

// Withhold, the default: the run stays on its model, which receives the
// notice in place of the tool result on every turn, with the signed thinking
// and the tool call as the client sent them.
func TestCredentialInAToolResultIsWithheldFromTheModel(t *testing.T) {
	router := credentialActionsRouter(t, withholdCredentialsPlugin, "", "[]")
	first, _ := sendCredentialTurn(t, router, credentialFirstTurn)
	require.Nil(t, first.GetImmediateResponse())

	turn := fmt.Sprintf(credentialToolLoopTurn, "# .env\n"+withholdSecret+"\n")
	var sent []string
	for range 2 {
		reply, ctx := sendCredentialTurn(t, router, turn)
		body := credentialTurnDispatch(t, reply)
		require.Equal(t, "cloud", ctx.VSRSelectedModel)
		require.NotContains(t, body, "AKIAIOSFODNN7EXAMPLE")
		results := dispatchedToolResults(t, llmprotocol.AnthropicMessagesV1, []byte(body))
		require.Len(t, results, 1)
		require.Equal(t, "toolu_1", results[0].CallID)
		require.Equal(t, withholdNotice, joinedToolResultText(results[0]))
		require.Contains(t, body, credentialToolLoopSignature, "the assistant message changed")
		require.Contains(t, body, `"read_file"`)
		require.Equal(t, headers.WarningWithheld, responseWarnings(ctx))
		diagnostics := buildReplayRouteDiagnostics(ctx, "vllm-sr/auto", "cloud", "general", 0, 10)
		require.Equal(t, 1, diagnostics.ToolResultsWithheld)
		require.Equal(t, []string{"credentials"}, diagnostics.WithheldRules)
		sent = append(sent, body)
	}
	require.Equal(t, sent[0], sent[1], "two turns of one history reached the backend differently")

	clean, ctx := sendCredentialTurn(t, router, fmt.Sprintf(credentialToolLoopTurn, "PORT=8080"))
	require.Nil(t, clean.GetImmediateResponse())
	require.Empty(t, ctx.WithheldToolResults)
	require.Empty(t, responseWarnings(ctx))
}

// The stages between the decision and the dispatch, the response cache,
// context compression and Replay among them, read the request the decision
// left: by then it already holds the notice, not the tool result.
func TestCredentialIsWithheldBeforeTheStagesThatReadToolResults(t *testing.T) {
	router := credentialActionsRouter(t, withholdCredentialsPlugin, "", "[]")
	ctx := &RequestContext{
		RequestID: "withhold-before-routing", RequestModel: "vllm-sr/auto", Headers: map[string]string{},
		TraceContext: t.Context(), SourceFormat: llmprotocol.AnthropicMessagesV1,
	}
	request, immediate := router.prepareProtocolRequest([]byte(fmt.Sprintf(credentialToolLoopTurn, withholdSecret)), ctx)
	require.Nil(t, immediate)
	_, response := router.runRequestPreRoutingStages("vllm-sr/auto", request, extractSemanticRequestSignals(request), ctx)
	require.Nil(t, response)
	require.Equal(t, withholdNotice, joinedToolResultText(extractedToolResult(t, ctx.SemanticRequest)))
	require.Equal(t, []string{"toolu_1"}, ctx.WithheldToolResults)
}

const credentialRouteDecision = `      - name: credential-route
        priority: 100
        rules: {type: keyword, name: credentials}
        adaptations: {mode: bypass}
        modelRefs: [{model: self-hosted}]
        plugins:
          - type: withhold
            configuration: {enabled: false}
`

// Route, opt-in: a bypass decision moves the run to the model the operator
// hosts even though the run is inside a tool loop that protection would hold
// on the cloud model. The signed thinking the cloud model wrote is context
// the self-hosted model cannot accept: the turn is refused until the operator
// lists reasoning.signature as an accepted loss, and then the thinking text
// travels without its signature.
func TestCredentialInAToolResultRoutesToASelfHostedModelInsideAToolLoop(t *testing.T) {
	turn := fmt.Sprintf(credentialToolLoopTurn, withholdSecret)
	lossy := "[" + llmprotocol.LossyFieldReasoningSignature + "]"

	t.Run("bypass switches the model", func(t *testing.T) {
		router := credentialActionsRouter(t, withholdCredentialsPlugin, credentialRouteDecision, lossy)
		first, firstCtx := sendCredentialTurn(t, router, credentialFirstTurn)
		require.Nil(t, first.GetImmediateResponse())
		require.Equal(t, "cloud", firstCtx.VSRSelectedModel)

		reply, ctx := sendCredentialTurn(t, router, turn)
		body := credentialTurnDispatch(t, reply)
		require.Equal(t, "credential-route", ctx.VSRSelectedDecisionName)
		require.Equal(t, "self-hosted", ctx.VSRSelectedModel)
		// The decision turns the recipe's withhold off: the model the
		// operator hosts is the one allowed to read the tool result.
		require.Contains(t, body, "AKIAIOSFODNN7EXAMPLE")
		require.Empty(t, ctx.WithheldToolResults)
		require.Contains(t, body, "I should read the file")
		require.NotContains(t, body, credentialToolLoopSignature)

		// The next turn of the tool loop stays on the model the bypass chose.
		next, nextCtx := sendCredentialTurn(t, router, turn)
		require.Nil(t, next.GetImmediateResponse())
		require.Equal(t, "self-hosted", nextCtx.VSRSelectedModel)
	})

	t.Run("signed thinking is refused without the opt-in", func(t *testing.T) {
		router := credentialActionsRouter(t, withholdCredentialsPlugin, credentialRouteDecision, "[]")
		first, _ := sendCredentialTurn(t, router, credentialFirstTurn)
		require.Nil(t, first.GetImmediateResponse())

		reply, _ := sendCredentialTurn(t, router, turn)
		immediate := reply.GetImmediateResponse()
		require.NotNil(t, immediate, "the turn was dispatched")
		require.EqualValues(t, 400, immediate.GetStatus().GetCode())
		require.Contains(t, string(immediate.GetBody()), "the selected model cannot accept signed thinking")
		require.NotContains(t, string(immediate.GetBody()), "AKIAIOSFODNN7EXAMPLE")
	})
}

const credentialBlockDecision = `      - name: credential-block
        priority: 100
        rules: {type: keyword, name: credentials}
        plugins:
          - type: fast_response
            configuration:
              message: "A credential is in this conversation. Rewind past the command that printed it, or start a new session."
`

// Block, opt-in: the turn is answered with the operator's message and no
// model is called, on every turn whose history still holds the credential.
func TestCredentialInAToolResultBlocksTheTurn(t *testing.T) {
	router := credentialActionsRouter(t, "", credentialBlockDecision, "[]")
	for range 2 {
		reply, ctx := sendCredentialTurn(t, router, fmt.Sprintf(credentialToolLoopTurn, withholdSecret))
		immediate := reply.GetImmediateResponse()
		require.NotNil(t, immediate, "the turn was dispatched")
		require.EqualValues(t, 200, immediate.GetStatus().GetCode())
		require.Contains(t, string(immediate.GetBody()), "Rewind past the command that printed it")
		require.NotContains(t, string(immediate.GetBody()), "AKIAIOSFODNN7EXAMPLE")
		require.Equal(t, "credential-block", ctx.VSRSelectedDecisionName)
		path := ""
		for _, header := range immediate.GetHeaders().GetSetHeaders() {
			if strings.EqualFold(header.GetHeader().GetKey(), headers.VSRResponsePath) {
				path = string(header.GetHeader().GetRawValue()) + header.GetHeader().GetValue()
			}
		}
		require.Equal(t, headers.ResponsePathFastResponse, path)
	}
	reply, _ := sendCredentialTurn(t, router, fmt.Sprintf(credentialToolLoopTurn, "PORT=8080"))
	require.Nil(t, reply.GetImmediateResponse(), "a turn without the credential was blocked")
}
