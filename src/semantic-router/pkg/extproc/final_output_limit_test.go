package extproc

import (
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestFinalAdmissionFitsExplicitOutputToProviderWindow(t *testing.T) {
	prompt := strings.Repeat(" a", 1800)
	for _, tc := range []struct {
		name   string
		format llmprotocol.WireFormat
		fields string
	}{
		{"chat", llmprotocol.OpenAIChatV1, `"max_tokens":1024`},
		{"completion", llmprotocol.OpenAIChatV1, `"max_completion_tokens":1024`},
		{"both chat aliases", llmprotocol.OpenAIChatV1, `"max_tokens":1024,"max_completion_tokens":1024`},
		{"responses", llmprotocol.OpenAIResponsesV1, `"max_output_tokens":1024`},
		{"messages", llmprotocol.AnthropicMessagesV1, `"max_tokens":1024`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r, ctx := overflowFixture(t, prompt)
			ctx.VSRSelectedDecision.Plugins = nil
			ctx.SemanticRequest.Sampling.MaxOutputTokens = llmprotocol.Int64(1024)
			model := ctx.VSRSelectedDecision.ModelRefs[0].Model
			params := r.Config.ModelConfig[model]
			params.ContextWindowSize = 2600
			r.Config.ModelConfig[model] = params
			dispatch := &providerDispatch{logicalModel: model, targetFormat: tc.format}
			input := fmt.Sprintf(`"messages":[{"role":"user","content":%q}]`, prompt)
			if tc.format == llmprotocol.OpenAIResponsesV1 {
				input = fmt.Sprintf(`"input":%q`, prompt)
			}
			body := fmt.Sprintf(`{"model":%q,%s,%s}`, model, input, tc.fields)
			got, admission, err := r.admitProviderBody([]byte(body), ctx.SemanticRequest, dispatch, ctx)
			require.NoError(t, err)
			require.Positive(t, admission.PromptTokens)
			want := 2600 - admission.PromptTokens - 64
			require.Equal(t, want, *admission.ReservedOutputTokens)
			require.Equal(t, strings.ReplaceAll(body, ":1024", fmt.Sprintf(":%d", want)), string(got))
			require.EqualValues(t, 1024, *ctx.SemanticRequest.Sampling.MaxOutputTokens)
		})
	}
}

func TestFittedOutputLimitBoundaries(t *testing.T) {
	// A 1,024-token window with 704 input tokens leaves exactly 256 after framing.
	require.Equal(t, 256, fittedOutputLimit(1024, 704, 2048, nil))
	require.Equal(t, 2048, fittedOutputLimit(1024, 705, 2048, nil))
	require.Equal(t, 320, fittedOutputLimit(1024, 704, 320, nil))
	require.Equal(t, 512, fittedOutputLimit(1024, 704, 512, llmprotocol.Int64(256)))
	require.Equal(t, 256, fittedOutputLimit(1024, 704, 512, llmprotocol.Int64(255)))
}

func TestFinalAdmissionPreservesOutputWhenAdjustmentIsUnsafe(t *testing.T) {
	r, ctx := overflowFixture(t, "short")
	ctx.VSRSelectedDecision.Plugins = nil
	model := ctx.VSRSelectedDecision.ModelRefs[0].Model
	dispatch := &providerDispatch{logicalModel: model, targetFormat: llmprotocol.OpenAIChatV1}
	for _, tc := range []struct {
		name   string
		window int
		limit  string
		refuse bool
	}{
		{"already fits", 4096, `,"max_tokens":64`, false},
		{"no limit", 4096, "", false},
		{"too little room", 128, `,"max_tokens":128`, true},
		{"no model window", 0, `,"max_tokens":4096`, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			params := r.Config.ModelConfig[model]
			params.ContextWindowSize = tc.window
			r.Config.ModelConfig[model] = params
			body := []byte(fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"short"}]%s}`, model, tc.limit))
			got, _, err := r.admitProviderBody(body, ctx.SemanticRequest, dispatch, ctx)
			if tc.refuse {
				require.True(t, isFinalContextOverflow(err))
				return
			}
			require.NoError(t, err)
			require.Equal(t, body, got)
		})
	}
}

func TestFinalAdmissionRecomputesExplicitLimitForFallback(t *testing.T) {
	for mode, adapter := range looperAdapters {
		t.Run(mode, func(t *testing.T) {
			g := newFinalAdmissionGateway(t, adapter, llmprotocol.OpenAIChatV1, finalAdmissionModelPair, func(document string) string {
				document = strings.Replace(document, "context_window_size: 96", "context_window_size: 2600", 1)
				return strings.Replace(document, "        plugins:", "        fallback: {enabled: true, max_attempts: 2}\n        plugins:", 1)
			})
			g.small.status = 503
			body := fmt.Sprintf(`{"model":"auto","max_tokens":1024,"messages":[{"role":"user","content":%q}]}`, strings.Repeat(" a", 1800))
			resp := g.post("/v1/chat/completions", body, "")
			require.Equal(t, 200, resp.Code, resp.Body.String())
			primary, fallback := g.small.ownCalls(), g.wide.ownCalls()
			require.Len(t, primary, 1)
			require.Len(t, fallback, 1)
			require.Positive(t, *primary[0].Sampling.MaxOutputTokens)
			require.Less(t, *primary[0].Sampling.MaxOutputTokens, int64(800))
			require.Equal(t, gjson.Get(body, "max_tokens").Int(), *fallback[0].Sampling.MaxOutputTokens)
		})
	}
}
