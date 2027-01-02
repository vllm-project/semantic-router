package extproc

import (
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/cache"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

const messageExtraContentPath = "messages.1.extra_content"

func signedTextHistory(extraContent string) []byte {
	return []byte(`{"model":"vllm-sr/auto","messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello!"` +
		extraContent + `},{"role":"user","content":"Weather in Paris?"}]}`)
}

func droppedFields(ctx *RequestContext) []string {
	var fields []string
	for _, diagnostic := range ctx.ProtocolDiagnostics {
		fields = append(fields, diagnostic.Field)
	}
	return fields
}

// Gemini gets the signature of its text answer back, and no other backend
// receives the object.
func TestMessageExtraContentReturnsToGeminiOnly(t *testing.T) {
	router := extraContentRouter()
	signed := signedTextHistory(`,"extra_content":` + geminiExtraContent)
	for model, params := range router.Config.ModelConfig {
		dispatched, ctx := dispatchExtraContent(t, router, llmprotocol.OpenAIChatV1, signed, model)
		if params.ThoughtSignatures {
			require.JSONEq(t, geminiExtraContent, cmpRaw(gjson.Get(dispatched, messageExtraContentPath)), dispatched)
			require.Empty(t, ctx.ProtocolDiagnostics, model)
			continue
		}
		require.Contains(t, dispatched, "Hello!", model)
		require.NotContains(t, dispatched, "extra_content", model)
		require.NotContains(t, dispatched, geminiThoughtSignature, model)
		require.Equal(t, []string{"messages.extra_content"}, droppedFields(ctx), model)
	}
}

// A null says the message has none, and no backend is asked to take it.
func TestNullMessageExtraContentIsNotForwarded(t *testing.T) {
	router := extraContentRouter()
	for model := range router.Config.ModelConfig {
		dispatched, ctx := dispatchExtraContent(t, router, llmprotocol.OpenAIChatV1, signedTextHistory(`,"extra_content":null`), model)
		require.NotContains(t, dispatched, "extra_content", model)
		require.Empty(t, ctx.ProtocolDiagnostics, model)
	}
}

// What a client keeps of an answer, buffered or assembled from a stream, is
// accepted with its next question.
func TestSignedTextAnswerCanBeSentBack(t *testing.T) {
	forBufferedAndStreamed(t, func(t *testing.T, streamed bool) {
		router, ctx := extraContentRouter(), extraContentContext(t, llmprotocol.OpenAIChatV1, "gemini")
		message := `{"role":"assistant","content":"Hello!","extra_content":` + geminiExtraContent + `}`
		reply := `{"id":"g1","object":"chat.completion","created":1,"model":"gemini-3.8-flash","choices":[{"index":0,"finish_reason":"stop","message":` + message + `}]}`
		path := "choices.0.message.extra_content"
		if streamed {
			reply = `{"id":"g1","object":"chat.completion.chunk","created":1,"model":"gemini-3.8-flash","choices":[{"index":0,"finish_reason":"stop","delta":` + message + `}]}`
			path = "choices.0.delta.extra_content"
		}
		var received string
		if streamed {
			body := []byte("data: " + reply + "\n\ndata: [DONE]\n\n")
			received = string(router.handleSemanticStreamingResponseBody(body, true, ctx).GetResponseBody().GetResponse().GetBodyMutation().GetBody())
			if received == "" {
				received = string(body)
			}
			received = received[len("data: "):]
		} else if received = string(router.handleNonStreamingResponseBody([]byte(reply), ctx, 0, false).GetResponseBody().GetResponse().GetBodyMutation().GetBody()); received == "" {
			received = reply
		}
		kept := gjson.Get(received, path).Raw
		require.JSONEq(t, geminiExtraContent, cmpRaw(gjson.Get(received, path)), received)
		dispatched, _ := dispatchExtraContent(t, router, llmprotocol.OpenAIChatV1, signedTextHistory(`,"extra_content":`+kept), "gemini")
		require.Equal(t, kept, gjson.Get(dispatched, messageExtraContentPath).Raw)
	})
}

// The object is provider state: it changes no cache identity, a fallback
// candidate still receives it, and stored history does not.
func TestMessageExtraContentIsNoPartOfTheConversation(t *testing.T) {
	decode := func(body []byte) *llmprotocol.Request {
		request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequestForMutation(llmprotocol.OpenAIChatV1, body)
		require.NoError(t, err)
		return &request
	}
	body := signedTextHistory(`,"extra_content":` + geminiExtraContent)
	plainBody, err := sjson.DeleteBytes(body, messageExtraContentPath)
	require.NoError(t, err)
	signed, plain := decode(body), decode(plainBody)
	signedIdentity, err := cache.BuildSemanticRequestIdentity(*signed)
	require.NoError(t, err)
	plainIdentity, err := cache.BuildSemanticRequestIdentity(*plain)
	require.NoError(t, err)
	require.Equal(t, plainIdentity, signedIdentity)
	require.Empty(t, cloneSemanticMessages(signed.Messages)[1].ExtraContent)

	snapshot, err := cloneSemanticRequestForReplay(signed)
	require.NoError(t, err)
	ctx := extraContentContext(t, llmprotocol.OpenAIChatV1, "gemini")
	ctx.SemanticRequest = snapshot
	dispatched, err := extraContentRouter().encodeDispatchRequest(ctx)
	require.NoError(t, err)
	require.JSONEq(t, geminiExtraContent, cmpRaw(gjson.GetBytes(dispatched, messageExtraContentPath)), string(dispatched))
}
