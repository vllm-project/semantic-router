package extproc

import (
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

func TestWireFormatForEmbeddingsAPIFormat(t *testing.T) {
	for _, apiFormat := range []string{config.APIFormatEmbeddings, "openai.embeddings", string(llmprotocol.OpenAIEmbeddingsV1)} {
		format, err := wireFormatForModel(apiFormat)
		if err != nil {
			t.Fatalf("wireFormatForModel(%q): %v", apiFormat, err)
		}
		if format != llmprotocol.OpenAIEmbeddingsV1 {
			t.Fatalf("wireFormatForModel(%q) = %s, want %s", apiFormat, format, llmprotocol.OpenAIEmbeddingsV1)
		}
	}
}

func TestRequestWirePathForEmbeddingsFormat(t *testing.T) {
	if path := requestWirePath(llmprotocol.OpenAIEmbeddingsV1); path != "/v1/embeddings" {
		t.Fatalf("wire path = %q, want /v1/embeddings", path)
	}
}

// An embedding model returns vectors: a chat request routed to it fails
// closed before any backend call.
func TestPrepareProviderDispatchRejectsChatOnEmbeddingModel(t *testing.T) {
	router, model := routingTestRouterForFormat(llmprotocol.OpenAIEmbeddingsV1)
	request := testNeutralRequest(model, "hello")
	ctx := routingTestContext(llmprotocol.OpenAIChatV1, request)

	_, err := router.prepareProviderDispatch(request, model, "", false, ctx)
	assertUnsupportedCapability(t, err)
}

// An embeddings request never reaches a chat model.
func TestPrepareProviderDispatchRejectsEmbeddingsOnChatModel(t *testing.T) {
	router, model := routingTestRouterForFormat(llmprotocol.OpenAIChatV1)
	decoded, _, _, err := protocolcodec.EmbeddingsCodec{}.DecodeRequest([]byte(`{"model":"`+model+`","input":"hello"}`), llmprotocol.DefaultPolicy())
	if err != nil {
		t.Fatal(err)
	}
	ctx := routingTestContext(llmprotocol.OpenAIEmbeddingsV1, &decoded)

	_, err = router.prepareProviderDispatch(&decoded, model, "", false, ctx)
	assertUnsupportedCapability(t, err)
}
