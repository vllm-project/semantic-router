package protocolcodec

import (
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

const embeddingsBackendModel = "BAAI/bge-m3"

func embeddingsRoundTrip(t *testing.T, body string) []byte {
	t.Helper()
	codec := EmbeddingsCodec{}
	request, _, _, err := codec.DecodeRequest([]byte(body), llmprotocol.DefaultPolicy())
	if err != nil {
		t.Fatalf("DecodeRequest(%s): %v", body, err)
	}
	request.Model = embeddingsBackendModel
	encoded, _, err := codec.EncodeRequest(request, llmprotocol.Envelope{}, llmprotocol.DefaultPolicy())
	if err != nil {
		t.Fatalf("EncodeRequest(%s): %v", body, err)
	}
	return encoded
}

func assertOnlyEmbeddingsModelChanged(t *testing.T, original string, encoded []byte) {
	t.Helper()
	want := decodeJSONForCompare(t, []byte(original))
	want["model"] = embeddingsBackendModel
	got := decodeJSONForCompare(t, encoded)
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("encoded body changed more than model:\n got  %s\n from %s", encoded, original)
	}
}

func TestEmbeddingsCodecRoundTripSwapsOnlyTheModel(t *testing.T) {
	cases := map[string]string{
		"one string":                `{"model":"embed","input":"The food was delicious"}`,
		"strings":                   `{"model":"embed","input":["first","second"]}`,
		"token ids":                 `{"model":"embed","input":[1212,318,257,1332]}`,
		"token id arrays":           `{"model":"embed","input":[[1212,318],[0,257]]}`,
		"every standard field":      `{"model":"embed","input":"x","encoding_format":"base64","dimensions":256,"user":"user-1"}`,
		"float encoding":            `{"model":"embed","input":"x","encoding_format":"float"}`,
		"no model":                  `{"input":"x"}`,
		"unicode keeps every rune":  `{"model":"embed","input":["你好","été"]}`,
		"large token id keeps text": `{"model":"embed","input":[9007199254740993]}`,
	}
	for name, body := range cases {
		t.Run(name, func(t *testing.T) {
			assertOnlyEmbeddingsModelChanged(t, body, embeddingsRoundTrip(t, body))
		})
	}
}

// An explicit null is read as the field not being set, so it is not sent:
// vLLM refuses a null encoding_format.
func TestEmbeddingsCodecDropsNullOptionalFields(t *testing.T) {
	encoded := embeddingsRoundTrip(t, `{"model":"embed","input":"x","encoding_format":null,"dimensions":null,"user":null}`)
	got := decodeJSONForCompare(t, encoded)
	want := map[string]any{"model": embeddingsBackendModel, "input": "x"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("encoded = %s, want only model and input", encoded)
	}
}

func TestEmbeddingsCodecDecodeRequestKeepsInputOutOfMessages(t *testing.T) {
	body := []byte(`{"model":"embed","input":["private text"],"dimensions":8}`)
	request, _, _, err := EmbeddingsCodec{}.DecodeRequest(body, llmprotocol.DefaultPolicy())
	if err != nil {
		t.Fatalf("DecodeRequest: %v", err)
	}
	if request.Model != "embed" {
		t.Fatalf("model = %q, want the client model", request.Model)
	}
	if len(request.Messages) != 0 || len(request.Instructions) != 0 {
		t.Fatalf("embeddings input must not become request text, got %+v", request.Messages)
	}
	if request.Embeddings == nil || string(request.Embeddings.Input) != `["private text"]` {
		t.Fatalf("embeddings options = %+v, want the raw input", request.Embeddings)
	}
	for _, name := range []string{"input", "model"} {
		if _, stored := request.Embeddings.Fields[name]; stored {
			t.Fatalf("%q must not be duplicated in the embeddings fields", name)
		}
	}
	if got := string(request.Embeddings.Fields["dimensions"]); got != `8` {
		t.Fatalf("dimensions = %s, want the raw client value", got)
	}
}

func TestEmbeddingsCodecDecodeRequestRejectsInvalidRequests(t *testing.T) {
	cases := map[string]string{
		"unknown top-level field":       `{"input":"x","foo":1}`,
		"vllm extension field":          `{"input":"x","truncate_prompt_tokens":8}`,
		"field name with another case":  `{"input":"x","Dimensions":8}`,
		"missing input":                 `{"model":"embed"}`,
		"null input":                    `{"input":null}`,
		"empty string":                  `{"input":""}`,
		"empty array":                   `{"input":[]}`,
		"empty string in array":         `{"input":["a",""]}`,
		"empty token id array in array": `{"input":[[1],[]]}`,
		"mixed strings and token ids":   `{"input":["a",1]}`,
		"mixed token ids and arrays":    `{"input":[1,[2]]}`,
		"negative token id":             `{"input":[-1]}`,
		"fractional token id":           `{"input":[1.5]}`,
		"exponent token id":             `{"input":[1e3]}`,
		"object input":                  `{"input":{"text":"x"}}`,
		"number input":                  `{"input":7}`,
		"nested three deep":             `{"input":[[[1]]]}`,
		"unknown encoding format":       `{"input":"x","encoding_format":"bytes"}`,
		"encoding format not a string":  `{"input":"x","encoding_format":1}`,
		"zero dimensions":               `{"input":"x","dimensions":0}`,
		"negative dimensions":           `{"input":"x","dimensions":-4}`,
		"fractional dimensions":         `{"input":"x","dimensions":2.5}`,
		"dimensions as a string":        `{"input":"x","dimensions":"8"}`,
		"user not a string":             `{"input":"x","user":42}`,
		"model is not a string":         `{"input":"x","model":7}`,
		"duplicate field":               `{"input":"x","input":"y"}`,
		"trailing json":                 `{"input":"x"} {}`,
		"not an object":                 `["x"]`,
		"stream is not a field":         `{"input":"x","stream":false}`,
	}
	for name, body := range cases {
		t.Run(name, func(t *testing.T) {
			_, _, _, err := EmbeddingsCodec{}.DecodeRequest([]byte(body), llmprotocol.DefaultPolicy())
			assertProtocolErrorCategory(t, err, llmprotocol.ErrorInvalidRequest)
		})
	}
}

// Unknown top-level fields return 400 even when the caller's policy would
// otherwise preserve them for same-format replay.
func TestEmbeddingsCodecRejectsUnknownFieldsUnderAnyPolicy(t *testing.T) {
	policy := llmprotocol.DefaultPolicy()
	policy.UnknownFields = llmprotocol.UnknownPreserveSameFormat
	_, _, _, err := EmbeddingsCodec{}.DecodeRequest([]byte(`{"input":"x","foo":1}`), policy)
	assertProtocolErrorCategory(t, err, llmprotocol.ErrorInvalidRequest)
}

func TestEmbeddingsCodecLimitsTheNumberOfInputs(t *testing.T) {
	inputs := func(count int, item string) string {
		return `{"input":[` + strings.TrimSuffix(strings.Repeat(item+",", count), ",") + `]}`
	}
	for name, item := range map[string]string{"strings": `"a"`, "token id arrays": `[1]`} {
		t.Run(name, func(t *testing.T) {
			if _, _, _, err := (EmbeddingsCodec{}).DecodeRequest([]byte(inputs(MaxEmbeddingsInputs, item)), llmprotocol.DefaultPolicy()); err != nil {
				t.Fatalf("%d inputs must be accepted: %v", MaxEmbeddingsInputs, err)
			}
			_, _, _, err := EmbeddingsCodec{}.DecodeRequest([]byte(inputs(MaxEmbeddingsInputs+1, item)), llmprotocol.DefaultPolicy())
			assertProtocolErrorCategory(t, err, llmprotocol.ErrorInvalidRequest)
			if !strings.Contains(err.Error(), fmt.Sprint(MaxEmbeddingsInputs)) {
				t.Fatalf("error = %v, want it to name the limit", err)
			}
		})
	}
	// A flat token id array is one input, whatever its length.
	if _, _, _, err := (EmbeddingsCodec{}).DecodeRequest([]byte(inputs(MaxEmbeddingsInputs+1, `7`)), llmprotocol.DefaultPolicy()); err != nil {
		t.Fatalf("one tokenized input longer than %d ids must be accepted: %v", MaxEmbeddingsInputs, err)
	}
}

func TestEmbeddingsCodecCapabilitiesMatchDecodedRequests(t *testing.T) {
	codec := EmbeddingsCodec{}
	set := codec.Capabilities()
	if !set.Supports(llmprotocol.CapabilityEmbeddings) {
		t.Fatal("embeddings codec must advertise embeddings")
	}
	for _, capability := range []llmprotocol.Capability{llmprotocol.CapabilityText, llmprotocol.CapabilityStreaming} {
		if set.Supports(capability) {
			t.Fatalf("embeddings codec must not advertise %v", llmprotocol.Capabilities(capability).Names())
		}
	}
	request, _, _, err := codec.DecodeRequest([]byte(`{"input":"x"}`), llmprotocol.DefaultPolicy())
	if err != nil {
		t.Fatalf("DecodeRequest: %v", err)
	}
	if required := llmprotocol.RequiredCapabilities(request); !set.Contains(required) {
		t.Fatalf("embeddings capabilities %v must contain required %v", set.Names(), required.Names())
	}
}

func TestEmbeddingsCodecEncodeRequestFailsClosed(t *testing.T) {
	userText := []llmprotocol.Message{{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{
		{Kind: llmprotocol.ContentText, Text: "hi"},
	}}}
	input := json.RawMessage(`"x"`)
	cases := map[string]llmprotocol.Request{
		"chat request without embeddings options": {Messages: userText},
		"no input": {Embeddings: &llmprotocol.EmbeddingsOptions{}},
		"unknown field": {Embeddings: &llmprotocol.EmbeddingsOptions{
			Input: input, Fields: map[string]json.RawMessage{"truncate_prompt_tokens": json.RawMessage(`8`)},
		}},
		"field overriding input": {Embeddings: &llmprotocol.EmbeddingsOptions{
			Input: input, Fields: map[string]json.RawMessage{"input": json.RawMessage(`"other"`)},
		}},
		"streaming request": {Stream: true, Embeddings: &llmprotocol.EmbeddingsOptions{Input: input}},
	}
	for name, request := range cases {
		t.Run(name, func(t *testing.T) {
			_, _, err := EmbeddingsCodec{}.EncodeRequest(request, llmprotocol.Envelope{}, llmprotocol.DefaultPolicy())
			assertProtocolErrorCategory(t, err, llmprotocol.ErrorUnsupportedFeature)
		})
	}
}

func TestEmbeddingsCodecResponsesBypassTheNeutralResponse(t *testing.T) {
	codec := EmbeddingsCodec{}
	policy := llmprotocol.DefaultPolicy()
	body := []byte(`{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.1]}],"model":"m","usage":{"prompt_tokens":1,"total_tokens":1}}`)
	if _, _, _, err := codec.DecodeResponse(body, policy); err == nil {
		t.Fatal("DecodeResponse must refuse an embeddings body")
	}
	if _, _, err := codec.EncodeResponse(llmprotocol.Response{}, llmprotocol.Envelope{}, policy); err == nil {
		t.Fatal("EncodeResponse must refuse to render a neutral response as embeddings")
	}
	if _, _, err := codec.NewDecoder(llmprotocol.StreamContext{}, policy).Push([]byte("chunk")); err == nil {
		t.Fatal("embeddings stream decoder must fail")
	}
	if _, _, err := codec.NewEncoder(llmprotocol.StreamContext{}, policy).Push(llmprotocol.Event{}); err == nil {
		t.Fatal("embeddings stream encoder must fail")
	}
}

func TestEmbeddingsCodecDecodeTransportErrorUsesTheOpenAIRules(t *testing.T) {
	cases := map[string]struct {
		body     string
		category llmprotocol.ErrorCategory
		code     string
		message  string
	}{
		"vllm numeric code": {
			body:     `{"error":{"message":"This model's maximum context length is 512 tokens.","type":"BadRequestError","param":null,"code":400}}`,
			category: llmprotocol.ErrorInvalidRequest,
			code:     "400",
			message:  "This model's maximum context length is 512 tokens.",
		},
		"vllm flat error": {
			body:     `{"object":"error","message":"too many inputs","type":"BadRequestError","param":null,"code":400}`,
			category: llmprotocol.ErrorInvalidRequest,
			code:     "400",
			message:  "too many inputs",
		},
		"upstream auth": {
			body:     `{"error":{"message":"Incorrect API key provided.","type":"authentication_error","code":"invalid_api_key"}}`,
			category: llmprotocol.ErrorAuthentication,
			code:     "invalid_api_key",
			message:  "Incorrect API key provided.",
		},
		"upstream rate limit": {
			body:     `{"error":{"message":"Rate limit reached.","type":"rate_limit_error","code":"rate_limit_exceeded"}}`,
			category: llmprotocol.ErrorRateLimited,
			code:     "rate_limit_exceeded",
			message:  "Rate limit reached.",
		},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			decoded, _, err := NewBuiltinEngine().DecodeTransportError(llmprotocol.OpenAIEmbeddingsV1, []byte(tc.body))
			if err != nil {
				t.Fatalf("DecodeTransportError: %v", err)
			}
			if decoded.Error == nil || decoded.Error.Category != tc.category ||
				decoded.Error.Code != tc.code || decoded.Error.Message != tc.message {
				t.Fatalf("transport error = %+v, want category %q code %q message %q", decoded.Error, tc.category, tc.code, tc.message)
			}
			// The client receives the same category in the OpenAI envelope.
			translated, err := NewBuiltinEngine().TranslateTransportError(llmprotocol.OpenAIEmbeddingsV1, llmprotocol.OpenAIEmbeddingsV1, []byte(tc.body), nil)
			if err != nil {
				t.Fatalf("TranslateTransportError: %v", err)
			}
			roundtrip, _, err := NewBuiltinEngine().DecodeTransportError(llmprotocol.OpenAIEmbeddingsV1, translated.Body)
			if err != nil || roundtrip.Error.Category != tc.category || roundtrip.Error.Message != tc.message {
				t.Fatalf("public error %s lost the category: %+v (%v)", translated.Body, roundtrip.Error, err)
			}
		})
	}
	for _, body := range []string{``, `not json`, `{}`, `{"error":{"type":"BadRequestError","code":true,"message":"m"}}`} {
		if _, _, err := NewBuiltinEngine().DecodeTransportError(llmprotocol.OpenAIEmbeddingsV1, []byte(body)); err == nil {
			t.Fatalf("%q was read as an upstream error", body)
		}
	}
}

func TestEmbeddingsCodecDecodeTransportErrorAppliesThePolicy(t *testing.T) {
	body := []byte(`{"error":{"message":"refused","type":"BadRequestError","code":400,"detail":"x"}}`)
	if _, diagnostics, err := (EmbeddingsCodec{}).DecodeTransportError(body, llmprotocol.DefaultPolicy()); err != nil || len(diagnostics) != 1 {
		t.Fatalf("default policy: diagnostics %+v, error %v; want the undeclared member reported", diagnostics, err)
	}
	if _, _, err := (EmbeddingsCodec{}).DecodeTransportError(body, conformancePolicy()); err == nil {
		t.Fatal("the conformance policy must refuse an undeclared member")
	}
}

func TestEmbeddingsEngineTranslateSwapsOnlyTheModel(t *testing.T) {
	body := `{"model":"public-embed","input":["a","b"],"encoding_format":"base64","dimensions":64,"user":"u"}`
	result, err := NewBuiltinEngine().TranslateRequest(llmprotocol.OpenAIEmbeddingsV1, llmprotocol.OpenAIEmbeddingsV1, []byte(body), func(request *llmprotocol.Request) error {
		request.Model = embeddingsBackendModel
		return nil
	})
	if err != nil {
		t.Fatalf("TranslateRequest: %v", err)
	}
	assertOnlyEmbeddingsModelChanged(t, body, result.Body)
}

// Chat and embeddings never translate into each other: a chat request to an
// embedding model and an embeddings request to a chat model both fail closed.
func TestEmbeddingsEngineRefusesCrossFormatTranslation(t *testing.T) {
	engine := NewBuiltinEngine()
	chat := `{"model":"m","messages":[{"role":"user","content":"hi"}]}`
	if _, err := engine.TranslateRequest(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIEmbeddingsV1, []byte(chat), nil); err == nil {
		t.Fatal("a chat request must not translate to the embeddings wire")
	}
	embeddings := `{"model":"m","input":"hi"}`
	if _, err := engine.TranslateRequest(llmprotocol.OpenAIEmbeddingsV1, llmprotocol.OpenAIChatV1, []byte(embeddings), nil); err == nil {
		t.Fatal("an embeddings request must not translate to the chat wire")
	}
}

func embeddingsEngineWithExtensions(t *testing.T, names ...string) *Engine {
	t.Helper()
	policy := llmprotocol.DefaultPolicy()
	policy.AllowedRequestExtensions = names
	engine, err := NewEngine(NewBuiltinRegistry(), policy)
	if err != nil {
		t.Fatal(err)
	}
	return engine
}

func swapEmbeddingsModel(request *llmprotocol.Request) error {
	request.Model = embeddingsBackendModel
	return nil
}

// A backend extension that global.router.allow_request_extension_fields does
// not list stays a 400, so the Embeddings API keeps failing closed by default.
func TestEmbeddingsRefusesAnUnlistedRequestExtension(t *testing.T) {
	body := []byte(`{"model":"m","input":"hi","truncate_prompt_tokens":5}`)
	for name, listed := range map[string][]string{
		"no list":    nil,
		"other name": {"vllm_xargs"},
	} {
		t.Run(name, func(t *testing.T) {
			engine := embeddingsEngineWithExtensions(t, listed...)
			_, err := engine.TranslateRequest(llmprotocol.OpenAIEmbeddingsV1, llmprotocol.OpenAIEmbeddingsV1, body, swapEmbeddingsModel)
			assertProtocolErrorCategory(t, err, llmprotocol.ErrorInvalidRequest)
		})
	}
}

// A listed backend extension, such as vLLM's truncate_prompt_tokens, reaches
// the backend once, with the value the client sent, whether the Router
// translates the request or decodes, mutates and re-encodes it as ingress does.
func TestEmbeddingsForwardsAListedRequestExtension(t *testing.T) {
	engine := embeddingsEngineWithExtensions(t, "truncate_prompt_tokens")
	body := `{"model":"public-embed","input":["a","b"],"dimensions":64,"truncate_prompt_tokens":5}`
	assertForwarded := func(t *testing.T, encoded []byte) {
		t.Helper()
		assertOnlyEmbeddingsModelChanged(t, body, encoded)
		if count := strings.Count(string(encoded), `"truncate_prompt_tokens"`); count != 1 {
			t.Fatalf("truncate_prompt_tokens appears %d times in %s, want once", count, encoded)
		}
	}

	t.Run("translate", func(t *testing.T) {
		translated, err := engine.TranslateRequest(llmprotocol.OpenAIEmbeddingsV1, llmprotocol.OpenAIEmbeddingsV1, []byte(body), swapEmbeddingsModel)
		if err != nil {
			t.Fatalf("TranslateRequest: %v", err)
		}
		assertForwarded(t, translated.Body)
	})

	t.Run("decode for mutation then encode", func(t *testing.T) {
		request, envelope, _, err := engine.DecodeRequestForMutation(llmprotocol.OpenAIEmbeddingsV1, []byte(body))
		if err != nil {
			t.Fatalf("DecodeRequestForMutation: %v", err)
		}
		if got := string(request.ExtensionFields["truncate_prompt_tokens"]); got != "5" {
			t.Fatalf("captured truncate_prompt_tokens = %q, want 5", got)
		}
		if _, inFields := request.Embeddings.Fields["truncate_prompt_tokens"]; inFields {
			t.Fatal("an extension must not become an embeddings option")
		}
		if err := swapEmbeddingsModel(&request); err != nil {
			t.Fatal(err)
		}
		encoded, err := engine.EncodeRequest(llmprotocol.OpenAIEmbeddingsV1, request, envelope)
		if err != nil {
			t.Fatalf("EncodeRequest: %v", err)
		}
		assertForwarded(t, encoded.Body)
	})
}

// Listing a standard field changes nothing: it is decoded and checked as a
// standard field, so the list cannot carry an invalid value past the codec.
// A name that is not listed still fails closed next to a listed one.
func TestEmbeddingsListedStandardFieldsKeepTheirChecks(t *testing.T) {
	engine := embeddingsEngineWithExtensions(t, "truncate_prompt_tokens", "dimensions", "model", "input", "encoding_format", "user")
	for name, body := range map[string]string{
		"invalid dimensions":      `{"model":"m","input":"hi","dimensions":-3}`,
		"invalid encoding_format": `{"model":"m","input":"hi","encoding_format":"int8"}`,
		"invalid user":            `{"model":"m","input":"hi","user":7}`,
		"empty input":             `{"model":"m","input":""}`,
		"missing input":           `{"model":"m","truncate_prompt_tokens":5}`,
		"unlisted next to listed": `{"model":"m","input":"hi","truncate_prompt_tokens":5,"priority":1}`,
		"duplicate extension":     `{"model":"m","input":"hi","truncate_prompt_tokens":5,"truncate_prompt_tokens":6}`,
	} {
		t.Run(name, func(t *testing.T) {
			_, err := engine.TranslateRequest(llmprotocol.OpenAIEmbeddingsV1, llmprotocol.OpenAIEmbeddingsV1, []byte(body), swapEmbeddingsModel)
			assertProtocolErrorCategory(t, err, llmprotocol.ErrorInvalidRequest)
		})
	}
	body := `{"model":"m","input":"hi","dimensions":8,"user":"u"}`
	result, err := engine.TranslateRequest(llmprotocol.OpenAIEmbeddingsV1, llmprotocol.OpenAIEmbeddingsV1, []byte(body), swapEmbeddingsModel)
	if err != nil {
		t.Fatalf("a listed standard field must still decode normally: %v", err)
	}
	assertOnlyEmbeddingsModelChanged(t, body, result.Body)
}
