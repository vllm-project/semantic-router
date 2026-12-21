package gatewayparity

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"gopkg.in/yaml.v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/extproc"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/gateway"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/services"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/upstream"
)

// The retired standalone-greetings recipe, frozen as this test's fixture.
const greetingRecipePath = "testdata/standalone-greetings.yaml"

func greetingConfig(t *testing.T, edit func(*config.CanonicalConfig)) string {
	t.Helper()
	data, err := os.ReadFile(greetingRecipePath)
	require.NoError(t, err)
	if edit == nil {
		return string(data)
	}

	var document config.CanonicalConfig
	require.NoError(t, yaml.Unmarshal(data, &document))
	edit(&document)
	data, err = yaml.Marshal(document)
	require.NoError(t, err)
	return string(data)
}

// greetingUpstream records the dispatched calls and answers each with a
// completion. Routing and request encoding run through the real gateway.
type greetingUpstream struct {
	calls []*routing.Call
}

func (u *greetingUpstream) Execute(_ context.Context, call *routing.Call, _ string) (*upstream.Result, error) {
	u.calls = append(u.calls, call)
	body := chatCompletion("hello")
	if strings.HasSuffix(call.Request.Header.Get(":path"), "/responses") {
		body = responsesCompletion("hello")
	}
	return &upstream.Result{
		Hops: 1,
		Response: &upstream.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": {"application/json"}},
			Body:       io.NopCloser(strings.NewReader(body)),
		},
	}, nil
}

func responsesCompletion(content string) string {
	return `{"id":"resp_1","object":"response","created_at":1,"status":"completed","model":"general-model",` +
		`"output":[{"type":"message","id":"msg_1","status":"completed","role":"assistant",` +
		`"content":[{"type":"output_text","text":"` + content + `","annotations":[]}]}],` +
		`"usage":{"input_tokens":3,"output_tokens":2,"total_tokens":5}}`
}

func newGreetingGateway(t *testing.T, configYAML string, native bool) (*gateway.Handler, *greetingUpstream) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "config.yaml")
	require.NoError(t, os.WriteFile(path, []byte(configYAML), 0o600))
	router, err := extproc.NewOpenAIRouter(path)
	require.NoError(t, err)
	t.Cleanup(func() { _ = router.Close() })

	backend := &greetingUpstream{}
	options := routing.DefaultOptions
	options.ExecutesFallback = native
	handler, err := gateway.NewHandler(gateway.Options{
		Serving: gateway.Static(gateway.Serving{
			Engine:   routing.NewEngine(extproc.NewRouterService(router), options),
			Upstream: backend,
		}),
		Listener: "http-8899",
	})
	require.NoError(t, err)
	return handler, backend
}

func routeGreeting(t *testing.T, frontend http.Handler, request map[string]any) *httptest.ResponseRecorder {
	t.Helper()
	return routeGreetingAt(t, frontend, "/v1/chat/completions", request)
}

func routeGreetingAt(t *testing.T, frontend http.Handler, path string, request map[string]any) *httptest.ResponseRecorder {
	t.Helper()
	body, err := json.Marshal(request)
	require.NoError(t, err)
	req := httptest.NewRequest(http.MethodPost, path, bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	response := httptest.NewRecorder()
	frontend.ServeHTTP(response, req)
	return response
}

func postGreeting(t *testing.T, frontend *httptest.Server, request map[string]any) answer {
	t.Helper()
	body, err := json.Marshal(request)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := frontend.Client().Post(frontend.URL+"/v1/chat/completions", "application/json", strings.NewReader(string(body)))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	header := map[string]string{}
	for name, values := range resp.Header {
		header[strings.ToLower(name)] = strings.Join(values, ",")
	}
	return answer{status: resp.StatusCode, header: header, body: string(data)}
}

func greetingRequest(content any) map[string]any {
	return map[string]any{"model": "vllm-sr/auto", "messages": []any{map[string]any{"role": "user", "content": content}}}
}

const greetingSchemaTask = `{
  "type":"json_schema",
  "json_schema":{
    "name":"translation",
    "description":"Translate the user's message into Spanish.",
    "schema":{
      "type":"object",
      "properties":{"translation":{"type":"string"}},
      "required":["translation"],
      "additionalProperties":false
    }
  }
}`

// A short provider file reference and a small inline text file, each well
// inside the greeting input budget.
var (
	greetingFileID     = map[string]any{"type": "file", "file": map[string]any{"file_id": "file-1"}}
	greetingInlineFile = map[string]any{"type": "file", "file": map[string]any{
		"filename": "question.txt", "file_data": "data:text/plain;base64,MisyPT8=",
	}}
)

func withoutGreetingDecision(document *config.CanonicalConfig) {
	recipe := &document.Recipes[0]
	recipe.Decisions = slices.DeleteFunc(recipe.Decisions, func(decision config.Decision) bool {
		return decision.Name == "standalone_greeting"
	})
}

func withImagePolicy(document *config.CanonicalConfig) {
	recipe := &document.Recipes[0]
	recipe.Decisions = append(recipe.Decisions, config.Decision{
		Name: "existing_image_route", Priority: 15,
		Rules:     config.RuleNode{Type: "input_modality", Name: "greeting_image"},
		ModelRefs: []config.ModelRef{{Model: "general-model"}},
		Algorithm: &config.AlgorithmConfig{Type: "static"},
	})
}

func TestStandaloneGreetingRouting(t *testing.T) {
	withGreeting := greetingConfig(t, withImagePolicy)
	baseline := greetingConfig(t, func(document *config.CanonicalConfig) {
		withImagePolicy(document)
		withoutGreetingDecision(document)
	})
	for _, native := range []bool{true, false} {
		t.Run(fmt.Sprintf("native=%t", native), func(t *testing.T) {
			enabledGateway, enabledBackend := newGreetingGateway(t, withGreeting, native)
			baselineGateway, baselineBackend := newGreetingGateway(t, baseline, native)
			for _, tc := range greetingRoutingCases() {
				t.Run(tc.name, func(t *testing.T) {
					baselineCall := assertGreetingDispatch(t, baselineGateway, baselineBackend, tc.request, tc.baselineDecision, "general-model")
					if tc.greeting {
						assertGreetingDispatch(t, enabledGateway, enabledBackend, tc.request, "standalone_greeting", "greeting-model")
						return
					}
					enabledCall := assertGreetingDispatch(t, enabledGateway, enabledBackend, tc.request, tc.baselineDecision, "general-model")
					require.JSONEq(t, string(baselineCall.Request.Body), string(enabledCall.Request.Body))
				})
			}
		})
	}
}

// greetingResponsesAPI enables the Responses endpoint as its own top-level key;
// the recipe declares no global section, and setting the Go struct would
// serialize every other global default as an explicit zero.
const greetingResponsesAPI = `
global:
  services:
    response_api:
      enabled: true
      store_backend: memory
`

// Responses input_file parts and Anthropic document blocks carry files too, so
// a greeting with one routes like the rule-disabled configuration.
func TestStandaloneGreetingFilesAcrossProtocols(t *testing.T) {
	withGreeting := greetingConfig(t, nil) + greetingResponsesAPI
	baseline := greetingConfig(t, withoutGreetingDecision) + greetingResponsesAPI
	responses := func(parts ...any) map[string]any {
		return map[string]any{"model": "vllm-sr/auto", "input": []any{
			map[string]any{"type": "message", "role": "user", "content": parts},
		}}
	}
	anthropic := func(parts ...any) map[string]any {
		return map[string]any{"model": "vllm-sr/auto", "max_tokens": 32, "messages": []any{
			map[string]any{"role": "user", "content": parts},
		}}
	}
	responsesText := map[string]any{"type": "input_text", "text": "Hi!"}
	anthropicText := map[string]any{"type": "text", "text": "Hi!"}
	for _, native := range []bool{true, false} {
		t.Run(fmt.Sprintf("native=%t", native), func(t *testing.T) {
			enabledGateway, enabledBackend := newGreetingGateway(t, withGreeting, native)
			baselineGateway, baselineBackend := newGreetingGateway(t, baseline, native)
			for _, tc := range []struct {
				name, path string
				request    map[string]any
				greeting   bool
			}{
				{"responses greeting", "/v1/responses", responses(responsesText), true},
				{"responses file id", "/v1/responses", responses(responsesText, map[string]any{"type": "input_file", "file_id": "file-1"}), false},
				{"responses inline file", "/v1/responses", responses(responsesText, map[string]any{
					"type": "input_file", "filename": "question.txt", "file_data": "data:text/plain;base64,MisyPT8=",
				}), false},
				{"anthropic greeting", "/v1/messages", anthropic(anthropicText), true},
				{"anthropic file id", "/v1/messages", anthropic(anthropicText, map[string]any{
					"type": "document", "source": map[string]any{"type": "file", "file_id": "file-1"},
				}), false},
			} {
				t.Run(tc.name, func(t *testing.T) {
					baselineCall := assertGreetingDispatchAt(t, baselineGateway, baselineBackend, tc.path, tc.request, "general", "general-model")
					if tc.greeting {
						assertGreetingDispatchAt(t, enabledGateway, enabledBackend, tc.path, tc.request, "standalone_greeting", "greeting-model")
						return
					}
					enabledCall := assertGreetingDispatchAt(t, enabledGateway, enabledBackend, tc.path, tc.request, "general", "general-model")
					require.JSONEq(t, string(baselineCall.Request.Body), string(enabledCall.Request.Body))
				})
			}
		})
	}
}

func withResponsesBackends(document *config.CanonicalConfig) {
	for index := range document.Providers.Models {
		document.Providers.Models[index].APIFormat = "responses"
	}
}

// The Responses codec keeps a hosted image_generation tool out of the function
// tools list. Only a Responses backend can serve the tool, so both models
// declare one here.
func TestStandaloneGreetingResponsesImageGenerationTool(t *testing.T) {
	withGreeting := greetingConfig(t, withResponsesBackends) + greetingResponsesAPI
	baseline := greetingConfig(t, func(document *config.CanonicalConfig) {
		withoutGreetingDecision(document)
		withResponsesBackends(document)
	}) + greetingResponsesAPI
	greeting := map[string]any{"model": "vllm-sr/auto", "input": "Hi!"}
	imageTool := map[string]any{"model": "vllm-sr/auto", "input": "Hi!", "tools": []any{map[string]any{"type": "image_generation"}}}
	for _, native := range []bool{true, false} {
		t.Run(fmt.Sprintf("native=%t", native), func(t *testing.T) {
			enabledGateway, enabledBackend := newGreetingGateway(t, withGreeting, native)
			baselineGateway, baselineBackend := newGreetingGateway(t, baseline, native)
			assertGreetingDispatchAt(t, enabledGateway, enabledBackend, "/v1/responses", greeting, "standalone_greeting", "greeting-model")

			baselineCall := assertGreetingDispatchAt(t, baselineGateway, baselineBackend, "/v1/responses", imageTool, "general", "general-model")
			enabledCall := assertGreetingDispatchAt(t, enabledGateway, enabledBackend, "/v1/responses", imageTool, "general", "general-model")
			require.JSONEq(t, string(baselineCall.Request.Body), string(enabledCall.Request.Body))
		})
	}
}

type greetingCase struct {
	name, baselineDecision string
	request                map[string]any
	greeting               bool
}

func greetingRoutingCases() []greetingCase {
	texts := []struct {
		name, text string
		greeting   bool
	}{
		{"english", "Hi!", true},
		{"case and whitespace", " \tHELLO!!\n", true},
		{"morning", "Good morning", true},
		{"chinese", "你好", true},
		{"chinese morning", "早上好！", true},
		{"unicode whitespace", "\u3000您好。\u3000", true},
		{"outer padding", strings.Repeat(" ", 17) + "Hi!", true},
		{"padding over budget", strings.Repeat(" ", 128) + "Hi!", false},
		{"internal padding", "Good    morning", false},
		{"english task", "Hi, can you review this function?", false},
		{"chinese task", "你好，请翻译这段话", false},
		{"quotation task", "What does “hello” mean?", false},
		{"quoted greeting", `"hello"`, false},
		{"acknowledgement", "thanks", false},
		{"unsupported greeting", "bonjour", false},
		{"long punctuation", "Hi!!!!", false},
	}
	var cases []greetingCase
	for _, tc := range texts {
		cases = append(cases, greetingCase{tc.name, "general", greetingRequest(tc.text), tc.greeting})
	}
	text := map[string]any{"type": "text", "text": "Hi!"}
	cases = append(cases,
		greetingCase{"text parts", "general", greetingRequest([]any{text}), true},
		greetingCase{"second text part", "general", greetingRequest([]any{text, map[string]any{"type": "text", "text": "Review my code."}}), false},
		greetingCase{"image", "existing_image_route", greetingRequest([]any{text, map[string]any{"type": "image_url", "image_url": map[string]any{"url": "https://example.com/image.png"}}}), false},
		greetingCase{"audio", "general", greetingRequest([]any{text, map[string]any{"type": "input_audio", "input_audio": map[string]any{"data": "aGVsbG8=", "format": "wav"}}}), false},
		// Both files fit inside the input budget, so only the file
		// modality keeps them off a text-only greeting backend.
		greetingCase{"short file reference", "general", greetingRequest([]any{text, greetingFileID}), false},
		greetingCase{"small inline file", "general", greetingRequest([]any{text, greetingInlineFile}), false},
	)
	for _, role := range []string{"user", "assistant", "system", "developer"} {
		request := greetingRequest("Hi!")
		request["messages"] = []any{map[string]any{"role": role, "content": "Earlier context."}, map[string]any{"role": "user", "content": "Hi!"}}
		cases = append(cases, greetingCase{"prior " + role, "general", request, false})
	}
	tool := json.RawMessage(`[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{}}}}]`)
	for _, choice := range []string{"auto", "none", "required"} {
		request := greetingRequest("Hi!")
		request["tools"] = tool
		request["tool_choice"] = choice
		cases = append(cases, greetingCase{"tools " + choice, "general", request, false})
	}
	history := greetingRequest("Hi!")
	history["messages"] = json.RawMessage(`[
		{"role":"assistant","tool_calls":[{"id":"call-1","type":"function","function":{"name":"lookup","arguments":"{}"}}]},
		{"role":"tool","tool_call_id":"call-1","content":"Found."},
		{"role":"user","content":"Hi!"}
	]`)
	schema := greetingRequest("Hi!")
	schema["response_format"] = json.RawMessage(greetingSchemaTask)
	outputLimit := greetingRequest("Hi!")
	outputLimit["max_tokens"] = 64
	return append(cases,
		greetingCase{"tool history", "general", history, false},
		greetingCase{"structured schema task", "general", schema, false},
		greetingCase{"explicit output limit", "general", outputLimit, true},
	)
}

func assertGreetingDispatch(t *testing.T, frontend http.Handler, backend *greetingUpstream, request map[string]any, decision, model string) *routing.Call {
	t.Helper()
	return assertGreetingDispatchAt(t, frontend, backend, "/v1/chat/completions", request, decision, model)
}

func assertGreetingDispatchAt(t *testing.T, frontend http.Handler, backend *greetingUpstream, path string, request map[string]any, decision, model string) *routing.Call {
	t.Helper()
	backend.calls = nil
	response := routeGreetingAt(t, frontend, path, request)
	require.Equal(t, http.StatusOK, response.Code, response.Body.String())
	require.Equal(t, decision, response.Header().Get(headers.VSRSelectedDecision))
	require.Equal(t, model, response.Header().Get(headers.VSRSelectedModel))
	require.Len(t, backend.calls, 1)
	call := backend.calls[0]
	require.Equal(t, model, call.Route)
	return call
}

func TestStandaloneGreetingPreview(t *testing.T) {
	cfg, err := config.Parse(greetingRecipePath)
	require.NoError(t, err)
	classifiers, err := classification.BuildRecipeClassifiers(cfg)
	require.NoError(t, err)
	service := services.NewRecipeClassificationService(classifiers, cfg)

	text := map[string]any{"type": "text", "text": "Hi!"}
	// Preview sizes requests as Chat, so Responses and Anthropic file parts
	// also exceed the input budget there; the file signal shows each is seen.
	for _, tc := range []struct {
		name, decision    string
		content           any
		format, maxTokens json.RawMessage
		file              bool
	}{
		{"outer padding", "standalone_greeting", strings.Repeat(" ", 17) + "Hi!", nil, nil, false},
		{"padding over budget", "general", strings.Repeat(" ", 128) + "Hi!", nil, nil, false},
		{"structured schema task", "general", "Hi!", json.RawMessage(greetingSchemaTask), nil, false},
		{"explicit output limit", "standalone_greeting", "Hi!", nil, json.RawMessage(`64`), false},
		{"short file reference", "general", []any{text, greetingFileID}, nil, nil, true},
		{"small inline file", "general", []any{text, greetingInlineFile}, nil, nil, true},
		{"responses file part", "general", []any{
			map[string]any{"type": "input_text", "text": "Hi!"},
			map[string]any{"type": "input_file", "file_id": "file-1"},
		}, nil, nil, true},
		{"anthropic document", "general", []any{
			text, map[string]any{"type": "document", "source": map[string]any{"type": "file", "file_id": "file-1"}},
		}, nil, nil, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			content, err := json.Marshal(tc.content)
			require.NoError(t, err)
			response, err := service.ClassifyIntentForEval(t.Context(), services.IntentRequest{
				Model:          "vllm-sr/auto",
				Messages:       []services.IntentMessage{{Role: "user", Content: content}},
				ResponseFormat: tc.format,
				MaxTokens:      tc.maxTokens,
			})
			require.NoError(t, err)
			require.NotNil(t, response.DecisionResult)
			require.Equal(t, tc.decision, response.DecisionResult.DecisionName)
			matched := response.DecisionResult.MatchedSignals
			require.Equal(t, tc.file, matched != nil && slices.Contains(matched.InputModality, "greeting_file"))
		})
	}

	// Preview counts raw tools entries, so a Responses image_generation tool
	// leaves the greeting lane there as it does in live routing.
	t.Run("responses image generation tool", func(t *testing.T) {
		content, err := json.Marshal("Hi!")
		require.NoError(t, err)
		response, err := service.ClassifyIntentForEval(t.Context(), services.IntentRequest{
			Model:    "vllm-sr/auto",
			Messages: []services.IntentMessage{{Role: "user", Content: content}},
			Tools:    []json.RawMessage{json.RawMessage(`{"type":"image_generation"}`)},
		})
		require.NoError(t, err)
		require.NotNil(t, response.DecisionResult)
		require.Equal(t, "general", response.DecisionResult.DecisionName)
	})
}

func TestStandaloneGreetingOptInAndPolicy(t *testing.T) {
	for _, tc := range []struct {
		name, model, decision string
		edit                  func(*config.CanonicalConfig)
	}{
		{"explicit model", "general-model", "", nil},
		{"ineligible greeting model", "vllm-sr/auto", "standalone_greeting", func(document *config.CanonicalConfig) {
			for i := range document.Providers.Models {
				if document.Providers.Models[i].Name == "greeting-model" {
					document.Providers.Models[i].ContextWindowSize = 1
				}
			}
		}},
		{"higher priority policy", "vllm-sr/auto", "policy", func(document *config.CanonicalConfig) {
			recipe := &document.Recipes[0]
			recipe.Decisions = append(recipe.Decisions, config.Decision{
				Name: "policy", Priority: 100,
				Rules:     config.RuleNode{Type: "keyword", Name: "standalone_greeting"},
				ModelRefs: []config.ModelRef{{Model: "general-model"}},
				Algorithm: &config.AlgorithmConfig{Type: "static"},
			})
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			frontend, backend := newGreetingGateway(t, greetingConfig(t, tc.edit), true)
			request := greetingRequest("Hi!")
			request["model"] = tc.model
			assertGreetingDispatch(t, frontend, backend, request, tc.decision, "general-model")
		})
	}
}

func TestStandaloneGreetingFallback(t *testing.T) {
	for _, native := range []bool{true, false} {
		for _, unavailable := range []bool{false, true} {
			t.Run(fmt.Sprintf("native=%t/unavailable=%t", native, unavailable), func(t *testing.T) {
				lightweight := &scriptedBackend{status: 503, body: openAIError("unavailable")}
				general := &scriptedBackend{status: 200, body: chatCompletion("general")}
				configYAML := strings.NewReplacer("127.0.0.1:8001", "GREETING", "127.0.0.1:8002", "GENERAL").Replace(greetingConfig(t, nil))
				if unavailable {
					configYAML = strings.ReplaceAll(configYAML, "GREETING", resetListener(t))
				}
				frontend := gatewayOver(t, configYAML, map[string]http.Handler{"GREETING": lightweight, "GENERAL": general}, native)
				got := postGreeting(t, frontend, greetingRequest("你好"))
				if !unavailable {
					require.EqualValues(t, 1, lightweight.hits.Load())
				}
				if unavailable && !native {
					if got.status != http.StatusServiceUnavailable || general.hits.Load() != 0 {
						t.Fatalf("transport error response = %s, general hits=%d", got, general.hits.Load())
					}
					return
				}
				if got.status != 200 || got.header["x-vsr-selected-model"] != "general-model" || got.header["x-vsr-response-path"] != "fallback" || general.hits.Load() != 1 {
					t.Fatalf("fallback response = %s, general hits=%d", got, general.hits.Load())
				}
			})
		}
	}
}

func TestStandaloneGreetingRejectsUnsupportedContent(t *testing.T) {
	frontend, backend := newGreetingGateway(t, greetingConfig(t, nil), true)
	request := greetingRequest([]any{map[string]any{"type": "text", "text": "Hi!"}, map[string]any{"type": "unknown_attachment", "data": "opaque"}})
	response := routeGreeting(t, frontend, request)
	require.Equal(t, http.StatusBadRequest, response.Code, response.Body.String())
	require.Empty(t, backend.calls)
}
