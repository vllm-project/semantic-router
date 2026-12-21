package handlers

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"slices"
	"strings"
	"time"
	"unicode"

	"github.com/vllm-project/semantic-router/dashboard/backend/recipesetup"
	modelcatalog "github.com/vllm-project/semantic-router/src/semantic-router/pkg/catalog"
)

const (
	recipeSetupProbeTimeout   = 30 * time.Second
	recipeSetupToolTokens     = 1024
	recipeSetupImageTokens    = 32
	recipeSetupToolPrompt     = "What time is it? Use the tool."
	recipeSetupImagePrompt    = "What color is this image? Answer in one word."
	recipeSetupProbeImageType = "image/png"
	// An 8x8 red PNG: large enough for every provider's image input.
	recipeSetupProbeImage = "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAAEUlEQVR42mO4qauAFTEMLQkA5qxJgY/JZAcAAAAASUVORK5CYII="
)

var recipeSetupProbeTool = map[string]any{
	"name":        "get_time",
	"description": "Return the current time.",
	"parameters":  map[string]any{"type": "object", "properties": map[string]any{}},
}

// API formats by the catalog protocol that serves them.
var recipeSetupProtocols = map[string]string{
	"chat_completions": "openai/chat-completions@1",
	"responses":        "openai/responses@1",
	"messages":         "anthropic/messages@1",
}

// apiFormatOfProtocol is the API format a catalog protocol serves, or "".
func apiFormatOfProtocol(protocol string) string {
	for format, candidate := range recipeSetupProtocols {
		if candidate == protocol {
			return format
		}
	}
	return ""
}

// recipeSetupTarget is where a test call to a connection's model goes, and
// how it authenticates, from the provider's catalog entry: never from a
// request, so test calls reach only saved connections.
func recipeSetupTarget(
	registry *modelcatalog.Registry,
	connection recipesetup.Connection,
	model, apiFormat, apiKey string,
) (modelVerificationTarget, modelDiscoveryNetworkPolicy, error) {
	provider, ok := registry.Provider(connection.Provider)
	if !ok {
		return modelVerificationTarget{}, modelDiscoveryNetworkPolicy{}, fmt.Errorf("the catalog has no provider %q", connection.Provider)
	}
	protocol, ok := recipeSetupProtocols[apiFormat]
	if !ok || !slices.Contains(provider.Protocols, protocol) {
		return modelVerificationTarget{}, modelDiscoveryNetworkPolicy{}, fmt.Errorf("%s does not serve the %s API", provider.DisplayName, apiFormat)
	}
	base, err := url.Parse(strings.TrimSpace(connection.BaseURL))
	if err != nil || base.Host == "" || (base.Scheme != "http" && base.Scheme != "https") {
		return modelVerificationTarget{}, modelDiscoveryNetworkPolicy{}, errors.New("the connection's base URL is invalid")
	}
	policy, err := modelDiscoveryNetworkPolicyForProvider(base, provider)
	if err != nil {
		return modelVerificationTarget{}, modelDiscoveryNetworkPolicy{}, err
	}
	path, err := registry.ResolveOperationPath(provider.ID, protocol, "create", base.Path)
	if err != nil {
		return modelVerificationTarget{}, modelDiscoveryNetworkPolicy{}, fmt.Errorf("%s declares no %s endpoint", provider.DisplayName, apiFormat)
	}
	endpoint := url.URL{Scheme: base.Scheme, Host: base.Host, Path: path}
	target := modelVerificationTarget{
		model:         model,
		providerModel: model,
		backend:       connection.ID,
		provider:      provider.ID,
		endpointURL:   endpoint.String(),
		dialect:       modelVerificationDialect(apiFormat),
		extraHeaders:  copyModelVerificationHeaders(provider.DefaultHeaders),
	}
	if apiKey != "" && provider.Auth.Strategy != "none" {
		target.apiKey = apiKey
		target.authHeader = provider.Auth.Header
		target.authPrefix = provider.Auth.Prefix
	}
	target.secrets = modelVerificationCredentialSecrets(target)
	return target, policy, nil
}

// runRecipeSetupProbes makes the test calls a model needs: a plain reply,
// then a tool call when its steps need tools and an image input when they
// need images. A failed reply skips the rest.
func runRecipeSetupProbes(
	ctx context.Context,
	service *modelVerificationService,
	target modelVerificationTarget,
	policy modelDiscoveryNetworkPolicy,
	needs recipesetup.Needs,
) recipesetup.TestResult {
	ctx = withModelDiscoveryNetworkPolicy(ctx, policy)
	result := recipesetup.TestResult{Model: target.providerModel}
	started := time.Now()
	answer, err := withProbeDeadline(ctx, func(probeCtx context.Context) (replyAnswer, error) {
		return runReplyProbe(probeCtx, service, target)
	})
	result.LatencyMS = time.Since(started).Milliseconds()
	if err != nil {
		result.Reply = probeFailure(err)
		return result
	}
	result.Reply = recipesetup.ProbeOutcome{OK: true}
	result.ReplyModel, result.SelectedModel = answer.model, answer.selected
	result.OK = true
	if needs.Tools {
		outcome, _ := withProbeDeadline(ctx, func(probeCtx context.Context) (recipesetup.ProbeOutcome, error) {
			return runToolProbe(probeCtx, service, target), nil
		})
		result.Tools = &outcome
		result.OK = result.OK && outcome.OK
	}
	if needs.ImageInput {
		outcome, _ := withProbeDeadline(ctx, func(probeCtx context.Context) (recipesetup.ProbeOutcome, error) {
			return runImageProbe(probeCtx, service, target), nil
		})
		result.Image = &outcome
		result.OK = result.OK && outcome.OK
	}
	return result
}

// replyAnswer is who a reply says answered: its model field, and the
// x-vsr-selected-model header a vLLM-SR gateway adds.
type replyAnswer struct {
	model    string
	selected string
}

// runReplyProbe is the plain reply test call. A gateway may answer a model it
// doesn't serve with one of its own, so the answer's names are kept.
func runReplyProbe(ctx context.Context, service *modelVerificationService, target modelVerificationTarget) (replyAnswer, error) {
	payload, err := buildModelVerificationPayload(target)
	if err != nil {
		return replyAnswer{}, modelVerificationFailure(http.StatusInternalServerError, "verification_failed", "Model verification request could not be prepared.")
	}
	body, header, err := service.exchange(ctx, target, payload)
	if err != nil {
		return replyAnswer{}, err
	}
	if content, decodeErr := decodeModelVerificationContent(body, target.dialect); decodeErr != nil || strings.TrimSpace(content) == "" {
		return replyAnswer{}, modelVerificationFailure(http.StatusBadGateway, "invalid_provider_response",
			"The provider returned no generated text for the verification query.")
	}
	var named struct {
		Model string `json:"model"`
	}
	_ = json.Unmarshal(body, &named)
	return replyAnswer{
		model:    boundedModelName(named.Model),
		selected: boundedModelName(header.Get("X-Vsr-Selected-Model")),
	}, nil
}

func boundedModelName(name string) string {
	name = strings.TrimSpace(name)
	if len(name) > maxBoundModelIDBytes || strings.ContainsFunc(name, unicode.IsControl) {
		return ""
	}
	return name
}

func withProbeDeadline[T any](ctx context.Context, probe func(context.Context) (T, error)) (T, error) {
	probeCtx, cancel := context.WithTimeout(ctx, recipeSetupProbeTimeout)
	defer cancel()
	return probe(probeCtx)
}

func probeFailure(err error) recipesetup.ProbeOutcome {
	var failure *modelVerificationError
	if errors.As(err, &failure) {
		message := failure.message
		for _, status := range []int{http.StatusUnauthorized, http.StatusForbidden} {
			if failure.code == "provider_rejected" && strings.Contains(message, fmt.Sprintf("HTTP %d", status)) {
				message = fmt.Sprintf("The source refused the key (HTTP %d): edit the connection and enter its key again.", status)
			}
		}
		return recipesetup.ProbeOutcome{Code: failure.code, Message: message}
	}
	return recipesetup.ProbeOutcome{Code: "verification_failed", Message: "The test call could not be completed."}
}

func runToolProbe(ctx context.Context, service *modelVerificationService, target modelVerificationTarget) recipesetup.ProbeOutcome {
	payload, err := json.Marshal(toolProbePayload(target))
	if err != nil {
		return recipesetup.ProbeOutcome{Code: "verification_failed", Message: "The tool call could not be prepared."}
	}
	body, err := service.post(ctx, target, payload)
	if err != nil {
		return probeFailure(err)
	}
	if !answerCallsTool(body, target.dialect) {
		return recipesetup.ProbeOutcome{Code: "no_tool_call", Message: "The model answered without calling the tool it was given."}
	}
	return recipesetup.ProbeOutcome{OK: true}
}

func runImageProbe(ctx context.Context, service *modelVerificationService, target modelVerificationTarget) recipesetup.ProbeOutcome {
	payload, err := json.Marshal(imageProbePayload(target))
	if err != nil {
		return recipesetup.ProbeOutcome{Code: "verification_failed", Message: "The image input could not be prepared."}
	}
	body, err := service.post(ctx, target, payload)
	if err != nil {
		outcome := probeFailure(err)
		if outcome.Code == "provider_rejected" {
			outcome.Message += " The model may not take image input."
		}
		return outcome
	}
	if content, decodeErr := decodeModelVerificationContent(body, target.dialect); decodeErr != nil || strings.TrimSpace(content) == "" {
		return recipesetup.ProbeOutcome{Code: "invalid_provider_response", Message: "The model returned no text for the image."}
	}
	return recipesetup.ProbeOutcome{OK: true}
}

func toolProbePayload(target modelVerificationTarget) map[string]any {
	switch target.dialect {
	case "anthropic":
		return map[string]any{
			"model":      target.providerModel,
			"max_tokens": recipeSetupToolTokens,
			"messages":   []map[string]any{{"role": "user", "content": recipeSetupToolPrompt}},
			"tools": []map[string]any{{
				"name":         recipeSetupProbeTool["name"],
				"description":  recipeSetupProbeTool["description"],
				"input_schema": recipeSetupProbeTool["parameters"],
			}},
		}
	case "responses":
		tool := map[string]any{"type": "function"}
		for key, value := range recipeSetupProbeTool {
			tool[key] = value
		}
		return map[string]any{
			"model":             target.providerModel,
			"max_output_tokens": recipeSetupToolTokens,
			"input":             recipeSetupToolPrompt,
			"tools":             []map[string]any{tool},
		}
	}
	payload := map[string]any{
		"model":    target.providerModel,
		"messages": []map[string]any{{"role": "user", "content": recipeSetupToolPrompt}},
		"tools":    []map[string]any{{"type": "function", "function": recipeSetupProbeTool}},
	}
	setChatTokenLimit(payload, target.provider, recipeSetupToolTokens)
	return payload
}

func imageProbePayload(target modelVerificationTarget) map[string]any {
	dataURL := "data:" + recipeSetupProbeImageType + ";base64," + recipeSetupProbeImage
	switch target.dialect {
	case "anthropic":
		return map[string]any{
			"model":      target.providerModel,
			"max_tokens": recipeSetupImageTokens,
			"messages": []map[string]any{{"role": "user", "content": []map[string]any{
				{"type": "image", "source": map[string]any{"type": "base64", "media_type": recipeSetupProbeImageType, "data": recipeSetupProbeImage}},
				{"type": "text", "text": recipeSetupImagePrompt},
			}}},
		}
	case "responses":
		return map[string]any{
			"model":             target.providerModel,
			"max_output_tokens": recipeSetupImageTokens,
			"input": []map[string]any{{"role": "user", "content": []map[string]any{
				{"type": "input_text", "text": recipeSetupImagePrompt},
				{"type": "input_image", "image_url": dataURL},
			}}},
		}
	}
	payload := map[string]any{
		"model": target.providerModel,
		"messages": []map[string]any{{"role": "user", "content": []map[string]any{
			{"type": "text", "text": recipeSetupImagePrompt},
			{"type": "image_url", "image_url": map[string]any{"url": dataURL}},
		}}},
	}
	setChatTokenLimit(payload, target.provider, recipeSetupImageTokens)
	return payload
}

// setChatTokenLimit names the output limit as the provider reads it: OpenAI's
// own APIs take max_completion_tokens, the rest max_tokens.
func setChatTokenLimit(payload map[string]any, provider string, tokens int) {
	if provider == "openai" || provider == "azure-openai" {
		payload["max_completion_tokens"] = tokens
		return
	}
	payload["max_tokens"] = tokens
}

// answerCallsTool reports whether an answer calls a tool, in its dialect.
func answerCallsTool(body []byte, dialect string) bool {
	switch dialect {
	case "anthropic":
		var answer struct {
			Content []struct {
				Type string `json:"type"`
			} `json:"content"`
		}
		if json.Unmarshal(body, &answer) != nil {
			return false
		}
		for _, block := range answer.Content {
			if block.Type == "tool_use" {
				return true
			}
		}
		return false
	case "responses":
		var answer struct {
			Output []struct {
				Type string `json:"type"`
			} `json:"output"`
		}
		if json.Unmarshal(body, &answer) != nil {
			return false
		}
		for _, item := range answer.Output {
			if item.Type == "function_call" {
				return true
			}
		}
		return false
	}
	var answer struct {
		Choices []struct {
			Message struct {
				ToolCalls []json.RawMessage `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
	}
	if json.Unmarshal(body, &answer) != nil || len(answer.Choices) == 0 {
		return false
	}
	return len(answer.Choices[0].Message.ToolCalls) > 0
}

// newRecipeSetupVerificationService sends test calls under the discovery
// network policy: a fresh, validated connection per call, no redirects.
func newRecipeSetupVerificationService(client *http.Client) *modelVerificationService {
	secured := secureModelDiscoveryClient(client)
	secured.Timeout = recipeSetupProbeTimeout
	return newModelVerificationService("", modelVerificationOptions{client: &secured})
}
