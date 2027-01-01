package handlers

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
)

var errModelVerificationResponseTooLarge = errors.New("provider response exceeded the size limit")

func (service *modelVerificationService) call(ctx context.Context, target modelVerificationTarget) (string, error) {
	payload, err := buildModelVerificationPayload(target)
	if err != nil {
		return "", modelVerificationFailure(http.StatusInternalServerError, "verification_failed", "Model verification request could not be prepared.")
	}
	body, err := service.post(ctx, target, payload)
	if err != nil {
		return "", err
	}
	content, err := decodeModelVerificationContent(body, target.dialect)
	if err != nil || strings.TrimSpace(content) == "" {
		return "", modelVerificationFailure(
			http.StatusBadGateway,
			"invalid_provider_response",
			"The provider returned no generated text for the verification query.",
		)
	}
	return redactModelVerificationSecrets(content, target.secrets...), nil
}

// post sends one inference request to target and returns the body of its
// successful answer.
func (service *modelVerificationService) post(ctx context.Context, target modelVerificationTarget, payload []byte) ([]byte, error) {
	body, _, err := service.exchange(ctx, target, payload)
	return body, err
}

// exchange is post with the answer's headers.
func (service *modelVerificationService) exchange(ctx context.Context, target modelVerificationTarget, payload []byte) ([]byte, http.Header, error) {
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, target.endpointURL, bytes.NewReader(payload))
	if err != nil {
		return nil, nil, modelVerificationFailure(http.StatusUnprocessableEntity, "backend_invalid", "The configured provider backend URL is invalid.")
	}
	request.Header.Set("Content-Type", "application/json")
	request.Header.Set("Accept", "application/json")
	for key, value := range target.extraHeaders {
		if modelVerificationHeaderAllowed(key) {
			request.Header.Set(key, value)
		}
	}
	if target.apiKey != "" && modelVerificationHeaderAllowed(target.authHeader) {
		value := target.apiKey
		if strings.TrimSpace(target.authPrefix) != "" {
			value = strings.TrimSpace(target.authPrefix) + " " + value
		}
		request.Header.Set(target.authHeader, value)
	}
	response, err := service.client.Do(request)
	if err != nil {
		if errors.Is(ctx.Err(), context.DeadlineExceeded) || errors.Is(err, context.DeadlineExceeded) {
			return nil, nil, modelVerificationFailure(
				http.StatusGatewayTimeout,
				"verification_timeout",
				"Model inference timed out before a generation response was received.",
			)
		}
		return nil, nil, modelVerificationFailure(
			http.StatusBadGateway,
			"provider_unreachable",
			"The provider inference request failed before a generation response was received.",
		)
	}
	defer func() { _ = response.Body.Close() }()
	if response.StatusCode < http.StatusOK || response.StatusCode >= http.StatusMultipleChoices {
		return nil, nil, modelVerificationFailure(
			http.StatusBadGateway,
			"provider_rejected",
			fmt.Sprintf("Provider inference returned HTTP %d.", response.StatusCode),
		)
	}
	body, err := readBoundedModelVerificationResponse(response.Body)
	if err != nil {
		if errors.Is(err, errModelVerificationResponseTooLarge) {
			return nil, nil, modelVerificationFailure(http.StatusBadGateway, "response_too_large", "The provider returned an oversized verification response.")
		}
		return nil, nil, modelVerificationFailure(http.StatusBadGateway, "invalid_provider_response", "The provider verification response could not be read.")
	}
	return body, response.Header, nil
}

func buildModelVerificationPayload(target modelVerificationTarget) ([]byte, error) {
	if target.dialect == "responses" {
		return json.Marshal(struct {
			Model           string `json:"model"`
			Input           string `json:"input"`
			Stream          bool   `json:"stream"`
			MaxOutputTokens int    `json:"max_output_tokens"`
		}{
			Model:           target.providerModel,
			Input:           modelVerificationPrompt,
			Stream:          false,
			MaxOutputTokens: modelVerificationMaxTokens,
		})
	}
	if target.dialect == "anthropic" {
		return json.Marshal(struct {
			Model     string `json:"model"`
			MaxTokens int    `json:"max_tokens"`
			Stream    bool   `json:"stream"`
			Messages  []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"messages"`
		}{
			Model:     target.providerModel,
			MaxTokens: modelVerificationMaxTokens,
			Stream:    false,
			Messages: []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			}{{Role: "user", Content: modelVerificationPrompt}},
		})
	}
	payload := struct {
		Model               string              `json:"model"`
		Messages            []openAIChatMessage `json:"messages"`
		Stream              bool                `json:"stream"`
		MaxTokens           int                 `json:"max_tokens,omitempty"`
		MaxCompletionTokens int                 `json:"max_completion_tokens,omitempty"`
	}{
		Model:    target.providerModel,
		Messages: []openAIChatMessage{{Role: "user", Content: modelVerificationPrompt}},
		Stream:   false,
	}
	if target.provider == "openai" || target.provider == "azure-openai" {
		payload.MaxCompletionTokens = modelVerificationMaxTokens
	} else {
		payload.MaxTokens = modelVerificationMaxTokens
	}
	return json.Marshal(payload)
}

func readBoundedModelVerificationResponse(reader io.Reader) ([]byte, error) {
	body, err := io.ReadAll(io.LimitReader(reader, modelVerificationMaxResponseBytes+1))
	if err != nil {
		return nil, err
	}
	if len(body) > modelVerificationMaxResponseBytes {
		return nil, errModelVerificationResponseTooLarge
	}
	return body, nil
}

func decodeModelVerificationContent(body []byte, dialect string) (string, error) {
	if dialect == "responses" {
		return decodeResponsesVerificationContent(body)
	}
	if dialect == "anthropic" {
		var response struct {
			Content []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
		}
		if err := json.Unmarshal(body, &response); err != nil {
			return "", err
		}
		parts := make([]string, 0, len(response.Content))
		for _, part := range response.Content {
			if part.Type == "text" && strings.TrimSpace(part.Text) != "" {
				parts = append(parts, strings.TrimSpace(part.Text))
			}
		}
		return strings.Join(parts, " "), nil
	}
	var response struct {
		Choices []struct {
			Message struct {
				Content          json.RawMessage `json:"content"`
				Reasoning        json.RawMessage `json:"reasoning"`
				ReasoningContent json.RawMessage `json:"reasoning_content"`
			} `json:"message"`
			Text string `json:"text"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(body, &response); err != nil {
		return "", err
	}
	if len(response.Choices) == 0 {
		return "", errors.New("response has no choices")
	}
	content := extractOpenAIChatContent(response.Choices[0].Message.Content)
	if content == "" {
		content = strings.TrimSpace(response.Choices[0].Text)
	}
	if content == "" && (extractOpenAIChatContent(response.Choices[0].Message.Reasoning) != "" ||
		extractOpenAIChatContent(response.Choices[0].Message.ReasoningContent) != "") {
		return "Inference responded successfully.", nil
	}
	return content, nil
}

func decodeResponsesVerificationContent(body []byte) (string, error) {
	var response struct {
		OutputText string `json:"output_text"`
		Output     []struct {
			Type    string `json:"type"`
			Content []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
		} `json:"output"`
	}
	if err := json.Unmarshal(body, &response); err != nil {
		return "", err
	}
	if content := strings.TrimSpace(response.OutputText); content != "" {
		return content, nil
	}
	parts := make([]string, 0, len(response.Output))
	for _, item := range response.Output {
		for _, content := range item.Content {
			if content.Type == "output_text" && strings.TrimSpace(content.Text) != "" {
				parts = append(parts, strings.TrimSpace(content.Text))
			}
		}
	}
	if len(parts) > 0 {
		return strings.Join(parts, " "), nil
	}
	if len(response.Output) > 0 {
		// A reasoning-only or tool-only Responses result still proves that the
		// configured inference endpoint accepted and executed the request. Do
		// not surface private reasoning or tool arguments in verification UI.
		return "Inference responded successfully.", nil
	}
	return "", errors.New("response has no output")
}
