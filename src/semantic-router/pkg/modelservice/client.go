package modelservice

import (
	"bytes"
	"context"
	"crypto/tls"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"slices"
	"sync/atomic"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelruntime/connector"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice/api"
)

// DefaultBundleTasks is the runtime's default --max-bundle-tasks, the cap a
// client assumes until /v1/models reports the process's own. A runtime
// refuses a larger /v1/bundle request as a whole (413).
const DefaultBundleTasks = 64

// Client calls one runtime through the generated contract client.
type Client struct {
	endpoint   string
	base       string
	transport  *http.Transport
	httpClient api.HttpRequestDoer
	api        *api.ClientWithResponses
	// bundleTasks is the most tasks one /v1/bundle request to this runtime carries.
	bundleTasks  atomic.Int64
	requestBytes atomic.Int64
	// maxInputs is each served model's cap on the inputs of one surface request.
	maxInputs atomic.Pointer[map[string]int]
	// scanning holds the served models whose card reports a scan budget, the
	// only ones that take a decisions request's max_tokens and overflow.
	scanning atomic.Pointer[map[string]bool]
}

// NewClient builds a client for unix:///path, http://host:port or https://host:port.
func NewClient(endpoint string) (*Client, error) {
	return NewAttachedClient(endpoint, config.ModelDeployment{})
}

// NewAttachedClient builds a client for a runtime the Router attaches to,
// through the deployment's connection block: its auth and headers on every
// call, its tls for an https endpoint, and timeout_ms for each call.
func NewAttachedClient(endpoint string, connection config.ModelDeployment) (*Client, error) {
	var tlsConfig *tls.Config
	if connection.TLS != nil {
		var err error
		if tlsConfig, err = connection.TLS.ClientConfig(); err != nil {
			return nil, err
		}
	}
	base, httpClient, err := newHTTPClient(endpoint, tlsConfig)
	if err != nil {
		return nil, err
	}
	transport, _ := httpClient.Transport.(*http.Transport)
	if connection.Auth != nil || len(connection.Headers) > 0 {
		httpClient.Transport = authorizingTransport{next: httpClient.Transport, authorize: connector.DeploymentAuthorizer(connection.Auth, connection.Headers, nil)}
	}
	if connection.TimeoutMs > 0 {
		httpClient.Timeout = time.Duration(connection.TimeoutMs) * time.Millisecond
	}
	httpClient.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	physical := budgetTransport{next: httpClient}
	generated, err := api.NewClientWithResponses(base, api.WithHTTPClient(physical))
	if err != nil {
		return nil, err
	}
	client := &Client{endpoint: endpoint, base: base, transport: transport, httpClient: physical, api: generated}
	client.bundleTasks.Store(DefaultBundleTasks)
	return client, nil
}

// Endpoint is the address the client calls.
func (c *Client) Endpoint() string { return c.endpoint }

// Close releases idle connections owned by this client. In-flight requests
// remain governed by their contexts.
func (c *Client) Close() error {
	if c != nil && c.transport != nil {
		c.transport.CloseIdleConnections()
	}
	return nil
}

// Ready reports whether the runtime answers /health with 200.
func (c *Client) Ready(ctx context.Context) (bool, string, error) {
	response, err := c.api.GetHealthWithResponse(ctx)
	if err != nil {
		return false, "", fmt.Errorf("%w: %w", ErrFailed, err)
	}
	status := ""
	for _, health := range []*api.Health{response.JSON200, response.JSON503} {
		if health != nil {
			status = string(health.Status)
		}
	}
	return response.StatusCode() == http.StatusOK, status, nil
}

// Models returns the runtime's model descriptions and records the bundle cap
// and the per-model input caps the process reports.
func (c *Client) Models(ctx context.Context) ([]api.ModelCard, error) {
	response, err := c.api.ListModelsWithResponse(ctx)
	if err != nil {
		return nil, fmt.Errorf("%w: %w", ErrFailed, err)
	}
	if response.JSON200 == nil {
		return nil, fmt.Errorf("%w: /v1/models returned %s", ErrFailed, response.Status())
	}
	if limit := response.JSON200.Limits.MaxBundleTasks; limit > 0 {
		c.bundleTasks.Store(int64(limit))
	}
	c.requestBytes.Store(int64(response.JSON200.Limits.MaxRequestBytes))
	inputs := make(map[string]int, len(response.JSON200.Data))
	scanning := make(map[string]bool, len(response.JSON200.Data))
	for _, card := range response.JSON200.Data {
		if card.Limits != nil && card.Limits.MaxInputs != nil {
			inputs[card.Id] = *card.Limits.MaxInputs
		}
		scanning[card.Id] = card.Limits != nil && deref(card.Limits.MaxScanTokens) > 0
	}
	c.maxInputs.Store(&inputs)
	c.scanning.Store(&scanning)
	return response.JSON200.Data, nil
}

// boundedRead is the request a model without a scan budget takes: it reads one
// bounded input whatever the caller asks, so neither option goes.
func boundedRead(request Request) Request {
	request.MaxTokens = 0
	questions := make([]Question, len(request.Questions))
	for index, question := range request.Questions {
		question.Truncate = false
		questions[index] = question
	}
	request.Questions = questions
	return request
}

// scans reports whether the served model a request names (the only model when
// it names none) has a scan budget, as its card last reported.
func (c *Client) scans(model string) bool {
	scanning := c.scanning.Load()
	if scanning == nil {
		return false
	}
	if model == "" && len(*scanning) == 1 {
		for _, scans := range *scanning {
			return scans
		}
	}
	return (*scanning)[model]
}

// inputCap is the input cap of the served model a request names (the only
// model when it names none), or 0 when the runtime has not reported one.
func (c *Client) inputCap(model *string) int {
	inputs := c.maxInputs.Load()
	if inputs == nil {
		return 0
	}
	if model != nil {
		return (*inputs)[*model]
	}
	if len(*inputs) == 1 {
		for _, limit := range *inputs {
			return limit
		}
	}
	return 0
}

// Decide sends every question in one /v1/decisions call, inside the
// context's bundle when there is one. The context deadline is also sent as
// options.deadline_ms so the runtime drops work it cannot start in time.
func (c *Client) Decide(ctx context.Context, request Request) (Response, error) {
	response, _, err := c.decide(ctx, request, nil, "")
	return response, err
}

// decide is Decide with the served model's result cache for a bundled call:
// the bundle may answer it together with other calls, so its flush looks up
// and stores the call the runtime actually answers. The timing is that of the
// exchange that carried the call.
func (c *Client) decide(ctx context.Context, request Request, cache *resultCache, deployment string) (Response, exchangeTiming, error) {
	if !c.scans(request.Model) {
		request = boundedRead(request)
	}
	body, err := encodeDecisionRequest(ctx, request)
	if err != nil {
		return Response{}, exchangeTiming{}, err
	}
	if bundle := bundleFrom(ctx); bundle != nil {
		return bundle.decide(ctx, c, &decisionCall{request: request, cache: cache, deployment: deployment}, body)
	}
	result, timing, err := c.exchange(ctx, api.BundleTask{Decisions: &body})
	if err != nil {
		return Response{}, timing, err
	}
	if result.Decisions == nil {
		return Response{}, timing, fmt.Errorf("%w: missing decision response body", ErrFailed)
	}
	return decodeResponse(*result.Decisions, request.Questions), timing, nil
}

func encodeDecisionRequest(ctx context.Context, request Request) (api.DecisionRequest, error) {
	deadline, err := remainingMillis(ctx)
	if err != nil {
		return api.DecisionRequest{}, err
	}
	var state interface{} = request.State
	if request.Parts != nil {
		state = request.Parts
	}
	body := api.DecisionRequest{
		Model:     optionalString(request.Model),
		State:     state,
		Questions: make(map[string]api.Question, len(request.Questions)),
		Options:   &api.RequestOptions{DeadlineMs: deadline},
	}
	if len(request.Images) > 0 {
		images := slices.Clone(request.Images)
		body.Images = &images
	}
	if len(request.Videos) > 0 {
		videos := slices.Clone(request.Videos)
		body.Videos = &videos
	}
	if request.MaxTokens > 0 {
		body.Options.MaxTokens = &request.MaxTokens
	}
	for _, question := range request.Questions {
		body.Questions[question.ID] = encodeQuestion(question)
	}
	return body, nil
}

// labelCriteria encodes Set and Span labels as the criteria object in label
// order: a label's position is part of the question the model reads.
type labelCriteria []Choice

func (labels labelCriteria) MarshalJSON() ([]byte, error) {
	var buffer bytes.Buffer
	buffer.WriteByte('{')
	for index, label := range labels {
		if index > 0 {
			buffer.WriteByte(',')
		}
		key, err := json.Marshal(label.Key)
		if err != nil {
			return nil, err
		}
		buffer.Write(key)
		buffer.WriteByte(':')
		if label.Description == "" {
			buffer.WriteString("null")
			continue
		}
		description, err := json.Marshal(label.Description)
		if err != nil {
			return nil, err
		}
		buffer.Write(description)
	}
	buffer.WriteByte('}')
	return buffer.Bytes(), nil
}

func encodeQuestion(question Question) api.Question {
	if question.Preset != "" {
		preset := question.Preset
		encoded := api.Question{Preset: &preset, Threshold: question.Threshold}
		if question.RequireFullInput {
			required := true
			encoded.RequireFullInput = &required
		}
		if question.Truncate {
			overflow := api.QuestionOverflowTruncate
			encoded.Overflow = &overflow
		}
		return encoded
	}
	questionType := question.Type
	var instructions interface{} = question.Instructions
	encoded := api.Question{Type: &questionType, Instructions: &instructions, Threshold: question.Threshold}
	if question.RequireFullInput {
		required := true
		encoded.RequireFullInput = &required
	}
	if question.DecisionAdapter {
		adapter := true
		encoded.DecisionAdapter = &adapter
	}
	if len(question.Labels) > 0 {
		var criteria interface{} = labelCriteria(question.Labels)
		encoded.Criteria = &criteria
	}
	if question.Head != "" {
		head := api.QuestionHead(question.Head)
		encoded.Head = &head
	}
	if question.Truncate {
		overflow := api.QuestionOverflowTruncate
		encoded.Overflow = &overflow
	}
	if len(question.Choices) > 0 {
		choices := make([]api.ChoiceOption, len(question.Choices))
		for index, choice := range question.Choices {
			choices[index] = api.ChoiceOption{Key: choice.Key}
			if choice.Description != "" {
				var description interface{} = choice.Description
				choices[index].Description = &description
			}
		}
		encoded.Choices = &choices
	}
	if len(question.Levels) > 0 {
		levels := make([]interface{}, len(question.Levels))
		for index, level := range question.Levels {
			levels[index] = level
		}
		encoded.Levels = &levels
	}
	return encoded
}

// decodeResponse reads one answer per asked question. A Set question has no
// entry in answers: its labels come from sets (the per-label Noul answers
// under "<id>.<label>" repeat them), and a Span answer adds its spans to the
// Noul the runtime reports for it.
func decodeResponse(body api.DecisionResponse, questions []Question) Response {
	decoded := Response{Model: body.Model, Answers: make(map[string]Answer, len(questions)), InputTokens: body.Usage.InputTokens}
	for _, question := range questions {
		if answer, ok := decodeQuestionAnswer(body, question); ok {
			answer = requireInputCoverage(question, answer)
			decoded.Answers[question.ID] = answer
		}
	}
	return checkAnswers(questions, decoded)
}

func decodeQuestionAnswer(body api.DecisionResponse, question Question) (Answer, bool) {
	id := question.ID
	answer, answered := body.Answers[id]
	if answered && answer.Error != nil {
		return decodeAnswer(answer), true
	}
	threshold, _ := lookup(body.Thresholds, id)
	if set, ok := lookup(body.Sets, id); ok {
		decoded := Answer{Type: "set", Probabilities: set.Probabilities, Selected: set.Selected, Threshold: threshold}
		if set.InputCoverage != nil {
			decoded.InputCoverage = string(*set.InputCoverage)
		}
		return checkedAnswer(decoded), true
	}
	if spans, ok := lookup(body.Spans, id); ok && answered {
		decoded := decodeAnswer(answer)
		decoded.Type = "span"
		if decoded.Error != "" {
			return decoded, true
		}
		decoded.Spans, decoded.Head, decoded.Threshold = spans, lookupString(body.SpanHeads, id), threshold
		return checkedAnswer(decoded), true
	}
	if !answered {
		return Answer{}, false
	}
	if question.Type == "set" || question.Type == "span" {
		return Answer{Type: question.Type, Error: "invalid_model_output"}, true
	}
	return decodeAnswer(answer), true
}

func lookup[T any](values *map[string]T, key string) (T, bool) {
	var zero T
	if values == nil {
		return zero, false
	}
	value, ok := (*values)[key]
	return value, ok
}

func lookupString(values *map[string]string, key string) string {
	value, _ := lookup(values, key)
	return value
}

func decodeAnswer(answer api.Answer) Answer {
	decoded := Answer{}
	if answer.InputCoverage != nil {
		decoded.InputCoverage = string(*answer.InputCoverage)
	}
	if answer.Type != nil {
		decoded.Type = *answer.Type
	}
	if answer.Error != nil {
		decoded.Error = string(*answer.Error)
		return decoded
	}
	// Missing scalar values are unknown evidence, never Go's zero/false.
	switch decoded.Type {
	case "noul":
		if answer.Noul == nil {
			return Answer{Type: decoded.Type, Error: "missing_answer_value"}
		}
	case "score":
		if answer.Score == nil {
			return Answer{Type: decoded.Type, Error: "missing_answer_value"}
		}
	case "choice":
		if answer.Choice == nil || *answer.Choice == "" {
			return Answer{Type: decoded.Type, Error: "missing_answer_value"}
		}
	default:
		return Answer{Type: decoded.Type, Error: "invalid_model_output"}
	}
	if answer.Choice != nil {
		decoded.Choice = *answer.Choice
	}
	if answer.Noul != nil {
		decoded.Noul = *answer.Noul
	}
	if answer.Score != nil {
		decoded.Score = *answer.Score
	}
	if answer.Confidence != nil {
		decoded.Confidence = *answer.Confidence
	}
	if answer.Probabilities != nil {
		decoded.Probabilities = *answer.Probabilities
	}
	return checkedAnswer(decoded)
}

// checkedAnswer rejects non-finite numbers and confidence or probabilities
// outside [0, 1], including answers whose type comes from a model preset.
func checkedAnswer(answer Answer) Answer {
	if !validAnswerNumbers(answer) {
		return Answer{Type: answer.Type, Error: "invalid_model_output"}
	}
	return answer
}

func validAnswerNumbers(answer Answer) bool {
	probabilities := []float64{answer.Confidence}
	finiteOnly := []float64{answer.Score, answer.Threshold}
	if answer.Type == "span" {
		probabilities = append(probabilities, answer.Noul)
	} else {
		finiteOnly = append(finiteOnly, answer.Noul)
	}
	for _, probability := range answer.Probabilities {
		probabilities = append(probabilities, probability)
	}
	for _, span := range answer.Spans {
		probabilities = append(probabilities, span.Probability)
	}
	for _, probability := range probabilities {
		if math.IsNaN(probability) || math.IsInf(probability, 0) || probability < 0 || probability > 1 {
			return false
		}
	}
	for _, value := range finiteOnly {
		if math.IsNaN(value) || math.IsInf(value, 0) {
			return false
		}
	}
	return true
}
