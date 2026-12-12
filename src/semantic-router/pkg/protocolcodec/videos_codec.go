package protocolcodec

import (
	"bytes"
	"encoding/json"
	"fmt"
	"mime/multipart"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// VideosCodec is the OpenAI Videos job dialect. It retains only the request,
// job, and delete fields modelled below; provider-only response fields are
// dropped exactly as ImagesCodec drops revised_prompt and url.
type VideosCodec struct{}

func (VideosCodec) Format() llmprotocol.WireFormat { return llmprotocol.OpenAIVideosV1 }
func (VideosCodec) Stateless() bool                { return true }
func (VideosCodec) Capabilities() llmprotocol.CapabilitySet {
	return llmprotocol.Capabilities(llmprotocol.CapabilityText, llmprotocol.CapabilityVideoGeneration)
}

type videosRequestWire struct {
	Model     string  `json:"model,omitempty"`
	Prompt    string  `json:"prompt,omitempty"`
	Seconds   string  `json:"seconds,omitempty"`
	Size      string  `json:"size,omitempty"`
	Width     int64   `json:"width,omitempty"`
	Height    int64   `json:"height,omitempty"`
	FPS       float64 `json:"fps,omitempty"`
	NumFrames int64   `json:"num_frames,omitempty"`
	Quality   string  `json:"quality,omitempty"`
}

type videosResponseWire struct {
	ID          string           `json:"id,omitempty"`
	Object      string           `json:"object,omitempty"`
	Status      string           `json:"status,omitempty"`
	Model       string           `json:"model,omitempty"`
	Prompt      string           `json:"prompt,omitempty"`
	RemixedFrom string           `json:"remixed_from_video_id,omitempty"`
	Progress    *int64           `json:"progress,omitempty"`
	Seconds     string           `json:"seconds,omitempty"`
	Size        string           `json:"size,omitempty"`
	CreatedAt   *int64           `json:"created_at,omitempty"`
	CompletedAt *int64           `json:"completed_at,omitempty"`
	ExpiresAt   *int64           `json:"expires_at,omitempty"`
	Deleted     bool             `json:"deleted,omitempty"`
	Error       *videosErrorWire `json:"error,omitempty"`
}

type videosErrorWire struct {
	Code    string `json:"code,omitempty"`
	Message string `json:"message"`
}

func (VideosCodec) DecodeRequest(body []byte, policy llmprotocol.Policy) (llmprotocol.Request, llmprotocol.Envelope, llmprotocol.Diagnostics, error) {
	wire, err := decodeVideosCreateWire(body)
	if err != nil {
		return llmprotocol.Request{}, llmprotocol.Envelope{}, nil, invalidVideoRequest(err)
	}
	if wire.Model == "" {
		return llmprotocol.Request{}, llmprotocol.Envelope{}, nil, invalidVideoRequest(fmt.Errorf("videos model is required"))
	}
	request := llmprotocol.Request{
		Generation: 1,
		Model:      wire.Model,
		VideoGeneration: &llmprotocol.VideoGenerationOptions{
			Prompt: wire.Prompt, Model: wire.Model, Seconds: wire.Seconds, Size: wire.Size,
			Width: wire.Width, Height: wire.Height, FPS: wire.FPS, NumFrames: wire.NumFrames,
			Quality: wire.Quality,
		},
	}
	if wire.Prompt != "" {
		request.Messages = []llmprotocol.Message{{
			Role:    llmprotocol.RoleUser,
			Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: wire.Prompt}},
		}}
	}
	// The create body goes upstream as the client wrote it: the SDK sends a
	// form, not JSON, and a provider's own members must survive. A plugin that
	// rewrites the request bumps its generation, which stops the replay.
	return request, llmprotocol.Envelope{
		Format: llmprotocol.OpenAIVideosV1, Generation: 1, Request: append([]byte(nil), body...),
	}, nil, nil
}

// decodeVideosCreateWire reads a create body in either shape the OpenAI
// contract allows: JSON, or the multipart form the SDKs send.
func decodeVideosCreateWire(body []byte) (videosRequestWire, error) {
	if !videosMultipartBody(body) {
		var wire videosRequestWire
		if err := json.Unmarshal(body, &wire); err != nil {
			return videosRequestWire{}, err
		}
		return wire, nil
	}
	boundary, err := videosMultipartBoundary(body)
	if err != nil {
		return videosRequestWire{}, err
	}
	form, err := multipart.NewReader(bytes.NewReader(body), boundary).ReadForm(int64(len(body)))
	if err != nil {
		return videosRequestWire{}, err
	}
	defer form.RemoveAll()
	field := func(name string) string {
		if values := form.Value[name]; len(values) > 0 {
			return values[0]
		}
		return ""
	}
	return videosRequestWire{
		Model: field("model"), Prompt: field("prompt"), Seconds: field("seconds"),
		Size: field("size"),
	}, nil
}

func videosMultipartBody(body []byte) bool {
	trimmed := bytes.TrimLeft(body, " \t\r\n")
	return bytes.HasPrefix(trimmed, []byte("--"))
}

// videosMultipartBoundary reads the delimiter from the body's own first line,
// so the decoder needs no request header to read the form.
func videosMultipartBoundary(body []byte) (string, error) {
	line, _, _ := bytes.Cut(bytes.TrimLeft(body, " \t\r\n"), []byte("\n"))
	boundary := strings.TrimSpace(string(line))
	boundary, ok := strings.CutPrefix(boundary, "--")
	if !ok || boundary == "" || strings.HasSuffix(boundary, "--") {
		return "", fmt.Errorf("videos create body is not a multipart form")
	}
	return boundary, nil
}

func (VideosCodec) EncodeRequest(request llmprotocol.Request, envelope llmprotocol.Envelope, policy llmprotocol.Policy) ([]byte, llmprotocol.Diagnostics, error) {
	options := request.VideoGeneration
	if options == nil {
		return nil, nil, unsupportedDownstreamTranslation(fmt.Errorf("videos wire requires a video-generation request"))
	}
	if envelope.CanReplay(llmprotocol.OpenAIVideosV1, request.Generation, policy, false) {
		return append([]byte(nil), envelope.Request...), nil, nil
	}
	prompt := options.Prompt
	if text, ok := lastUserMessageText(request); ok {
		// The routing projection of the prompt is authoritative: a plugin that
		// rewrites the user turn must reach the backend, not the original, and
		// an emptied turn is a rewrite too.
		prompt = text
	}
	wire := videosRequestWire{
		Model: request.Model, Prompt: prompt, Seconds: options.Seconds, Size: options.Size,
		Width: options.Width, Height: options.Height, FPS: options.FPS, NumFrames: options.NumFrames,
		Quality: options.Quality,
	}
	body, err := json.Marshal(wire)
	if err != nil {
		return nil, nil, fmt.Errorf("encode videos request: %w", err)
	}
	return body, nil, nil
}

func (VideosCodec) DecodeResponse(body []byte, _ llmprotocol.Policy) (llmprotocol.Response, llmprotocol.Envelope, llmprotocol.Diagnostics, error) {
	var wire videosResponseWire
	if err := json.Unmarshal(body, &wire); err != nil {
		return llmprotocol.Response{}, llmprotocol.Envelope{}, nil, invalidUpstreamResponse(err)
	}
	if wire.Error != nil && wire.ID == "" && wire.Status == "" && !wire.Deleted {
		return llmprotocol.Response{}, llmprotocol.Envelope{}, nil, invalidUpstreamResponse(fmt.Errorf("videos upstream error: %s", wire.Error.Message))
	}
	status := llmprotocol.VideoGenerationStatus(wire.Status)
	if wire.Deleted {
		status = llmprotocol.VideoGenerationCompleted
	} else if !llmprotocol.ValidVideoGenerationStatus(status) {
		return llmprotocol.Response{}, llmprotocol.Envelope{}, nil, invalidUpstreamResponse(fmt.Errorf("videos response status %q is invalid", wire.Status))
	}
	video := &llmprotocol.GeneratedVideo{
		ID: wire.ID, Model: wire.Model, Prompt: wire.Prompt, RemixedFromVideoID: wire.RemixedFrom,
		Status: status, Progress: wire.Progress, Seconds: wire.Seconds, Size: wire.Size,
		CreatedAt: videosTime(wire.CreatedAt), CompletedAt: videosTime(wire.CompletedAt), ExpiresAt: videosTime(wire.ExpiresAt),
		Deleted: wire.Deleted,
	}
	if wire.Error != nil {
		code := wire.Error.Code
		if code == "" {
			code = "video_generation_failed"
		}
		video.Err = llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, code, wire.Error.Message, nil)
	}
	response := llmprotocol.Response{
		Generation: 1,
		ID:         llmprotocol.StableID("videos-response", wire.ID),
		Usage:      llmprotocol.Usage{State: llmprotocol.UsageUnavailable},
		Output: []llmprotocol.OutputItem{{
			ID:   llmprotocol.StableID("videos-output", wire.ID),
			Role: llmprotocol.RoleAssistant,
			Content: []llmprotocol.Content{{
				Kind:           llmprotocol.ContentGeneratedVideo,
				GeneratedVideo: video,
			}},
		}},
	}
	if video.CreatedAt != nil {
		response.CreatedAt = *video.CreatedAt
	}
	return response, llmprotocol.Envelope{}, nil, nil
}

func (VideosCodec) EncodeResponse(response llmprotocol.Response, _ llmprotocol.Envelope, _ llmprotocol.Policy) ([]byte, llmprotocol.Diagnostics, error) {
	var video *llmprotocol.GeneratedVideo
	for _, item := range response.Output {
		for _, content := range item.Content {
			if content.Kind == llmprotocol.ContentGeneratedVideo && content.GeneratedVideo != nil {
				video = content.GeneratedVideo
				break
			}
		}
		if video != nil {
			break
		}
	}
	if video == nil {
		return nil, nil, unsupportedDownstreamTranslation(fmt.Errorf("videos response contains no generated video"))
	}
	// A delete answers with the removed id and nothing else; a job object keeps
	// its lifecycle fields.
	wire := videosResponseWire{
		ID: video.ID, Object: "video", Deleted: video.Deleted,
		Model: video.Model, Prompt: video.Prompt, RemixedFrom: video.RemixedFromVideoID,
	}
	if !video.Deleted {
		wire.Status = string(video.Status)
		wire.Progress, wire.Seconds, wire.Size = video.Progress, video.Seconds, video.Size
		wire.CreatedAt, wire.CompletedAt, wire.ExpiresAt = videosUnix(video.CreatedAt), videosUnix(video.CompletedAt), videosUnix(video.ExpiresAt)
		if video.Err != nil {
			wire.Error = &videosErrorWire{Code: video.Err.Code, Message: video.Err.Message}
		}
	} else {
		wire.Object = "video.deleted"
	}
	body, err := json.Marshal(wire)
	if err != nil {
		return nil, nil, fmt.Errorf("encode videos response: %w", err)
	}
	return body, nil, nil
}

// Transport errors keep the OpenAI framing: their type names the failure, so a
// client still retries a rate limit and never treats a server error as a bad
// request.
func (VideosCodec) DecodeTransportError(body []byte, policy llmprotocol.Policy) (llmprotocol.TransportError, llmprotocol.Diagnostics, error) {
	transportError, diagnostics, err := decodeOpenAITransportError(body, policy, llmprotocol.OpenAIVideosV1)
	if err == nil {
		return transportError, diagnostics, nil
	}
	// A provider may frame the failure without the type the OpenAI decoder
	// requires; its message and code still beat a generic error.
	return lenientVideosTransportError(body, err)
}

// lenientVideosTransportError keeps a provider's own message and code from a
// body the strict decoder refused.
func lenientVideosTransportError(body []byte, strictErr error) (llmprotocol.TransportError, llmprotocol.Diagnostics, error) {
	var wire struct {
		Error *struct {
			Message string          `json:"message"`
			Code    openAIErrorCode `json:"code"`
		} `json:"error"`
	}
	if len(bytes.TrimSpace(body)) == 0 || json.Unmarshal(body, &wire) != nil || wire.Error == nil ||
		wire.Error.Message == "" {
		return llmprotocol.TransportError{}, nil, strictErr
	}
	code := string(wire.Error.Code)
	if code == "" {
		code = "invalid_upstream_error"
	}
	return llmprotocol.TransportError{Error: llmprotocol.NewError(
		llmprotocol.ErrorUpstreamUnavailable, code, wire.Error.Message, nil,
	)}, nil, nil
}

func (VideosCodec) EncodeTransportError(err llmprotocol.TransportError) []byte {
	return encodeOpenAITransportError(err)
}

func (VideosCodec) NewDecoder(_ llmprotocol.StreamContext, _ llmprotocol.Policy) llmprotocol.StreamDecoder {
	return videosStreamUnsupportedDecoder{}
}

func (VideosCodec) NewEncoder(_ llmprotocol.StreamContext, _ llmprotocol.Policy) llmprotocol.StreamEncoder {
	return videosStreamUnsupportedEncoder{}
}

type (
	videosStreamUnsupportedDecoder struct{}
	videosStreamUnsupportedEncoder struct{}
)

func (videosStreamUnsupportedDecoder) Push([]byte) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	return nil, nil, fmt.Errorf("videos wire does not support streaming")
}

func (videosStreamUnsupportedDecoder) Finalize(error) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	return nil, nil, fmt.Errorf("videos wire does not support streaming")
}

func (videosStreamUnsupportedEncoder) Push(llmprotocol.Event) ([][]byte, llmprotocol.Diagnostics, error) {
	return nil, nil, fmt.Errorf("videos wire does not support streaming")
}

func (videosStreamUnsupportedEncoder) Finalize(error) ([][]byte, llmprotocol.Diagnostics, error) {
	return nil, nil, fmt.Errorf("videos wire does not support streaming")
}

// lastUserMessageText returns the last user message's text and whether such a
// message exists. An emptied user turn answers ("", true): the turn is the
// routing projection, and a plugin that removed its text removed the prompt.
func lastUserMessageText(request llmprotocol.Request) (string, bool) {
	for index := len(request.Messages) - 1; index >= 0; index-- {
		message := request.Messages[index]
		if message.Role != llmprotocol.RoleUser {
			continue
		}
		var parts []string
		for _, content := range message.Content {
			if content.Kind == llmprotocol.ContentText {
				parts = append(parts, content.Text)
			}
		}
		return strings.Join(parts, " "), true
	}
	return "", false
}

func invalidVideoRequest(cause error) error {
	return llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_video_request", cause.Error(), cause)
}

func videosTime(value *int64) *time.Time {
	if value == nil {
		return nil
	}
	parsed := time.Unix(*value, 0)
	return &parsed
}

func videosUnix(value *time.Time) *int64 {
	if value == nil {
		return nil
	}
	unix := value.Unix()
	return &unix
}
