package protocolcodec

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"mime/multipart"
	"net/textproto"
	"strconv"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// ImageEditsMultipartBoundary is the fixed RFC 2046 boundary written by
// ImageEditsCodec.EncodeRequest so extproc can set the matching Content-Type
// header on the upstream /v1/images/edits dispatch without reparsing the body.
const ImageEditsMultipartBoundary = "vsr-image-edit-boundary-9f3a7c"

// ImageEditsCodec is the OpenAI-compatible image-editing multipart dialect
// (POST /v1/images/edits) exposed by diffusion edit servers such as vLLM-Omni
// (Qwen-Image-Edit). It encodes a neutral request carrying one or more input
// images plus a user instruction into multipart/form-data, and decodes the
// standard {created, data:[{b64_json}]} reply back into ContentGeneratedImage.
type ImageEditsCodec struct{}

func (ImageEditsCodec) Format() llmprotocol.WireFormat { return llmprotocol.OpenAIImageEditsV1 }
func (ImageEditsCodec) Stateless() bool                { return true }
func (ImageEditsCodec) Capabilities() llmprotocol.CapabilitySet {
	return llmprotocol.Capabilities(
		llmprotocol.CapabilityText,
		llmprotocol.CapabilityImageInput,
		llmprotocol.CapabilityImageGeneration,
		llmprotocol.CapabilityTools,
		llmprotocol.CapabilityMultipleCandidates,
	)
}

type imageEditJSONRequestWire struct {
	Model          string           `json:"model,omitempty"`
	Prompt         string           `json:"prompt"`
	Image          string           `json:"image,omitempty"`
	URL            string           `json:"url,omitempty"`
	Size           string           `json:"size,omitempty"`
	N              *int             `json:"n,omitempty"`
	Mask           *json.RawMessage `json:"mask,omitempty"`
	ResponseFormat string           `json:"response_format,omitempty"`
}

// DecodeRequest accepts a multipart/form-data image-edit request (the wire
// OpenAI SDKs send to POST /v1/images/edits) or a JSON-framed one (image data
// URL or url + prompt) into the neutral request IR with
// ImageGeneration{Action: edit}.
func (ImageEditsCodec) DecodeRequest(body []byte, _ llmprotocol.Policy) (llmprotocol.Request, llmprotocol.Envelope, llmprotocol.Diagnostics, error) {
	if request, matched, err := decodeImageEditsMultipart(body); matched {
		if err != nil {
			return llmprotocol.Request{}, llmprotocol.Envelope{}, nil, invalidRequestTranslation(err)
		}
		return request, llmprotocol.Envelope{}, nil, nil
	}
	var wire imageEditJSONRequestWire
	if err := json.Unmarshal(body, &wire); err != nil {
		return llmprotocol.Request{}, llmprotocol.Envelope{}, nil, invalidRequestTranslation(err)
	}
	if wire.Mask != nil {
		return llmprotocol.Request{}, llmprotocol.Envelope{}, nil, invalidRequestTranslation(fmt.Errorf("image edits do not support mask"))
	}
	if strings.TrimSpace(wire.Prompt) == "" {
		return llmprotocol.Request{}, llmprotocol.Envelope{}, nil, invalidRequestTranslation(fmt.Errorf("image edit prompt is required"))
	}
	src := strings.TrimSpace(wire.Image)
	if src == "" {
		src = strings.TrimSpace(wire.URL)
	}
	if src == "" {
		return llmprotocol.Request{}, llmprotocol.Envelope{}, nil, invalidRequestTranslation(fmt.Errorf("image edit input image is required"))
	}
	image, imageErr := imageEditImageContent(src)
	if imageErr != nil {
		return llmprotocol.Request{}, llmprotocol.Envelope{}, nil, invalidRequestTranslation(imageErr)
	}
	content := []llmprotocol.Content{
		image,
		{Kind: llmprotocol.ContentText, Text: wire.Prompt},
	}
	req := llmprotocol.Request{
		Generation: 1,
		Model:      wire.Model,
		Messages:   []llmprotocol.Message{{Role: llmprotocol.RoleUser, Content: content}},
		ImageGeneration: &llmprotocol.ImageGenerationOptions{
			Action: "edit",
			Size:   wire.Size,
		},
	}
	if wire.N != nil {
		req.CandidateCount = llmprotocol.Int64(int64(*wire.N))
	}
	return req, llmprotocol.Envelope{}, nil, nil
}

// decodeImageEditsMultipart reads a multipart/form-data image edit: the
// prompt, the model and optional size, n and url fields, and one or more image
// file parts (image, image[] or image[N]). It reports false for a body that is
// not multipart.
func decodeImageEditsMultipart(body []byte) (llmprotocol.Request, bool, error) {
	if !bytes.HasPrefix(body, []byte("--")) {
		return llmprotocol.Request{}, false, nil
	}
	lineEnd := bytes.Index(body, []byte("\r\n"))
	if lineEnd < 2 {
		return llmprotocol.Request{}, false, nil
	}
	boundary := strings.TrimSpace(string(body[2:lineEnd]))
	if boundary == "" {
		return llmprotocol.Request{}, false, nil
	}
	reader := multipart.NewReader(bytes.NewReader(body), boundary)
	var prompt, model, size, url string
	var candidates *int
	var images []llmprotocol.Content
	for {
		part, err := reader.NextPart()
		if err == io.EOF {
			break
		}
		if err != nil {
			return llmprotocol.Request{}, true, fmt.Errorf("invalid multipart image edit: %w", err)
		}
		name := part.FormName()
		if name == "mask" {
			_ = part.Close()
			return llmprotocol.Request{}, true, fmt.Errorf("image edits do not support mask")
		}
		raw, readErr := io.ReadAll(part)
		_ = part.Close()
		if readErr != nil {
			return llmprotocol.Request{}, true, fmt.Errorf("read multipart field %q: %w", name, readErr)
		}
		switch name {
		case "prompt":
			prompt = string(raw)
		case "model":
			model = strings.TrimSpace(string(raw))
		case "size":
			size = strings.TrimSpace(string(raw))
		case "url":
			url = strings.TrimSpace(string(raw))
		case "n":
			value, convErr := strconv.Atoi(strings.TrimSpace(string(raw)))
			if convErr != nil {
				return llmprotocol.Request{}, true, fmt.Errorf("image edit n must be an integer: %w", convErr)
			}
			candidates = &value
		default:
			if !isImageEditImageField(name) {
				continue
			}
			contentType := strings.TrimSpace(part.Header.Get("Content-Type"))
			if len(raw) == 0 {
				continue
			}
			if part.FileName() == "" && (contentType == "" || strings.HasPrefix(contentType, "text/")) {
				image, imageErr := imageEditImageContent(string(raw))
				if imageErr != nil {
					return llmprotocol.Request{}, true, imageErr
				}
				images = append(images, image)
				continue
			}
			if contentType == "" {
				contentType = "image/png"
			}
			images = append(images, llmprotocol.Content{
				Kind:      llmprotocol.ContentImage,
				MediaType: contentType,
				Data:      base64.StdEncoding.EncodeToString(raw),
			})
		}
	}
	if strings.TrimSpace(prompt) == "" {
		return llmprotocol.Request{}, true, fmt.Errorf("image edit prompt is required")
	}
	if len(images) == 0 && url != "" {
		image, imageErr := imageEditImageContent(url)
		if imageErr != nil {
			return llmprotocol.Request{}, true, imageErr
		}
		images = append(images, image)
	}
	if len(images) == 0 {
		return llmprotocol.Request{}, true, fmt.Errorf("image edit input image is required")
	}
	content := make([]llmprotocol.Content, 0, len(images)+1)
	content = append(content, images...)
	content = append(content, llmprotocol.Content{Kind: llmprotocol.ContentText, Text: prompt})
	request := llmprotocol.Request{
		Generation: 1,
		Model:      model,
		Messages:   []llmprotocol.Message{{Role: llmprotocol.RoleUser, Content: content}},
		ImageGeneration: &llmprotocol.ImageGenerationOptions{
			Action: "edit",
			Size:   size,
		},
	}
	if candidates != nil {
		request.CandidateCount = llmprotocol.Int64(int64(*candidates))
	}
	return request, true, nil
}

// isImageEditImageField reports whether a multipart field name carries an
// input image: image, image[], image[0] or any indexed image field.
func isImageEditImageField(name string) bool {
	return name == "image" || name == "image[]" || strings.HasPrefix(name, "image[")
}

// imageEditImageContent reads an input image reference from a form field or
// JSON request: an inline data URL becomes neutral inline media, any other
// value stays a URL the validator requires to be absolute HTTP(S).
func imageEditImageContent(src string) (llmprotocol.Content, error) {
	src = strings.TrimSpace(src)
	if src == "" {
		return llmprotocol.Content{}, fmt.Errorf("image edit input image is required")
	}
	if mediaType, data, inline := decodeDataURL(src); inline {
		return llmprotocol.Content{Kind: llmprotocol.ContentImage, MediaType: mediaType, Data: data}, nil
	}
	return llmprotocol.Content{Kind: llmprotocol.ContentImage, URL: src}, nil
}

// EncodeRequest renders a neutral image-edit request as RFC 2046
// multipart/form-data for POST /v1/images/edits.
func (ImageEditsCodec) EncodeRequest(request llmprotocol.Request, _ llmprotocol.Envelope, _ llmprotocol.Policy) ([]byte, llmprotocol.Diagnostics, error) {
	if request.ImageGeneration == nil {
		return nil, nil, unsupportedDownstreamTranslation(fmt.Errorf("image_edits wire requires a hosted image_generation/edit request"))
	}
	if request.ImageGeneration.InputImageMask != nil {
		return nil, nil, unsupportedDownstreamTranslation(fmt.Errorf("image_edits wire does not support input_image_mask"))
	}
	if err := rejectUnsupportedTools(request); err != nil {
		return nil, nil, err
	}
	prompt, ok := lastUserRequestText(request)
	if !ok {
		return nil, nil, unsupportedDownstreamTranslation(fmt.Errorf("image edit prompt is unavailable"))
	}
	images := collectUserInputImages(request)
	if len(images) == 0 {
		return nil, nil, unsupportedDownstreamTranslation(fmt.Errorf("image edit requires at least one input image"))
	}

	var buf bytes.Buffer
	writer := multipart.NewWriter(&buf)
	if err := writer.SetBoundary(ImageEditsMultipartBoundary); err != nil {
		return nil, nil, fmt.Errorf("set multipart boundary: %w", err)
	}
	if request.Model != "" {
		_ = writer.WriteField("model", request.Model)
	}
	_ = writer.WriteField("prompt", prompt)
	_ = writer.WriteField("response_format", imagesResponseFormatB64)
	if size := strings.TrimSpace(request.ImageGeneration.Size); size != "" {
		_ = writer.WriteField("size", size)
	}
	if n := request.CandidateCount; n != nil && *n > 0 {
		_ = writer.WriteField("n", fmt.Sprintf("%d", *n))
	}

	for idx, img := range images {
		raw, mimeType, isURL, err := decodeInputImagePayload(img)
		if err != nil {
			return nil, nil, invalidRequestTranslation(err)
		}
		if isURL {
			_ = writer.WriteField("url", img.URL)
			continue
		}
		ext := "png"
		if strings.Contains(mimeType, "jpeg") || strings.Contains(mimeType, "jpg") {
			ext = "jpg"
		} else if strings.Contains(mimeType, "webp") {
			ext = "webp"
		}
		h := make(textproto.MIMEHeader)
		h.Set("Content-Disposition", fmt.Sprintf(`form-data; name="image"; filename="input_%d.%s"`, idx, ext))
		h.Set("Content-Type", mimeType)
		part, err := writer.CreatePart(h)
		if err != nil {
			return nil, nil, fmt.Errorf("create multipart image part: %w", err)
		}
		if _, err := part.Write(raw); err != nil {
			return nil, nil, fmt.Errorf("write multipart image bytes: %w", err)
		}
	}

	if err := writer.Close(); err != nil {
		return nil, nil, fmt.Errorf("close multipart writer: %w", err)
	}
	return buf.Bytes(), nil, nil
}

func (ImageEditsCodec) DecodeResponse(body []byte, policy llmprotocol.Policy) (llmprotocol.Response, llmprotocol.Envelope, llmprotocol.Diagnostics, error) {
	return (ImagesCodec{}).DecodeResponse(body, policy)
}

func (ImageEditsCodec) EncodeResponse(response llmprotocol.Response, env llmprotocol.Envelope, policy llmprotocol.Policy) ([]byte, llmprotocol.Diagnostics, error) {
	return (ImagesCodec{}).EncodeResponse(response, env, policy)
}

func (ImageEditsCodec) DecodeTransportError(body []byte, policy llmprotocol.Policy) (llmprotocol.TransportError, llmprotocol.Diagnostics, error) {
	return (ImagesCodec{}).DecodeTransportError(body, policy)
}

func (ImageEditsCodec) EncodeTransportError(err llmprotocol.TransportError) []byte {
	return (ImagesCodec{}).EncodeTransportError(err)
}

func (ImageEditsCodec) NewDecoder(ctx llmprotocol.StreamContext, policy llmprotocol.Policy) llmprotocol.StreamDecoder {
	return (ImagesCodec{}).NewDecoder(ctx, policy)
}

func (ImageEditsCodec) NewEncoder(ctx llmprotocol.StreamContext, policy llmprotocol.Policy) llmprotocol.StreamEncoder {
	return (ImagesCodec{}).NewEncoder(ctx, policy)
}

func collectUserInputImages(request llmprotocol.Request) []llmprotocol.Content {
	var found []llmprotocol.Content
	for index := len(request.Messages) - 1; index >= 0; index-- {
		message := request.Messages[index]
		if message.Role != llmprotocol.RoleUser {
			continue
		}
		for _, block := range message.Content {
			if block.Kind == llmprotocol.ContentImage && (block.URL != "" || block.Data != "") {
				found = append(found, block)
			}
		}
		if len(found) > 0 {
			return found
		}
	}
	return found
}

func decodeInputImagePayload(block llmprotocol.Content) ([]byte, string, bool, error) {
	mimeType := strings.TrimSpace(block.MediaType)
	if mimeType == "" {
		mimeType = "image/png"
	}
	if block.Data != "" {
		raw, err := base64.StdEncoding.DecodeString(strings.TrimSpace(block.Data))
		if err != nil {
			return nil, "", false, fmt.Errorf("invalid base64 image data: %w", err)
		}
		return raw, mimeType, false, nil
	}
	u := strings.TrimSpace(block.URL)
	if strings.HasPrefix(u, "data:") {
		comma := strings.IndexByte(u, ',')
		if comma < 0 {
			return nil, "", false, fmt.Errorf("malformed data URL for input image")
		}
		header := u[len("data:"):comma]
		payload := u[comma+1:]
		if semi := strings.IndexByte(header, ';'); semi > 0 {
			mimeType = header[:semi]
		} else if header != "" {
			mimeType = header
		}
		raw, err := base64.StdEncoding.DecodeString(strings.TrimSpace(payload))
		if err != nil {
			return nil, "", false, fmt.Errorf("invalid base64 in image data URL: %w", err)
		}
		return raw, mimeType, false, nil
	}
	if strings.HasPrefix(u, "http://") || strings.HasPrefix(u, "https://") {
		return nil, mimeType, true, nil
	}
	return nil, "", false, fmt.Errorf("unsupported input image reference %q", u)
}
