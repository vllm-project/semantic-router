package protocolcodec

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"mime"
	"mime/multipart"
	"net/textproto"
	"regexp"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// VideoCreateRequest holds the shared create-request fields of the Videos
// API. Optional scalar fields are pointers so omitted values stay omitted;
// the single reference is request-owned media, not a URL to fetch.
// The public Videos route and routing projection are separate integration work.
type VideoCreateRequest struct {
	Model          *string
	Prompt         string
	Seconds        *string
	Size           *string
	InputReference *VideoCreateReference
}

// VideoCreateReference is the upload data and metadata the provider receives.
type VideoCreateReference struct {
	Filename  string
	MediaType string
	Data      []byte
}

type videoCreateJSONWire struct {
	Model          json.RawMessage `json:"model"`
	Prompt         string          `json:"prompt"`
	Seconds        json.RawMessage `json:"seconds"`
	Size           json.RawMessage `json:"size"`
	InputReference json.RawMessage `json:"input_reference"`
}

type videoCreateReferenceJSONWire struct {
	ImageURL string          `json:"image_url"`
	FileID   json.RawMessage `json:"file_id"`
}

var videoSecondsPattern = regexp.MustCompile(`^[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?$`)

// DecodeVideoCreateRequest normalizes a bounded JSON or SDK multipart create
// request. The boundary comes from Content-Type, never from the body. An
// unknown field or a reference needing external resolution fails closed.
func DecodeVideoCreateRequest(body []byte, contentType string, limits llmprotocol.Limits) (VideoCreateRequest, error) {
	if err := validateVideoCreateLimits(limits); err != nil {
		return VideoCreateRequest{}, err
	}
	if len(body) == 0 || len(body) > limits.BodyBytes {
		return VideoCreateRequest{}, invalidVideoCreate("Videos create body is empty or exceeds the configured limit", nil)
	}
	mediaType, parameters, err := mime.ParseMediaType(contentType)
	if err != nil {
		return VideoCreateRequest{}, invalidVideoCreate("invalid Videos create Content-Type", err)
	}
	var request VideoCreateRequest
	switch mediaType {
	case "application/json":
		request, err = decodeVideoCreateJSON(body, limits)
	case "multipart/form-data":
		if boundaryErr := multipart.NewWriter(io.Discard).SetBoundary(parameters["boundary"]); boundaryErr != nil {
			return VideoCreateRequest{}, invalidVideoCreate("invalid Videos multipart boundary", boundaryErr)
		}
		request, err = decodeVideoCreateMultipart(body, parameters["boundary"], limits)
	default:
		return VideoCreateRequest{}, invalidVideoCreate("Videos create requires application/json or multipart/form-data", nil)
	}
	if err != nil {
		return VideoCreateRequest{}, err
	}
	if err := validateVideoCreate(request, limits); err != nil {
		return VideoCreateRequest{}, err
	}
	return request, nil
}

func decodeVideoCreateJSON(body []byte, limits llmprotocol.Limits) (VideoCreateRequest, error) {
	policy := llmprotocol.DefaultPolicy()
	policy.Limits = limits
	var wire videoCreateJSONWire
	if err := decodeWire(body, &wire, policy); err != nil {
		return VideoCreateRequest{}, videoCreateJSONError(err)
	}
	request := VideoCreateRequest{Prompt: wire.Prompt}
	var err error
	if request.Model, err = videoCreateJSONScalar(wire.Model, "model", false); err != nil {
		return VideoCreateRequest{}, err
	}
	if request.Seconds, err = videoCreateJSONScalar(wire.Seconds, "seconds", true); err != nil {
		return VideoCreateRequest{}, err
	}
	if request.Size, err = videoCreateJSONScalar(wire.Size, "size", false); err != nil {
		return VideoCreateRequest{}, err
	}
	if len(wire.InputReference) > 0 {
		var ref videoCreateReferenceJSONWire
		if decodeErr := decodeWire(wire.InputReference, &ref, policy); decodeErr != nil {
			return VideoCreateRequest{}, videoCreateJSONError(decodeErr)
		}
		if request.InputReference, err = decodeVideoCreateInlineReference(ref, limits); err != nil {
			return VideoCreateRequest{}, err
		}
	}
	return request, nil
}

func videoCreateJSONError(err error) error {
	var unknown unknownJSONField
	if errors.As(err, &unknown) {
		return unsupportedVideoCreateField(unknown.path)
	}
	return err
}

func videoCreateJSONScalar(raw json.RawMessage, field string, allowNumber bool) (*string, error) {
	if len(raw) == 0 {
		return nil, nil
	}
	text := strings.TrimSpace(string(raw))
	var value string
	if allowNumber && videoSecondsPattern.MatchString(text) {
		value = text
	} else if text == "null" || json.Unmarshal(raw, &value) != nil {
		return nil, invalidVideoCreate(fmt.Sprintf("Videos create field %q must be a string", field), nil)
	}
	return &value, nil
}

func decodeVideoCreateInlineReference(wire videoCreateReferenceJSONWire, limits llmprotocol.Limits) (*VideoCreateReference, error) {
	if len(wire.FileID) != 0 {
		return nil, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_video_reference", "Videos file_id references require a file resolver", nil)
	}
	mediaType, data, inline := decodeDataURL(wire.ImageURL)
	if !inline {
		return nil, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_video_reference", "Videos JSON references must contain inline image data", nil)
	}
	// A stable extension makes the upload usable by providers that identify
	// its container by name. Only the documented image reference types enter
	// this path; media uploaded as a file keeps its original metadata.
	extensions := map[string]string{"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}
	extension, ok := extensions[mediaType]
	if !ok {
		return nil, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_video_reference", "unsupported Videos inline reference media type", nil)
	}
	decoded, err := readVideoCreatePart(base64.NewDecoder(base64.StdEncoding, strings.NewReader(data)), min(len(data), limits.MediaDataBytes))
	if err != nil {
		return nil, err
	}
	return &VideoCreateReference{Filename: "input-reference" + extension, MediaType: mediaType, Data: decoded}, nil
}

func decodeVideoCreateMultipart(body []byte, boundary string, limits llmprotocol.Limits) (VideoCreateRequest, error) {
	reader := multipart.NewReader(bytes.NewReader(body), boundary)
	var request VideoCreateRequest
	seen := make(map[string]bool)
	for {
		// Do not implicitly decode Content-Transfer-Encoding or reinterpret
		// the reference bytes. SDK form data contains unencoded part bodies.
		part, err := reader.NextRawPart()
		// NextRawPart returns bare EOF only for a closing boundary. An
		// EOF wrapped by the multipart reader is a malformed/truncated body.
		if err == io.EOF { //nolint:errorlint // A wrapped EOF is not a closing boundary.
			return request, nil
		}
		if err != nil {
			return VideoCreateRequest{}, invalidVideoCreate("malformed Videos multipart", err)
		}
		if err := decodeVideoCreatePart(part, &request, seen, len(body), limits); err != nil {
			return VideoCreateRequest{}, err
		}
	}
}

func decodeVideoCreatePart(part *multipart.Part, request *VideoCreateRequest, seen map[string]bool, bodyBytes int, limits llmprotocol.Limits) error {
	if len(part.Header.Values("Content-Disposition")) != 1 || len(part.Header.Values("Content-Type")) > 1 ||
		len(part.Header.Values("Content-Transfer-Encoding")) != 0 {
		return invalidVideoCreate("invalid Videos multipart part headers", nil)
	}
	disposition, parameters, err := mime.ParseMediaType(part.Header.Get("Content-Disposition"))
	if err != nil || disposition != "form-data" || parameters["name"] == "" {
		return invalidVideoCreate("invalid Videos multipart part disposition", err)
	}
	name := parameters["name"]
	fieldLimit, known := videoCreateFieldLimit(name, limits)
	if !known {
		return unsupportedVideoCreateField(name)
	}
	if seen[name] {
		return invalidVideoCreate(fmt.Sprintf("duplicate Videos create field %q", name), nil)
	}
	seen[name] = true
	filename, isFile := parameters["filename"]
	if isFile != (name == "input_reference") {
		return invalidVideoCreate(fmt.Sprintf("unexpected file or scalar in Videos create field %q", name), nil)
	}
	mediaType := part.Header.Get("Content-Type")
	if !isFile && mediaType != "" {
		typ, params, mediaErr := mime.ParseMediaType(mediaType)
		if mediaErr != nil || typ != "text/plain" || (params["charset"] != "" && !strings.EqualFold(params["charset"], "utf-8")) {
			return invalidVideoCreate("Videos multipart scalar must be UTF-8 text", mediaErr)
		}
	}
	raw, err := readVideoCreatePart(part, min(fieldLimit, bodyBytes))
	if err != nil {
		return err
	}
	if isFile {
		if mediaType == "" {
			mediaType = "application/octet-stream"
		}
		request.InputReference = &VideoCreateReference{Filename: filename, MediaType: mediaType, Data: raw}
		return nil
	}
	if !utf8.Valid(raw) {
		return invalidVideoCreate("Videos multipart scalar is not valid UTF-8", nil)
	}
	value := string(raw)
	switch name {
	case "model":
		request.Model = &value
	case "prompt":
		request.Prompt = value
	case "seconds":
		request.Seconds = &value
	case "size":
		request.Size = &value
	}
	return nil
}

func videoCreateFieldLimit(name string, limits llmprotocol.Limits) (int, bool) {
	switch name {
	case "model":
		return limits.ModelBytes, true
	case "prompt":
		return limits.TextBytes, true
	case "seconds", "size":
		return limits.IdentifierBytes, true
	case "input_reference":
		return limits.MediaDataBytes, true
	default:
		return 0, false
	}
}

func readVideoCreatePart(reader io.Reader, limit int) ([]byte, error) {
	// limit is also bounded by the actual source length, so adding one
	// cannot overflow for a body that is representable in memory.
	raw, err := io.ReadAll(io.LimitReader(reader, int64(limit)+1))
	if err != nil {
		return nil, invalidVideoCreate("invalid Videos create field data", err)
	}
	if len(raw) > limit {
		return nil, invalidVideoCreate("Videos create field exceeds the configured limit", nil)
	}
	return raw, nil
}

func validateVideoCreateLimits(limits llmprotocol.Limits) error {
	if limits.BodyBytes <= 0 || limits.MediaDataBytes <= 0 || limits.MediaReferenceBytes <= 0 ||
		limits.ModelBytes <= 0 || limits.TextBytes <= 0 || limits.IdentifierBytes <= 0 || limits.JSONDepth <= 0 {
		return llmprotocol.NewError(llmprotocol.ErrorInternal, "invalid_video_create_limits", "Videos create requires positive body, scalar, media and JSON limits", nil)
	}
	return nil
}

func validateVideoCreate(request VideoCreateRequest, limits llmprotocol.Limits) error {
	if !validVideoCreateText(request.Prompt, limits.TextBytes) {
		return invalidVideoCreate("Videos prompt is required and must fit the configured limit", nil)
	}
	if request.Model != nil && !validVideoCreateText(*request.Model, limits.ModelBytes) {
		return invalidVideoCreate("Videos model must be nonempty and fit the configured limit", nil)
	}
	if request.Seconds != nil {
		value := *request.Seconds
		seconds, err := strconv.ParseFloat(value, 64)
		if !validVideoCreateText(value, limits.IdentifierBytes) || !videoSecondsPattern.MatchString(value) ||
			err != nil || seconds <= 0 || math.IsInf(seconds, 0) || math.IsNaN(seconds) {
			return invalidVideoCreate("Videos seconds must be a positive decimal duration", nil)
		}
	}
	if request.Size != nil && (!validVideoCreateText(*request.Size, limits.IdentifierBytes) || !validVideoCreateSize(*request.Size)) {
		return invalidVideoCreate("Videos size must be positive WIDTHxHEIGHT", nil)
	}
	if ref := request.InputReference; ref != nil {
		return validateVideoCreateReference(*ref, limits)
	}
	return nil
}

func validVideoCreateText(value string, limit int) bool {
	return len(value) <= limit && utf8.ValidString(value) && strings.TrimSpace(value) != ""
}

func validVideoCreateSize(value string) bool {
	width, height, ok := strings.Cut(value, "x")
	if !ok {
		return false
	}
	for _, dimension := range []string{width, height} {
		if dimension == "" || strings.IndexFunc(dimension, func(r rune) bool { return r < '0' || r > '9' }) >= 0 {
			return false
		}
		n, err := strconv.ParseUint(dimension, 10, 32)
		if err != nil || n == 0 {
			return false
		}
	}
	return true
}

func validateVideoCreateReference(ref VideoCreateReference, limits llmprotocol.Limits) error {
	if !validVideoCreateText(ref.Filename, limits.IdentifierBytes) || ref.Filename == "." || ref.Filename == ".." ||
		strings.ContainsAny(ref.Filename, "/\\") || strings.IndexFunc(ref.Filename, unicode.IsControl) >= 0 {
		return invalidVideoCreate("invalid Videos reference filename", nil)
	}
	if len(ref.Data) == 0 || len(ref.Data) > limits.MediaDataBytes {
		return invalidVideoCreate("Videos reference data is empty or exceeds the configured limit", nil)
	}
	if !validVideoCreateText(ref.MediaType, limits.MediaReferenceBytes) || strings.IndexFunc(ref.MediaType, unicode.IsControl) >= 0 {
		return invalidVideoCreate("invalid Videos reference media type", nil)
	}
	mediaType, _, err := mime.ParseMediaType(ref.MediaType)
	if err != nil || (!strings.HasPrefix(mediaType, "image/") && !strings.HasPrefix(mediaType, "video/") && mediaType != "application/octet-stream") {
		return invalidVideoCreate("Videos reference must be an image or video upload", err)
	}
	return nil
}

// boundedVideoMultipartBuffer has only Write (no promoted ReaderFrom or
// WriteString) so multipart.Writer cannot bypass the output body limit.
type boundedVideoMultipartBuffer struct {
	body  bytes.Buffer
	limit int
}

func (buffer *boundedVideoMultipartBuffer) Write(data []byte) (int, error) {
	if len(data) > buffer.limit-buffer.body.Len() {
		return 0, invalidVideoCreate("encoded Videos multipart exceeds the configured body limit", nil)
	}
	return buffer.body.Write(data)
}

// EncodeVideoCreateMultipart serializes the caller-supplied create request
// for a provider that implements the OpenAI-compatible multipart contract.
// The returned Content-Type and body belong together.
func EncodeVideoCreateMultipart(request VideoCreateRequest, limits llmprotocol.Limits) ([]byte, string, error) {
	if err := validateVideoCreateLimits(limits); err != nil {
		return nil, "", err
	}
	if err := validateVideoCreate(request, limits); err != nil {
		return nil, "", err
	}
	buffer := &boundedVideoMultipartBuffer{limit: limits.BodyBytes}
	writer := multipart.NewWriter(buffer)
	if err := writer.WriteField("prompt", request.Prompt); err != nil {
		return nil, "", err
	}
	for _, field := range []struct {
		name  string
		value *string
	}{{"model", request.Model}, {"seconds", request.Seconds}, {"size", request.Size}} {
		if field.value != nil {
			if err := writer.WriteField(field.name, *field.value); err != nil {
				return nil, "", err
			}
		}
	}
	if ref := request.InputReference; ref != nil {
		header := make(textproto.MIMEHeader)
		header.Set("Content-Disposition", mime.FormatMediaType("form-data", map[string]string{"name": "input_reference", "filename": ref.Filename}))
		header.Set("Content-Type", ref.MediaType)
		part, err := writer.CreatePart(header)
		if err != nil {
			return nil, "", err
		}
		if _, err := part.Write(ref.Data); err != nil {
			return nil, "", err
		}
	}
	if err := writer.Close(); err != nil {
		return nil, "", err
	}
	return buffer.body.Bytes(), writer.FormDataContentType(), nil
}

func invalidVideoCreate(message string, cause error) error {
	return llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_video_request", message, cause)
}

func unsupportedVideoCreateField(name string) error {
	return llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_video_create_field", fmt.Sprintf("unsupported Videos create field %q", name), nil)
}
