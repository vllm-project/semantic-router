package protocolcodec

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"mime/multipart"
	"net/http"
	"net/textproto"
	"os"
	"reflect"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

type videoCreateField struct {
	name, value, filename, mediaType string
}

func videosMultipartFixture(t *testing.T, fields ...videoCreateField) ([]byte, string) {
	t.Helper()
	var body bytes.Buffer
	writer := multipart.NewWriter(&body)
	if err := writer.SetBoundary("VideoSDK-boundary"); err != nil {
		t.Fatal(err)
	}
	for _, field := range fields {
		if field.filename == "" {
			if err := writer.WriteField(field.name, field.value); err != nil {
				t.Fatal(err)
			}
			continue
		}
		header := make(textproto.MIMEHeader)
		header.Set("Content-Disposition", `form-data; name="`+field.name+`"; filename="`+field.filename+`"`)
		if field.mediaType != "" {
			header.Set("Content-Type", field.mediaType)
		}
		part, err := writer.CreatePart(header)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := io.WriteString(part, field.value); err != nil {
			t.Fatal(err)
		}
	}
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}
	return body.Bytes(), writer.FormDataContentType()
}

func TestVideoCreateSDKMultipartProviderRoundTrip(t *testing.T) {
	raw := "\x89PNG\r\n\x1a\n\x00\xff\n--VideoSDK-boundaryX"
	input, contentType := videosMultipartFixture(t,
		videoCreateField{name: "model", value: "route-model"},
		videoCreateField{name: "prompt", value: "  a cat at sunrise\n"},
		videoCreateField{name: "seconds", value: "4"},
		videoCreateField{name: "size", value: "1280x720"},
		videoCreateField{name: "input_reference", value: raw, filename: "reference.png", mediaType: "image/png"},
	)
	limits := llmprotocol.DefaultPolicy().Limits
	decoded, err := DecodeVideoCreateRequest(input, contentType, limits)
	if err != nil {
		t.Fatal(err)
	}
	if decoded.Model == nil || *decoded.Model != "route-model" || decoded.Prompt != "  a cat at sunrise\n" ||
		decoded.Seconds == nil || *decoded.Seconds != "4" || decoded.Size == nil || *decoded.Size != "1280x720" {
		t.Fatalf("decoded unexpected fields: %+v", decoded)
	}
	if ref := decoded.InputReference; ref == nil || ref.Filename != "reference.png" || ref.MediaType != "image/png" || !bytes.Equal(ref.Data, []byte(raw)) {
		t.Fatalf("decoded unexpected input reference: %+v", ref)
	}
	body, emittedType, err := EncodeVideoCreateMultipart(decoded, limits)
	if err != nil {
		t.Fatal(err)
	}
	req, err := http.NewRequest(http.MethodPost, "http://provider.invalid/v1/videos", bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", emittedType)
	reader, err := req.MultipartReader()
	if err != nil {
		t.Fatal(err)
	}
	received := map[string]string{}
	for {
		part, nextErr := reader.NextPart()
		if errors.Is(nextErr, io.EOF) {
			break
		}
		if nextErr != nil {
			t.Fatal(nextErr)
		}
		value, readErr := io.ReadAll(part)
		if readErr != nil {
			t.Fatal(readErr)
		}
		if part.FormName() == "input_reference" && (part.FileName() != "reference.png" || part.Header.Get("Content-Type") != "image/png") {
			t.Fatalf("upstream file metadata changed: %v", part.Header)
		}
		received[part.FormName()] = string(value)
	}
	want := map[string]string{"model": "route-model", "prompt": "  a cat at sunrise\n", "seconds": "4", "size": "1280x720", "input_reference": raw}
	if !reflect.DeepEqual(received, want) {
		t.Fatalf("upstream: got %v want %v", received, want)
	}
	roundtrip, err := DecodeVideoCreateRequest(body, emittedType, limits)
	if err != nil || !reflect.DeepEqual(roundtrip, decoded) {
		t.Fatalf("round trip got %+v err %v", roundtrip, err)
	}
}

func TestVideoCreateJSONAndMultipartSemantics(t *testing.T) {
	fixture, err := os.ReadFile("testdata/clients/videos-create-request.json")
	if err != nil {
		t.Fatal(err)
	}
	limits := llmprotocol.DefaultPolicy().Limits
	got, err := DecodeVideoCreateRequest(fixture, "application/json; charset=utf-8", limits)
	if err != nil {
		t.Fatal(err)
	}
	if got.Model != nil || got.Size != nil || got.InputReference != nil || got.Seconds == nil || *got.Seconds != "4" || got.Prompt != "A cat at sunrise" {
		t.Fatalf("JSON decoding: %+v", got)
	}
	multipartBody, contentType, err := EncodeVideoCreateMultipart(got, limits)
	if err != nil {
		t.Fatal(err)
	}
	again, err := DecodeVideoCreateRequest(multipartBody, contentType, limits)
	if err != nil || !reflect.DeepEqual(got, again) {
		t.Fatalf("JSON -> multipart got %+v err %v", again, err)
	}

	data := []byte(`{"prompt":"animate","input_reference":{"image_url":"data:image/png;base64,iVBORw0KGgo="}}`)
	inline, err := DecodeVideoCreateRequest(data, "application/json", limits)
	if err != nil || inline.InputReference == nil || inline.InputReference.MediaType != "image/png" ||
		!bytes.Equal(inline.InputReference.Data, []byte("\x89PNG\r\n\x1a\n")) {
		t.Fatalf("inline JSON image: %+v, err %v", inline, err)
	}
}

func TestVideoCreateRejectsUnsupportedOrMalformed(t *testing.T) {
	limits := llmprotocol.DefaultPolicy().Limits
	duplicatePrompt, multipartType := videosMultipartFixture(t, videoCreateField{name: "prompt", value: "one"}, videoCreateField{name: "prompt", value: "two"})
	unknown, unknownType := videosMultipartFixture(t, videoCreateField{name: "prompt", value: "cat"}, videoCreateField{name: "fps", value: "2"})
	scalarFile, scalarFileType := videosMultipartFixture(t, videoCreateField{name: "prompt", value: "cat", filename: "wrong.txt", mediaType: "text/plain"})
	emptyRef, emptyRefType := videosMultipartFixture(t, videoCreateField{name: "prompt", value: "cat"}, videoCreateField{name: "input_reference", filename: "empty.png", mediaType: "image/png"})
	malformed, malformedType := videosMultipartFixture(t, videoCreateField{name: "prompt", value: "cat"})
	tests := []struct {
		name, contentType string
		body              []byte
	}{
		{"missing prompt", "application/json", []byte(`{"model":"route"}`)},
		{"duplicate JSON", "application/json", []byte(`{"prompt":"A","prompt":"B"}`)},
		{"wrong content type", "text/plain", []byte(`{"prompt":"A"}`)},
		{"unknown JSON field", "application/json", []byte(`{"prompt":"A","fps":2}`)},
		{"unresolved file id", "application/json", []byte(`{"prompt":"A","input_reference":{"file_id":"file-x"}}`)},
		{"empty unresolved file id", "application/json", []byte(`{"prompt":"A","input_reference":{"file_id":"","image_url":"data:image/png;base64,iVBORw0KGgo="}}`)},
		{"invalid base64", "application/json", []byte(`{"prompt":"A","input_reference":{"image_url":"data:image/png;base64,!!!!"}}`)},
		{"remote URL", "application/json", []byte(`{"prompt":"A","input_reference":{"image_url":"https://example.invalid/a.png"}}`)},
		{"unsupported seconds", "application/json", []byte(`{"prompt":"A","seconds":"bad"}`)},
		{"bad size", "application/json", []byte(`{"prompt":"A","size":"0x720"}`)},
		{"explicit null model", "application/json", []byte(`{"prompt":"A","model":null}`)},
		{"duplicate form field", multipartType, duplicatePrompt},
		{"unknown form field", unknownType, unknown},
		{"scalar upload", scalarFileType, scalarFile},
		{"empty reference", emptyRefType, emptyRef},
		{"truncated form", malformedType, malformed[:len(malformed)-30]},
		{"boundary mismatch", "multipart/form-data; boundary=wrong", malformed},
		{"invalid boundary", "multipart/form-data; boundary=" + strings.Repeat("x", 71), malformed},
		{"unsupported transfer encoding", "multipart/form-data; boundary=X", []byte("--X\r\nContent-Disposition: form-data; name=prompt\r\nContent-Transfer-Encoding: quoted-printable\r\n\r\ncat\r\n--X--\r\n")},
		{"invalid UTF8 prompt", "multipart/form-data; boundary=X", []byte("--X\r\nContent-Disposition: form-data; name=prompt\r\n\r\n\xff\r\n--X--\r\n")},
		{"path filename", "multipart/form-data; boundary=X", []byte("--X\r\nContent-Disposition: form-data; name=prompt\r\n\r\ncat\r\n--X\r\nContent-Disposition: form-data; name=input_reference; filename=../a.png\r\nContent-Type: image/png\r\n\r\nimage\r\n--X--\r\n")},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := DecodeVideoCreateRequest(tc.body, tc.contentType, limits)
			var protocolErr *llmprotocol.ProtocolError
			if err == nil || !errors.As(err, &protocolErr) || (protocolErr.Category != llmprotocol.ErrorInvalidRequest && protocolErr.Category != llmprotocol.ErrorUnsupportedFeature) {
				t.Fatalf("got %v, expected typed client error", err)
			}
			if strings.Contains(tc.name, "unknown") && protocolErr.Code != "unsupported_video_create_field" {
				t.Fatalf("unknown field: want unsupported_video_create_field, got %v", protocolErr)
			}
		})
	}
}

func TestVideoCreateBounds(t *testing.T) {
	limits := llmprotocol.DefaultPolicy().Limits
	input, ct := videosMultipartFixture(t, videoCreateField{name: "prompt", value: "abc"}, videoCreateField{name: "input_reference", value: "1234567", filename: "a.png", mediaType: "image/png"})
	request, err := DecodeVideoCreateRequest(input, ct, limits)
	if err != nil {
		t.Fatal(err)
	}
	exact := limits
	exact.BodyBytes = len(input)
	if _, err := DecodeVideoCreateRequest(input, ct, exact); err != nil {
		t.Fatalf("exact body boundary: %v", err)
	}
	exact.BodyBytes--
	if _, err := DecodeVideoCreateRequest(input, ct, exact); err == nil {
		t.Fatal("body overflow accepted")
	}
	exact = limits
	exact.MediaDataBytes = 7
	if _, err := DecodeVideoCreateRequest(input, ct, exact); err != nil {
		t.Fatalf("exact media boundary: %v", err)
	}
	exact.MediaDataBytes--
	if _, err := DecodeVideoCreateRequest(input, ct, exact); err == nil {
		t.Fatal("media overflow accepted")
	}
	if _, _, err := EncodeVideoCreateMultipart(request, exact); err == nil {
		t.Fatal("oversize upstream reference accepted")
	}
	exact = limits
	exact.TextBytes = 2
	if _, err := DecodeVideoCreateRequest(input, ct, exact); err == nil {
		t.Fatal("prompt overflow accepted")
	}
	exact = limits
	exact.BodyBytes = 10
	if _, _, err := EncodeVideoCreateMultipart(request, exact); err == nil {
		t.Fatal("encoded body overflow accepted")
	}

	invalid := []byte(`{"prompt":"` + strings.Repeat("x", 20) + `"}`)
	if !json.Valid(invalid) {
		t.Fatal("bad fixture")
	}
	if _, err := DecodeVideoCreateRequest(invalid, "application/json", exact); err == nil {
		t.Fatal("oversized JSON body accepted")
	}
}
