package protocolcodec

import (
	"bytes"
	"encoding/base64"
	"io"
	"mime/multipart"
	"net/textproto"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestImageEditsCodecEncodeMultipartAndDecodeResponse(t *testing.T) {
	rawImg := []byte{0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a, 0x01, 0x02}
	dataURL := "data:image/png;base64," + base64.StdEncoding.EncodeToString(rawImg)

	req := llmprotocol.Request{
		Generation: 1,
		Model:      "qwen-image-edit-2511",
		Messages: []llmprotocol.Message{{
			Role: llmprotocol.RoleUser,
			Content: []llmprotocol.Content{
				{Kind: llmprotocol.ContentImage, URL: dataURL},
				{Kind: llmprotocol.ContentText, Text: "Change the background to a sunny beach"},
			},
		}},
		ImageGeneration: &llmprotocol.ImageGenerationOptions{
			Action: "edit",
			Size:   "512x512",
		},
	}

	codec := ImageEditsCodec{}
	body, _, err := codec.EncodeRequest(req, llmprotocol.Envelope{}, llmprotocol.DefaultPolicy())
	if err != nil {
		t.Fatalf("EncodeRequest: %v", err)
	}

	mr := multipart.NewReader(bytes.NewReader(body), ImageEditsMultipartBoundary)
	fields := map[string]string{}
	var gotImage []byte
	for {
		part, perr := mr.NextPart()
		if perr == io.EOF {
			break
		}
		if perr != nil {
			t.Fatalf("NextPart: %v", perr)
		}
		val, _ := io.ReadAll(part)
		if part.FormName() == "image" {
			gotImage = val
		} else {
			fields[part.FormName()] = string(val)
		}
	}
	if fields["model"] != "qwen-image-edit-2511" {
		t.Fatalf("model = %q", fields["model"])
	}
	if fields["prompt"] != "Change the background to a sunny beach" {
		t.Fatalf("prompt = %q", fields["prompt"])
	}
	if fields["response_format"] != "b64_json" {
		t.Fatalf("response_format = %q", fields["response_format"])
	}
	if fields["size"] != "512x512" {
		t.Fatalf("size = %q", fields["size"])
	}
	if !bytes.Equal(gotImage, rawImg) {
		t.Fatalf("decoded image bytes mismatch: got %x want %x", gotImage, rawImg)
	}

	outB64 := base64.StdEncoding.EncodeToString([]byte("edited-png"))
	resp, _, _, err := codec.DecodeResponse([]byte(`{"created":1700000000,"data":[{"b64_json":"`+outB64+`"}]}`), llmprotocol.DefaultPolicy())
	if err != nil {
		t.Fatalf("DecodeResponse: %v", err)
	}
	if len(resp.Output) != 1 || len(resp.Output[0].Content) != 1 || resp.Output[0].Content[0].Kind != llmprotocol.ContentGeneratedImage {
		t.Fatalf("unexpected decoded response: %+v", resp.Output)
	}
	if got := *resp.Output[0].Content[0].GeneratedImage.Result; got != outB64 {
		t.Fatalf("result b64 = %q, want %q", got, outB64)
	}
}

// The OpenAI SDK sends POST /v1/images/edits as multipart/form-data: a
// prompt, a model and the image file parts. DecodeRequest reads that wire.
func TestImageEditsCodecDecodesMultipartRequest(t *testing.T) {
	rawImg := []byte{0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a, 0x01, 0x02}
	var buf bytes.Buffer
	writer := multipart.NewWriter(&buf)
	_ = writer.WriteField("model", "qwen-image-edit-2511")
	_ = writer.WriteField("prompt", "Change the background to a sunny beach")
	_ = writer.WriteField("size", "512x512")
	_ = writer.WriteField("n", "2")
	h := make(textproto.MIMEHeader)
	h.Set("Content-Disposition", `form-data; name="image"; filename="input.png"`)
	h.Set("Content-Type", "image/png")
	part, err := writer.CreatePart(h)
	if err != nil {
		t.Fatal(err)
	}
	_, _ = part.Write(rawImg)
	_ = writer.Close()

	codec := ImageEditsCodec{}
	req, _, _, err := codec.DecodeRequest(buf.Bytes(), llmprotocol.DefaultPolicy())
	if err != nil {
		t.Fatalf("DecodeRequest: %v", err)
	}
	if req.Model != "qwen-image-edit-2511" || req.ImageGeneration == nil ||
		req.ImageGeneration.Action != "edit" || req.ImageGeneration.Size != "512x512" {
		t.Fatalf("unexpected decoded request: %+v", req)
	}
	if req.CandidateCount == nil || *req.CandidateCount != 2 {
		t.Fatalf("candidate count = %v, want 2", req.CandidateCount)
	}
	if len(req.Messages) != 1 || len(req.Messages[0].Content) != 2 {
		t.Fatalf("messages = %+v, want one image part and the prompt", req.Messages)
	}
	image := req.Messages[0].Content[0]
	if image.Kind != llmprotocol.ContentImage || image.MediaType != "image/png" ||
		image.Data != base64.StdEncoding.EncodeToString(rawImg) {
		t.Fatalf("image part = %+v, want inline png media", image)
	}
	if text := req.Messages[0].Content[1]; text.Kind != llmprotocol.ContentText || text.Text != "Change the background to a sunny beach" {
		t.Fatalf("prompt part = %+v", text)
	}
}

// Multiple images may arrive as repeated image fields or image[]/image[N]
// fields; they stay in the order the client sent them.
func TestImageEditsCodecDecodesMultipartMultipleImages(t *testing.T) {
	first, second := []byte{1, 2, 3}, []byte{4, 5, 6}
	for _, fields := range [][]string{
		{"image", "image"},
		{"image[]", "image[]"},
		{"image[0]", "image[1]"},
	} {
		var buf bytes.Buffer
		writer := multipart.NewWriter(&buf)
		_ = writer.WriteField("model", "qwen-image-edit-2511")
		_ = writer.WriteField("prompt", "Combine them")
		for i, name := range fields {
			h := make(textproto.MIMEHeader)
			h.Set("Content-Disposition", `form-data; name="`+name+`"; filename="input.png"`)
			h.Set("Content-Type", "image/png")
			part, err := writer.CreatePart(h)
			if err != nil {
				t.Fatal(err)
			}
			if i == 0 {
				_, _ = part.Write(first)
			} else {
				_, _ = part.Write(second)
			}
		}
		_ = writer.Close()

		req, _, _, err := ImageEditsCodec{}.DecodeRequest(buf.Bytes(), llmprotocol.DefaultPolicy())
		if err != nil {
			t.Fatalf("%v: DecodeRequest: %v", fields, err)
		}
		content := req.Messages[0].Content
		if len(content) != 3 ||
			content[0].Data != base64.StdEncoding.EncodeToString(first) ||
			content[1].Data != base64.StdEncoding.EncodeToString(second) {
			t.Fatalf("%v: content = %+v, want both images in order", fields, content)
		}
	}
}

// A multipart edit without a prompt or without any image is refused as a
// client request error, like the JSON framing.
func TestImageEditsCodecRejectsIncompleteMultipartRequest(t *testing.T) {
	var buf bytes.Buffer
	writer := multipart.NewWriter(&buf)
	_ = writer.WriteField("model", "qwen-image-edit-2511")
	_ = writer.WriteField("prompt", "Change the background")
	_ = writer.Close()

	_, _, _, err := ImageEditsCodec{}.DecodeRequest(buf.Bytes(), llmprotocol.DefaultPolicy())
	if err == nil || !strings.Contains(err.Error(), "input image is required") {
		t.Fatalf("multipart edit without an image = %v, want an invalid_images_request error", err)
	}
}

// The registered engine routes /v1/images/edits ingress bodies through the
// image_edits codec's mutation decode; a multipart edit must decode there.
func TestImageEditsMultipartDecodesThroughTheRegisteredEngine(t *testing.T) {
	var buf bytes.Buffer
	writer := multipart.NewWriter(&buf)
	_ = writer.WriteField("model", "qwen-image-edit-2511")
	_ = writer.WriteField("prompt", "Make it blue")
	h := make(textproto.MIMEHeader)
	h.Set("Content-Disposition", `form-data; name="image"; filename="in.png"`)
	h.Set("Content-Type", "image/png")
	part, err := writer.CreatePart(h)
	if err != nil {
		t.Fatal(err)
	}
	_, _ = part.Write([]byte{0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a})
	_ = writer.Close()

	req, _, _, err := NewBuiltinEngine().DecodeRequestForMutation(llmprotocol.OpenAIImageEditsV1, buf.Bytes())
	if err != nil {
		t.Fatalf("ingress multipart image edit: %v", err)
	}
	if req.Model != "qwen-image-edit-2511" || req.ImageGeneration == nil || req.ImageGeneration.Action != "edit" {
		t.Fatalf("decoded %+v", req)
	}
}

func TestImageEditsRejectMaskLoss(t *testing.T) {
	engine := NewBuiltinEngine()
	var buf bytes.Buffer
	w := multipart.NewWriter(&buf)
	_ = w.WriteField("model", "editor")
	_ = w.WriteField("prompt", "Make it blue")
	_ = w.WriteField("image", "data:image/png;base64,AQ==")
	part, err := w.CreateFormFile("mask", "mask.png")
	if err != nil {
		t.Fatal(err)
	}
	_, _ = part.Write([]byte{1})
	_ = w.Close()
	jsonEdit := []byte(`{"model":"editor","image":"data:image/png;base64,AQ==","prompt":"Make it blue","mask":"data:image/png;base64,Ag=="}`)
	for _, body := range [][]byte{buf.Bytes(), jsonEdit} {
		_, _, _, err := engine.DecodeRequestForMutation(llmprotocol.OpenAIImageEditsV1, body)
		requireProtocolErrorCode(t, err, "invalid_images_request")
		if !strings.Contains(err.Error(), "mask") {
			t.Errorf("error does not identify the unsupported mask: %v", err)
		}
	}
}

func TestResponsesMaskCannotBeDroppedOnImageEditsDispatch(t *testing.T) {
	engine := NewBuiltinEngine()
	body := []byte(`{
		"model":"editor",
		"input":[{"role":"user","content":[
			{"type":"input_image","image_url":"data:image/png;base64,AQ=="},
			{"type":"input_text","text":"Make it blue"}
		]}],
		"tools":[{"type":"image_generation","action":"edit","input_image_mask":{"image_url":"data:image/png;base64,Ag=="}}]
	}`)
	req, env, _, err := engine.DecodeRequestForMutation(llmprotocol.OpenAIResponsesV1, body)
	if err != nil {
		t.Fatal(err)
	}
	out, err := engine.EncodeRequest(llmprotocol.OpenAIImageEditsV1, req, env)
	requireProtocolErrorCode(t, err, "unsupported_downstream_translation")
	if !strings.Contains(err.Error(), "input_image_mask") || len(out.Body) != 0 {
		t.Errorf("masked Responses edit produced %d bytes, err = %v", len(out.Body), err)
	}
}

// A JSON-framed edit carries the input image as a data URL; the neutral
// request keeps it as inline media that ValidateRequest accepts.
func TestImageEditsCodecDecodesJSONDataURL(t *testing.T) {
	rawImg := []byte{0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a}
	body := `{"model":"qwen-image-edit-2511","prompt":"Make it blue","image":"data:image/png;base64,` + base64.StdEncoding.EncodeToString(rawImg) + `"}`
	req, _, _, err := NewBuiltinEngine().DecodeRequestForMutation(llmprotocol.OpenAIImageEditsV1, []byte(body))
	if err != nil {
		t.Fatalf("JSON data URL image edit: %v", err)
	}
	image := req.Messages[0].Content[0]
	if image.Kind != llmprotocol.ContentImage || image.MediaType != "image/png" || image.Data != base64.StdEncoding.EncodeToString(rawImg) {
		t.Fatalf("image part = %+v, want inline png media", image)
	}
}
