package protocolcodec

import (
	"bytes"
	"encoding/base64"
	"io"
	"mime/multipart"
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
