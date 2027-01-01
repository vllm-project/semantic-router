package extproc

import (
	"bytes"
	"mime/multipart"
	"net/textproto"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

// sdkImageEdit is POST /v1/images/edits as the OpenAI SDKs send it:
// multipart/form-data with the model, the prompt and the image file.
func sdkImageEdit(t *testing.T, model, prompt string, image []byte) string {
	t.Helper()
	var body bytes.Buffer
	writer := multipart.NewWriter(&body)
	require.NoError(t, writer.WriteField("model", model))
	require.NoError(t, writer.WriteField("prompt", prompt))
	header := make(textproto.MIMEHeader)
	header.Set("Content-Disposition", `form-data; name="image"; filename="photo.png"`)
	header.Set("Content-Type", "image/png")
	part, err := writer.CreatePart(header)
	require.NoError(t, err)
	_, err = part.Write(image)
	require.NoError(t, err)
	require.NoError(t, writer.Close())
	return body.String()
}

// An image edit sent by an OpenAI SDK passes the whole request path: it is
// decoded at ingress, routed to the image-edit decision and dispatched to its
// model, which receives the client's image and prompt in its own multipart
// body.
func TestAnSDKImageEditReachesTheImageEditsModel(t *testing.T) {
	cfg, err := config.ParseYAMLBytes([]byte(`
version: v0.5
providers:
  defaults:
    model: editor
  models:
    - name: editor
      provider_model_id: provider-image-edit
      api_format: image_edits
      capabilities: [image_generation, image_input]
      backend_refs: [{name: b, provider: openai, endpoint: "https://api.example.com/v1"}]
recipes:
  - name: default
    decisions:
      - name: image_edit
        rules: {operator: AND, conditions: []}
        output: {kind: image, action: edit}
        modelRefs: [{model: editor}]
`))
	require.NoError(t, err)
	router, err := buildOpenAIRouterFromConfig(cfg)
	require.NoError(t, err)
	t.Cleanup(func() { _ = router.Close() })
	router.CredentialResolver = newTestCredentialResolver(cfg)

	png := []byte{0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a, 0x01, 0x02, 0x03}
	reply := sendRequest(t, router, imagesEditsPath, sdkImageEdit(t, config.DefaultEntrypointModel, "Change the sky to sunset", png),
		&RequestContext{Headers: map[string]string{}})
	if immediate := reply.GetImmediateResponse(); immediate != nil {
		t.Fatalf("the image edit was answered by the router: %d %s", immediate.GetStatus().GetCode(), immediate.GetBody())
	}
	dispatch := reply.GetRequestBody().GetResponse()
	upstream := string(dispatch.GetBodyMutation().GetBody())
	require.Contains(t, upstream, "Change the sky to sunset")
	require.Contains(t, upstream, string(png), "the client's image did not reach the model")
	require.Contains(t, upstream, `name="model"`)
	require.Contains(t, upstream, "provider-image-edit")
	contentType := headerValuesByName(dispatch.GetHeaderMutation().GetSetHeaders())["content-type"]
	require.True(t, strings.HasPrefix(contentType, "multipart/form-data; boundary="+protocolcodec.ImageEditsMultipartBoundary),
		"content-type = %q", contentType)
}
