package protocolcodec

import (
	"bytes"
	"encoding/json"
	"math/rand"
	"os"
	"path/filepath"
	"reflect"
	"testing"
	"unicode/utf8"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/wirejson"
)

// Most documents are plain, and those are checked in one pass and read by
// wirejson. These hold that way to the checks and to encoding/json, which have
// every other document: what it takes, they take too, and read the same in it.

// recordedRequests are the bodies of real agents by the API they are for.
func recordedRequests(t *testing.T) map[string][]json.RawMessage {
	t.Helper()
	paths, err := filepath.Glob("../extproc/testdata/harness_sessions/*.json")
	require.NoError(t, err)
	require.NotEmpty(t, paths)
	bodies := map[string][]json.RawMessage{}
	for _, path := range paths {
		raw, err := os.ReadFile(path)
		require.NoError(t, err)
		var recording struct {
			Path     string `json:"path"`
			Requests []struct {
				Body json.RawMessage `json:"body"`
			} `json:"requests"`
		}
		require.NoError(t, json.Unmarshal(raw, &recording))
		for _, request := range recording.Requests {
			bodies[recording.Path] = append(bodies[recording.Path], request.Body)
		}
	}
	require.Len(t, bodies, 3)
	return bodies
}

var requestWires = map[string]func() any{
	"/v1/chat/completions":   func() any { return new(chatRequestWire) },
	"/v1/messages?beta=true": func() any { return new(anthropicRequestWire) },
	"/v1/responses":          func() any { return new(responsesRequestWire) },
}

// nestedWires are what the codecs read out of the parts of a request.
var nestedWires = []func() any{
	func() any { return new([]json.RawMessage) },
	func() any { return new(anthropicMessageWire) },
	func() any { return new(anthropicContentWire) },
	func() any { return new(anthropicToolWire) },
	func() any { return new(chatMessageWire) },
	func() any { return new(chatContentWire) },
	func() any { return new(chatToolWire) },
	func() any { return new(responsesItemWire) },
	func() any { return new(responsesContentWire) },
	func() any { return new(responsesToolWire) },
}

// requirePlainIsRight returns whether body is plain for a wire type.
func requirePlainIsRight(t *testing.T, body []byte, wire func() any, requireObject bool) bool {
	t.Helper()
	policy := llmprotocol.DefaultPolicy()
	got, want := wire(), wire()
	if !isPlainJSONDocument(body, policy, requireObject, reflect.TypeOf(got)) {
		return false
	}
	require.True(t, utf8.Valid(body), "%q", body)
	require.NoError(t, validateJSONUnicodeEscapes(body), "%q", body)
	require.NoError(t, walkJSONDocument(body, policy.Limits.JSONDepth, reflect.TypeOf(got)), "%q", body)
	requireSameValue(t, body, got, want)
	return true
}

// requireSameValue reads body both ways into got and want.
func requireSameValue(t *testing.T, body []byte, got, want any) {
	t.Helper()
	decoder := json.NewDecoder(bytes.NewReader(body))
	decoder.DisallowUnknownFields()
	err := decoder.Decode(want)
	if wirejson.Decode(body, got, wirejson.Options{Strict: true, Shared: true, Checked: true}) {
		require.NoError(t, err, "%T: %q", want, body)
		require.Equal(t, want, got, "%q", body)
	}
}

// partsOf calls visit with every object and array of a document.
func partsOf(body json.RawMessage, visit func(json.RawMessage)) {
	switch bytes.TrimLeft(body, " \t\r\n")[0] {
	case '{':
		visit(body)
		var members map[string]json.RawMessage
		_ = json.Unmarshal(body, &members)
		for _, member := range members {
			partsOf(member, visit)
		}
	case '[':
		visit(body)
		var elements []json.RawMessage
		_ = json.Unmarshal(body, &elements)
		for _, element := range elements {
			partsOf(element, visit)
		}
	}
}

func TestPlainRequestsReadAsEncodingJSONReadsThem(t *testing.T) {
	for path, bodies := range recordedRequests(t) {
		for index, body := range bodies {
			require.True(t, requirePlainIsRight(t, body, requestWires[path], true), "%s: request %d goes the long way", path, index)
			partsOf(body, func(part json.RawMessage) {
				for _, wire := range nestedWires {
					requireSameValue(t, part, wire(), wire())
				}
			})
		}
	}
}

func TestBrokenRequestsAreNoPlainOnes(t *testing.T) {
	random, plain := rand.New(rand.NewSource(11)), 0
	const odd = "\"\\{}[],:0-1.eEtfnu \n\t\x00\x7f\xe2\xff<&aZ"
	for path, bodies := range recordedRequests(t) {
		for range 4_000 {
			body := bytes.Clone(bodies[random.Intn(len(bodies))])
			at := random.Intn(len(body))
			switch random.Intn(4) {
			case 0:
				body[at] = odd[random.Intn(len(odd))]
			case 1:
				body = append(body[:at:at], body[min(at+1+random.Intn(4), len(body)):]...)
			case 2:
				body = append(body[:at:at], append([]byte{odd[random.Intn(len(odd))]}, body[at:]...)...)
			case 3: // a member or an element twice, with luck
				end := min(at+1+random.Intn(60), len(body))
				body = append(body[:end:end], append([]byte(","), body[at:]...)...)
			}
			if requirePlainIsRight(t, body, requestWires[path], true) {
				plain++
			}
		}
	}
	require.NotZero(t, plain, "every change broke the document")
}
