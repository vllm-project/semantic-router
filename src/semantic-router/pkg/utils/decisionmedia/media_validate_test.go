package decisionmedia

import (
	"encoding/base64"
	"encoding/json"
	"math/rand"
	"strings"
	"testing"
)

// decodedValue is the canonical URL and size a payload has when it is decoded
// and encoded again, which validation must agree with.
func decodedValue(payload string) (string, int, bool) {
	data, err := base64.StdEncoding.Strict().DecodeString(payload)
	if err != nil || len(data) == 0 || !signature("image/png", data) {
		return "", 0, false
	}
	return "data:image/png;base64," + base64.StdEncoding.EncodeToString(data), len(data), true
}

func checkPayload(t *testing.T, payload string) {
	t.Helper()
	want, size, ok := decodedValue(payload)
	for _, source := range []*Source{
		{Kind: "image", MediaType: "image/png", Data: payload},
		{Kind: "image", URL: "data:image/png;base64," + payload},
		{Kind: "image", URL: "DATA:Image/PNG;Base64," + payload},
	} {
		source.validate()
		if (source.reason == "") != ok || source.value != want || source.size != size {
			t.Fatalf("payload %q: reason %q, size %d, value %q; want valid %v, size %d, value %q", payload, source.reason, source.size, source.value, ok, size, want)
		}
	}
}

func FuzzValidationMatchesDecoding(f *testing.F) {
	valid := base64.StdEncoding.EncodeToString([]byte("\x89PNG\r\n\x1a\n and some pixels"))
	for _, seed := range []string{valid, valid + "\n", valid[:20] + "\r\n" + valid[20:], valid + "====", valid + "\n\n\n\n", valid[:len(valid)-1], "", "\n\n\n\n", "====", strings.TrimRight(valid, "=")} {
		f.Add(seed)
	}
	f.Fuzz(checkPayload)
}

// Every byte at every place of a word is accepted only if base64 has it, and
// padding and trailing bits are as strict as the decoder's.
func TestValidationMatchesDecoding(t *testing.T) {
	random := rand.New(rand.NewSource(1))
	for size := 8; size < 60; size++ {
		data := make([]byte, size)
		random.Read(data)
		copy(data, "\x89PNG\r\n\x1a\n")
		valid := base64.StdEncoding.EncodeToString(data)
		checkPayload(t, valid)
		for at := range valid {
			for char := range 256 {
				changed := []byte(valid)
				changed[at] = byte(char)
				checkPayload(t, string(changed))
			}
			checkPayload(t, valid[:at]+"\r\n"+valid[at:])
			checkPayload(t, valid[:at])
		}
	}
}

// A string called plain is its own JSON encoding, and every character of a
// data URL is plain.
func TestPlainJSONIsItsOwnEncoding(t *testing.T) {
	const ofDataURLs = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=:;,-."
	for char := range 256 {
		for at := range 70 {
			value := []byte(strings.Repeat("A", 70))
			value[at] = byte(char)
			encoded, err := json.Marshal(string(value))
			if err != nil {
				t.Fatal(err)
			}
			plain := PlainJSON(string(value))
			if plain && string(encoded) != `"`+string(value)+`"` {
				t.Fatalf("byte %#x at %d is called plain but is escaped", char, at)
			}
			if !plain && strings.IndexByte(ofDataURLs, byte(char)) >= 0 {
				t.Fatalf("%q at %d is not called plain", char, at)
			}
		}
	}
}
