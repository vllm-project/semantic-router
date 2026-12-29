package protocolcodec

import (
	"bytes"
	"encoding/json"
	"errors"
	"reflect"
	"strings"
	"unicode/utf8"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// A clean Chat stream chunk under the default provider policy costs four
// reads today: the validation token walk, the unknown-field strip (a map decode
// of every struct level), an exact-name walk, and the decode itself.
// decodeChatChunkSinglePass replaces the three validation reads with one scan:
// syntax, depth, case-folded duplicate keys, and exact member names and value
// shapes from exactJSONStructFields. The chunk is then decoded once by the
// standard library with DisallowUnknownFields.
//
// Only a default-policy chunk with no unknown member and no usage alias takes
// this path. Unknown fields, escaped object keys, shape mismatches, the
// aliasChatUsageCounters rewrite and every scan or decode error fall back to
// decodeProviderJSONCanonical, so the dropped-field diagnostics and the error
// precedence stay exactly the same.

var errChunkScanFallback = errors.New("chat chunk scanner falls back")

type chatChunkJSONScanner struct {
	data     []byte
	pos      int
	maxDepth int
}

func (s *chatChunkJSONScanner) skipSpace() {
	for s.pos < len(s.data) {
		switch s.data[s.pos] {
		case ' ', '\t', '\n', '\r':
			s.pos++
		default:
			return
		}
	}
}

// isHexDigit and scanJSONString recognize the string grammar encoding/json
// accepts. Escaped keys fall back so case-folded duplicate detection sees the
// decoded key exactly as json.Decoder.Token would.
func isHexDigit(c byte) bool {
	return c >= '0' && c <= '9' || c >= 'a' && c <= 'f' || c >= 'A' && c <= 'F'
}

func (s *chatChunkJSONScanner) scanString() ([]byte, error) {
	if s.pos >= len(s.data) || s.data[s.pos] != '"' {
		return nil, errChunkScanFallback
	}
	start := s.pos
	s.pos++
	for s.pos < len(s.data) {
		c := s.data[s.pos]
		switch {
		case c == '"':
			s.pos++
			return s.data[start+1 : s.pos-1], nil
		case c == '\\':
			s.pos++
			if s.pos >= len(s.data) {
				return nil, errChunkScanFallback
			}
			switch s.data[s.pos] {
			case '"', '\\', '/', 'b', 'f', 'n', 'r', 't':
				s.pos++
			case 'u':
				if s.pos+4 >= len(s.data) {
					return nil, errChunkScanFallback
				}
				for k := 1; k <= 4; k++ {
					if !isHexDigit(s.data[s.pos+k]) {
						return nil, errChunkScanFallback
					}
				}
				s.pos += 5
			default:
				return nil, errChunkScanFallback
			}
		case c < 0x20:
			return nil, errChunkScanFallback
		default:
			s.pos++
		}
	}
	return nil, errChunkScanFallback
}

func (s *chatChunkJSONScanner) scanNumber() error {
	start := s.pos
	if s.pos < len(s.data) && s.data[s.pos] == '-' {
		s.pos++
	}
	if s.pos >= len(s.data) {
		return errChunkScanFallback
	}
	switch {
	case s.data[s.pos] == '0':
		s.pos++
	case s.data[s.pos] >= '1' && s.data[s.pos] <= '9':
		for s.pos < len(s.data) && s.data[s.pos] >= '0' && s.data[s.pos] <= '9' {
			s.pos++
		}
	default:
		return errChunkScanFallback
	}
	if s.pos < len(s.data) && s.data[s.pos] == '.' {
		s.pos++
		if s.pos >= len(s.data) || s.data[s.pos] < '0' || s.data[s.pos] > '9' {
			return errChunkScanFallback
		}
		for s.pos < len(s.data) && s.data[s.pos] >= '0' && s.data[s.pos] <= '9' {
			s.pos++
		}
	}
	if s.pos < len(s.data) && (s.data[s.pos] == 'e' || s.data[s.pos] == 'E') {
		s.pos++
		if s.pos < len(s.data) && (s.data[s.pos] == '+' || s.data[s.pos] == '-') {
			s.pos++
		}
		if s.pos >= len(s.data) || s.data[s.pos] < '0' || s.data[s.pos] > '9' {
			return errChunkScanFallback
		}
		for s.pos < len(s.data) && s.data[s.pos] >= '0' && s.data[s.pos] <= '9' {
			s.pos++
		}
	}
	if s.pos == start {
		return errChunkScanFallback
	}
	return nil
}

func (s *chatChunkJSONScanner) literal(text string) error {
	if s.pos+len(text) > len(s.data) || string(s.data[s.pos:s.pos+len(text)]) != text {
		return errChunkScanFallback
	}
	s.pos += len(text)
	return nil
}

func (s *chatChunkJSONScanner) value(depth int, shape reflect.Type) error {
	if s.maxDepth <= 0 || depth > s.maxDepth {
		return errChunkScanFallback
	}
	s.skipSpace()
	if s.pos >= len(s.data) {
		return errChunkScanFallback
	}
	switch c := s.data[s.pos]; c {
	case '{':
		if shape != nil && shape.Kind() != reflect.Struct {
			return errChunkScanFallback
		}
		return s.object(depth, shape)
	case '[':
		if shape != nil && shape.Kind() != reflect.Slice && shape.Kind() != reflect.Array {
			return errChunkScanFallback
		}
		return s.array(depth, shape)
	case '"':
		_, err := s.scanString()
		return err
	case 't':
		return s.literal("true")
	case 'f':
		return s.literal("false")
	case 'n':
		return s.literal("null")
	default:
		if c != '-' && (c < '0' || c > '9') {
			return errChunkScanFallback
		}
		return s.scanNumber()
	}
}

func (s *chatChunkJSONScanner) object(depth int, shape reflect.Type) error {
	s.pos++ // {
	s.skipSpace()
	if s.pos < len(s.data) && s.data[s.pos] == '}' {
		s.pos++
		return nil
	}
	var fields map[string]jsonStructField
	if shape != nil {
		fields = exactJSONStructFields(shape)
	}
	seen := make(map[string]struct{}, 8)
	for {
		s.skipSpace()
		rawKey, err := s.scanString()
		if err != nil {
			return err
		}
		// Escaped keys must be compared after decoding; let the old walker do it.
		if bytes.IndexByte(rawKey, '\\') >= 0 {
			return errChunkScanFallback
		}
		key := string(rawKey)
		canonicalKey := strings.ToLower(key)
		if _, duplicate := seen[canonicalKey]; duplicate {
			return errChunkScanFallback
		}
		seen[canonicalKey] = struct{}{}
		s.skipSpace()
		if s.pos >= len(s.data) || s.data[s.pos] != ':' {
			return errChunkScanFallback
		}
		s.pos++
		var memberShape reflect.Type
		if fields != nil {
			memberType, known := fields[key]
			if !known {
				return errChunkScanFallback
			}
			memberShape = exactJSONShape(memberType.typeOf)
		}
		if err := s.value(depth+1, memberShape); err != nil {
			return err
		}
		s.skipSpace()
		if s.pos >= len(s.data) {
			return errChunkScanFallback
		}
		switch s.data[s.pos] {
		case ',':
			s.pos++
			continue
		case '}':
			s.pos++
			return nil
		default:
			return errChunkScanFallback
		}
	}
}

func (s *chatChunkJSONScanner) array(depth int, shape reflect.Type) error {
	s.pos++ // [
	s.skipSpace()
	if s.pos < len(s.data) && s.data[s.pos] == ']' {
		s.pos++
		return nil
	}
	var elementShape reflect.Type
	if shape != nil {
		elementShape = exactJSONShape(shape.Elem())
	}
	for {
		if err := s.value(depth+1, elementShape); err != nil {
			return err
		}
		s.skipSpace()
		if s.pos >= len(s.data) {
			return errChunkScanFallback
		}
		switch s.data[s.pos] {
		case ',':
			s.pos++
			continue
		case ']':
			s.pos++
			return nil
		default:
			return errChunkScanFallback
		}
	}
}

// scanChatChunk validates one object against shape. Any doubt returns false so
// the caller uses the existing path.
func scanChatChunk(body []byte, shape reflect.Type, maximumDepth int) bool {
	if maximumDepth <= 0 {
		return false
	}
	s := chatChunkJSONScanner{data: body, maxDepth: maximumDepth}
	s.skipSpace()
	if s.pos >= len(s.data) || s.data[s.pos] != '{' {
		return false
	}
	if err := s.object(0, shape); err != nil {
		return false
	}
	s.skipSpace()
	return s.pos == len(s.data)
}

// decodeChatChunkSinglePass attempts the default-policy Chat chunk fast path.
// It reports handled=false whenever the chunk needs the tolerant strip path,
// the usage alias rewrite, or the original error reporting.
//
// It decodes into a scratch chunk and assigns it only on success, so a
// fallback after a failed scan or decode never leaves partial state behind.
func decodeChatChunkSinglePass(body []byte, target *chatChunkWire, policy llmprotocol.Policy) ([]byte, []string, bool) {
	if policy.UnknownFields != llmprotocol.UnknownReject || policy.RejectUnknownUpstreamFields {
		return nil, nil, false
	}
	if len(body) == 0 || len(body) > policy.Limits.BodyBytes {
		return nil, nil, false
	}
	if !hasJSONObjectEnvelope(body) {
		return nil, nil, false
	}
	if !utf8.Valid(body) {
		return nil, nil, false
	}
	if err := validateJSONUnicodeEscapes(body); err != nil {
		return nil, nil, false
	}
	// aliasChatUsageCounters only rewrites usage counters with these names.
	if bytes.Contains(body, []byte(`"input_tokens"`)) || bytes.Contains(body, []byte(`"output_tokens"`)) {
		return nil, nil, false
	}
	if !scanChatChunk(body, exactJSONShape(reflect.TypeOf(target)), policy.Limits.JSONDepth) {
		return nil, nil, false
	}
	var probe chatChunkWire
	decoder := json.NewDecoder(bytes.NewReader(body))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&probe); err != nil {
		return nil, nil, false
	}
	if err := requireEOF(decoder); err != nil {
		return nil, nil, false
	}
	*target = probe
	return body, nil, true
}
