package extproc

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// errorExcerptFields reads the error object of an upstream error body that
// was cut short, as the fallback's bounded excerpt of a long reply is. It
// keeps the code, param and message that end before the cut, from the
// "error" member, or from the body itself when it is vLLM's flat error
// ("object": "error"). It returns nil for a body that is complete, whether or
// not it decodes, and for one that is not JSON up to the cut.
func errorExcerptFields(body []byte) *llmprotocol.ProtocolError {
	decoder := json.NewDecoder(bytes.NewReader(body))
	decoder.UseNumber()
	var nested, flat llmprotocol.ProtocolError
	var sawError, flatError bool
	err := readJSONObject(decoder, func(name string) error {
		switch name {
		case "error":
			sawError = true
			return readJSONObject(decoder, func(name string) error {
				return readErrorMember(decoder, name, &nested)
			})
		case "object":
			value, err := jsonScalar(decoder)
			flatError = value == "error"
			return err
		default:
			return readErrorMember(decoder, name, &flat)
		}
	})
	switch {
	case !errors.Is(err, io.EOF) && !errors.Is(err, io.ErrUnexpectedEOF):
		return nil
	case !sawError && flatError:
		return &flat
	default:
		return &nested
	}
}

// readJSONObject calls member with the name of each member of the next
// value, which reads the member's value. A value that is not an object is
// skipped.
func readJSONObject(decoder *json.Decoder, member func(name string) error) error {
	token, err := decoder.Token()
	if err != nil {
		return err
	}
	if token != json.Delim('{') {
		return skipJSONValue(decoder, token)
	}
	for {
		token, err = decoder.Token()
		if err != nil {
			return err
		}
		name, ok := token.(string)
		if !ok {
			return nil
		}
		if err := member(name); err != nil {
			return err
		}
	}
}

// readErrorMember reads the value of the member name, keeping it in fields
// when it is the code, param or message.
func readErrorMember(decoder *json.Decoder, name string, fields *llmprotocol.ProtocolError) error {
	value, err := jsonScalar(decoder)
	if err != nil {
		return err
	}
	switch value := value.(type) {
	case string:
		switch name {
		case "code":
			fields.Code = value
		case "param":
			fields.Parameter = value
		case "message":
			fields.Message = value
		}
	case json.Number:
		if name == "code" {
			fields.Code = value.String()
		}
	}
	return nil
}

// jsonScalar reads the next value; an array or object is skipped and read as
// nil.
func jsonScalar(decoder *json.Decoder) (json.Token, error) {
	token, err := decoder.Token()
	if err != nil {
		return nil, err
	}
	if _, ok := token.(json.Delim); ok {
		return nil, skipJSONValue(decoder, token)
	}
	return token, nil
}

// skipJSONValue reads past the rest of a value whose first token is first.
func skipJSONValue(decoder *json.Decoder, first json.Token) error {
	if first != json.Delim('{') && first != json.Delim('[') {
		return nil
	}
	for depth := 1; depth > 0; {
		token, err := decoder.Token()
		if err != nil {
			return err
		}
		switch token {
		case json.Delim('{'), json.Delim('['):
			depth++
		case json.Delim('}'), json.Delim(']'):
			depth--
		}
	}
	return nil
}
