package agentmatrix

import (
	"bytes"
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strings"
)

// Ordered renders a JSON value with its members in the order they were sent. A
// provider puts a tool's schema and a call's arguments before its model in that
// order, so two requests that order them differently share no cached prefix:
// https://platform.claude.com/docs/en/build-with-claude/prompt-caching#troubleshooting-common-issues
func Ordered(raw []byte) string {
	if !json.Valid(raw) {
		return string(raw)
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	var out strings.Builder
	writeOrdered(&out, decoder)
	return out.String()
}

func writeOrdered(out *strings.Builder, decoder *json.Decoder) {
	token, _ := decoder.Token()
	switch value := token.(type) {
	case json.Delim:
		out.WriteString(value.String())
		for first := true; decoder.More(); first = false {
			if !first {
				out.WriteByte(',')
			}
			if value == '{' {
				name, _ := decoder.Token()
				out.WriteString(Encode(name))
				out.WriteByte(':')
			}
			writeOrdered(out, decoder)
		}
		end, _ := decoder.Token()
		fmt.Fprint(out, end)
	default:
		out.WriteString(Encode(value))
	}
}

// Sorted renders a JSON value with its members in the order of their names, to
// compare what two values mean.
func Sorted(raw []byte) string {
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	var value any
	if decoder.Decode(&value) != nil {
		return string(raw)
	}
	return Encode(value)
}

// Encode is value as JSON, without the escapes Go adds for HTML.
func Encode(value any) string {
	var out bytes.Buffer
	encoder := json.NewEncoder(&out)
	encoder.SetEscapeHTML(false)
	if err := encoder.Encode(value); err != nil {
		return fmt.Sprintf("%%!(%v)", err)
	}
	return strings.TrimSuffix(out.String(), "\n")
}

// text is a JSON string's value, and "" for anything else.
func text(raw json.RawMessage) string {
	var value string
	_ = json.Unmarshal(raw, &value)
	return value
}

// list is a JSON array's elements, and nil for anything else.
func list(raw json.RawMessage) []json.RawMessage {
	var values []json.RawMessage
	_ = json.Unmarshal(raw, &values)
	return values
}

// object is a JSON object's members, and nil for anything else.
func object(raw json.RawMessage) map[string]json.RawMessage {
	var members map[string]json.RawMessage
	_ = json.Unmarshal(raw, &members)
	return members
}

// picture is what a model sees of a part that is a picture, the same in every API:
// its data or its address. It is "" for any other part.
func picture(part map[string]json.RawMessage) string {
	seen := ""
	switch text(part["type"]) {
	case "image":
		source := object(part["source"])
		seen = text(source["data"]) + text(source["url"])
	case "image_url":
		seen = text(object(part["image_url"])["url"])
	case "input_image":
		seen = text(part["image_url"])
	default:
		return ""
	}
	if _, data, inline := strings.Cut(seen, ";base64,"); inline {
		seen = data
	}
	return "[picture " + seen + "]"
}

// given reports whether a member is there and not null.
func given(raw json.RawMessage) bool {
	return len(raw) > 0 && string(raw) != "null"
}

// sortedNames are an object's member names in order, so that what is said of
// them comes out the same in every run.
func sortedNames(members map[string]json.RawMessage) []string {
	return slices.Sorted(maps.Keys(members))
}
