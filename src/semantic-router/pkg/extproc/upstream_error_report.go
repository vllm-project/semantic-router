package extproc

import (
	"bytes"
	"encoding/json"
	"mime"
	"slices"
	"strconv"
	"strings"
	"unicode"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
)

const (
	// upstreamErrorMessageRunes bounds the excerpt of an upstream error's
	// message the Router keeps.
	upstreamErrorMessageRunes = 160
	// upstreamErrorFieldRunes bounds an error's type, code, param, content
	// type and each top-level key.
	upstreamErrorFieldRunes = 64
	// upstreamErrorKeys bounds how many top-level keys are kept.
	upstreamErrorKeys = 16
	// upstreamErrorReadBytes bounds the reply the Router reads for fields; a
	// longer one keeps only its status, type and size.
	upstreamErrorReadBytes = 64 << 10
)

// upstreamErrorFields are the error type, code, param and message an upstream
// error reply names, read from the shapes providers and gateways write, and
// the reply's top-level keys when it is a JSON object.
type upstreamErrorFields struct {
	errorType, code, param, message string
	keys                            []string
}

// noteUpstreamError records the upstream error reply a request got, the first
// one when a fallback brings others: in Replay's route diagnostics and as a
// structured error event, without the reply's text. body is the reply with
// the caller's credential redacted.
func (r *OpenAIRouter) noteUpstreamError(ctx *RequestContext, body []byte) {
	if ctx == nil || ctx.upstreamError != nil {
		return
	}
	source, _ := responseWireFormats(ctx)
	decoded := false
	if engine, err := r.protocolEngineForBackend(ctx); err == nil {
		_, _, decodeErr := engine.DecodeTransportError(source, body)
		decoded = decodeErr == nil
	}
	report := describeUpstreamError(ctx.UpstreamStatusCode, ctx.UpstreamContentType, body, source, decoded)
	report.Model = ctx.RequestModel
	ctx.upstreamError = &report
	logging.ComponentErrorEvent("extproc", "upstream_error_reply", map[string]interface{}{
		"request_id":   ctx.RequestID,
		"model":        report.Model,
		"status":       report.Status,
		"content_type": report.ContentType,
		"bytes":        report.Bytes,
		"wire_format":  report.WireFormat,
		"decoded":      report.Decoded,
		"type":         report.Type,
		"code":         report.Code,
		"param":        report.Param,
		"message":      report.Message,
		"keys":         report.Keys,
	})
	r.recordReplayUpstreamError(ctx, report)
}

func (r *OpenAIRouter) recordReplayUpstreamError(ctx *RequestContext, report routerreplay.UpstreamError) {
	if ctx.RouterReplayID == "" {
		return
	}
	recorder := ctx.RouterReplayRecorder
	if recorder == nil {
		recorder = r.ReplayRecorder
	}
	if recorder == nil {
		return
	}
	if err := recorder.UpdateUpstreamError(ctx.RouterReplayID, report); err != nil {
		logging.ComponentErrorEvent("extproc", "router_replay_upstream_error_update_failed", map[string]interface{}{
			"request_id": ctx.RequestID,
			"replay_id":  ctx.RouterReplayID,
			"error":      err.Error(),
		})
	}
}

// describeUpstreamError is what the Router keeps of an upstream error reply:
// its status, media type, size and wire format, whether the wire format's
// codec read it, and the fields it names, the message without what it quotes
// and cut short. The top-level keys are kept only for a reply the codec could
// not read, to show what came instead.
func describeUpstreamError(
	status int,
	contentType string,
	body []byte,
	format llmprotocol.WireFormat,
	decoded bool,
) routerreplay.UpstreamError {
	fields := readUpstreamErrorFields(body)
	report := routerreplay.UpstreamError{
		Status:      status,
		ContentType: upstreamMediaType(contentType),
		Bytes:       len(body),
		WireFormat:  string(format),
		Decoded:     decoded,
		Type:        scrubUpstreamErrorText(fields.errorType, upstreamErrorFieldRunes),
		Code:        scrubUpstreamErrorText(fields.code, upstreamErrorFieldRunes),
		Param:       scrubUpstreamErrorText(fields.param, upstreamErrorFieldRunes),
		Message:     scrubUpstreamErrorText(fields.message, upstreamErrorMessageRunes),
	}
	if !decoded {
		report.Keys = fields.keys
	}
	return report
}

// readUpstreamErrorFields reads an error reply's fields: Anthropic's and
// OpenAI's error object, the flat object vLLM, Google and others write, the
// provider's reply inside a gateway's envelope (response), and a provider's
// error a gateway quotes inside its own message.
func readUpstreamErrorFields(body []byte) upstreamErrorFields {
	body = bytes.TrimSpace(body)
	if len(body) == 0 || len(body) > upstreamErrorReadBytes || body[0] != '{' {
		return upstreamErrorFields{}
	}
	fields, ok := readErrorObject(body, 2)
	if !ok {
		return upstreamErrorFields{}
	}
	return fields
}

func readErrorObject(body []byte, depth int) (upstreamErrorFields, bool) {
	var object map[string]json.RawMessage
	if json.Unmarshal(body, &object) != nil {
		return upstreamErrorFields{}, false
	}
	fields := upstreamErrorFields{keys: topLevelKeys(object)}
	if nested, ok := object["error"]; ok {
		var inner map[string]json.RawMessage
		if json.Unmarshal(nested, &inner) == nil {
			fields.fill(inner)
		} else if text, ok := errorFieldText(nested); ok {
			fields.message = text
		}
	}
	// Anthropic's envelope says type "error" around the error's own type.
	if text, _ := errorFieldText(object["type"]); text == "error" {
		delete(object, "type")
	}
	fields.fill(object)
	if depth > 0 && fields.errorType == "" && fields.code == "" {
		if inner, ok := embeddedErrorObject(object["response"]); ok {
			if found, ok := readErrorObject(inner, depth-1); ok {
				fields.adopt(found, false)
			}
		}
	}
	if depth > 0 {
		if start := strings.IndexByte(fields.message, '{'); start >= 0 {
			if end := strings.LastIndexByte(fields.message, '}'); end > start {
				if found, ok := readErrorObject([]byte(fields.message[start:end+1]), depth-1); ok && found.message != "" {
					prefix := strings.TrimRight(strings.TrimSpace(fields.message[:start]), " -:")
					fields.adopt(found, true)
					fields.message = strings.TrimSpace(prefix + ": " + found.message)
				}
			}
		}
	}
	return fields, true
}

// fill takes the fields object names that fields lacks. A gateway's "None"
// or "null" in place of a value names nothing, and a numeric status is the
// HTTP status, not a type.
func (fields *upstreamErrorFields) fill(object map[string]json.RawMessage) {
	take := func(target *string, names ...string) {
		for _, name := range names {
			if *target != "" {
				return
			}
			text, _ := errorFieldText(object[name])
			if text == "None" || text == "null" || name == "status" && numericText(text) {
				continue
			}
			*target = text
		}
	}
	take(&fields.errorType, "type", "status")
	take(&fields.code, "code", "error_code")
	take(&fields.param, "param")
	take(&fields.message, "message", "detail", "error_description")
}

func numericText(text string) bool {
	_, err := strconv.ParseFloat(text, 64)
	return err == nil
}

// adopt takes another object's fields where fields lacks them, its message
// too when replace is false.
func (fields *upstreamErrorFields) adopt(other upstreamErrorFields, replace bool) {
	for _, pair := range []struct{ target, value *string }{
		{&fields.errorType, &other.errorType}, {&fields.code, &other.code}, {&fields.param, &other.param},
	} {
		if *pair.target == "" {
			*pair.target = *pair.value
		}
	}
	if !replace && fields.message == "" {
		fields.message = other.message
	}
}

// embeddedErrorObject is the object raw holds, or the object a JSON string in
// raw spells, as a gateway writes a provider's reply.
func embeddedErrorObject(raw json.RawMessage) ([]byte, bool) {
	raw = bytes.TrimSpace(raw)
	if len(raw) > 0 && raw[0] == '{' {
		return raw, true
	}
	if text, ok := errorFieldText(raw); ok {
		text = strings.TrimSpace(text)
		return []byte(text), strings.HasPrefix(text, "{")
	}
	return nil, false
}

// errorFieldText is a JSON string's text, or a JSON number's digits.
func errorFieldText(raw json.RawMessage) (string, bool) {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 {
		return "", false
	}
	var text string
	if json.Unmarshal(raw, &text) == nil {
		return text, true
	}
	var number json.Number
	if json.Unmarshal(raw, &number) == nil {
		return number.String(), true
	}
	return "", false
}

// topLevelKeys are an object's keys in order, at most upstreamErrorKeys of
// them, each cut short.
func topLevelKeys(object map[string]json.RawMessage) []string {
	keys := make([]string, 0, len(object))
	for key := range object {
		keys = append(keys, scrubUpstreamErrorText(key, upstreamErrorFieldRunes))
	}
	slices.Sort(keys)
	if len(keys) > upstreamErrorKeys {
		keys = keys[:upstreamErrorKeys]
	}
	return keys
}

// upstreamMediaType is a Content-Type's media type alone, lower-cased.
func upstreamMediaType(contentType string) string {
	if contentType == "" {
		return ""
	}
	if mediaType, _, err := mime.ParseMediaType(contentType); err == nil {
		return scrubUpstreamErrorText(mediaType, upstreamErrorFieldRunes)
	}
	mediaType, _, _ := strings.Cut(contentType, ";")
	return scrubUpstreamErrorText(strings.ToLower(strings.TrimSpace(mediaType)), upstreamErrorFieldRunes)
}

// scrubUpstreamErrorText is text as the Router keeps it from an upstream
// error: without what it quotes, on one line without control characters, and
// at most limit characters.
func scrubUpstreamErrorText(text string, limit int) string {
	text = strings.Join(strings.FieldsFunc(withoutQuotedText(text), func(r rune) bool {
		return unicode.IsSpace(r) || unicode.IsControl(r)
	}), " ")
	runes := []rune(text)
	if len(runes) <= limit {
		return text
	}
	return strings.TrimSpace(string(runes[:limit-1])) + "…"
}

// withoutQuotedText replaces what text quotes with an ellipsis: between
// double quotes, backticks or typographic quotes, and between single quotes
// that open after a character that is not a letter or digit and close before
// one, so an apostrophe inside a word is kept. A quote that never closes
// drops the rest of the text.
func withoutQuotedText(text string) string {
	runes := []rune(text)
	var out strings.Builder
	for index := 0; index < len(runes); index++ {
		closing, ok := openingQuote(runes, index)
		if !ok {
			out.WriteRune(runes[index])
			continue
		}
		out.WriteRune(runes[index])
		out.WriteRune('…')
		end := closingQuote(runes, index+1, closing)
		if end < 0 {
			return out.String()
		}
		out.WriteRune(runes[end])
		index = end
	}
	return out.String()
}

func openingQuote(runes []rune, index int) (rune, bool) {
	switch runes[index] {
	case '"', '`':
		return runes[index], true
	case '“':
		return '”', true
	case '‘':
		return '’', true
	case '\'':
		return '\'', index == 0 || !quoteWordRune(runes[index-1])
	default:
		return 0, false
	}
}

func closingQuote(runes []rune, from int, closing rune) int {
	for index := from; index < len(runes); index++ {
		if runes[index] != closing {
			continue
		}
		if closing == '\'' && index+1 < len(runes) && quoteWordRune(runes[index+1]) {
			continue
		}
		return index
	}
	return -1
}

func quoteWordRune(r rune) bool {
	return unicode.IsLetter(r) || unicode.IsDigit(r)
}

// clientUpstreamErrorDetail says what came back in an error reply the
// client's protocol cannot carry: its size and media type, and the type, code
// and param it names, else its top-level keys.
func clientUpstreamErrorDetail(body []byte, contentType string) string {
	fields := readUpstreamErrorFields(body)
	detail := strconv.Itoa(len(body)) + " bytes"
	if mediaType := upstreamMediaType(contentType); mediaType != "" {
		detail += " of " + mediaType
	}
	var named []string
	for _, field := range []struct{ name, value string }{
		{"type", fields.errorType}, {"code", fields.code}, {"param", fields.param},
	} {
		if value := scrubUpstreamErrorText(field.value, upstreamErrorFieldRunes); value != "" {
			named = append(named, field.name+" "+value)
		}
	}
	switch {
	case len(named) > 0:
		return detail + ": " + strings.Join(named, ", ")
	case len(fields.keys) > 0:
		return detail + " with keys " + strings.Join(fields.keys, ", ")
	default:
		return detail
	}
}
