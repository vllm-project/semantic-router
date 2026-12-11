package handlers

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"regexp"
	"strconv"
	"strings"
)

const redactedLogValue = "[REDACTED]"

// requestTextLogKeys are field names, folded by foldLogKey, whose values carry
// request or response text, or the conversation state built from it. A logs
// reader never sees them, whatever their shape.
var requestTextLogKeys = map[string]bool{
	"query": true, "cachedquery": true, "rewrittenquery": true, "originalquery": true, "userquery": true,
	"question": true, "prompt": true, "prompts": true, "systemprompt": true,
	"messages": true, "content": true, "contents": true, "text": true,
	"input": true, "inputs": true, "userinput": true, "instructions": true,
	"usercontent": true, "usermessage": true, "context": true, "conversation": true,
	"state": true, "metadata": true, "body": true, "requestbody": true, "responsebody": true,
	"choices": true, "delta": true, "arguments": true, "completion": true, "answer": true,
	"output": true, "outputs": true, "transcript": true, "history": true,
	"document": true, "documents": true, "snippet": true, "reasoningcontent": true, "thinking": true,
}

// secretLogKeySuffixes end the folded names of fields that carry credentials.
var secretLogKeySuffixes = []string{
	"authorization", "cookie", "token", "secret", "password", "passwd",
	"apikey", "credential", "credentials", "privatekey", "keyprefix",
}

var (
	// requestTextFieldPattern finds a request-text field written as
	// key=value in a text line, such as a formatted log message.
	requestTextFieldPattern = regexp.MustCompile(
		`(?i)\b(query|cached_query|rewritten_query|original_query|question|prompt|messages|message|content|text|input|instructions|user_content|state)=`)
	nextLogFieldPattern = regexp.MustCompile(`(,\s*|\s+)[A-Za-z_][A-Za-z0-9_.-]*=`)
	logEmailPattern     = regexp.MustCompile(`[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}`)
	// escapedJSONStringFieldPattern finds a "key":"value" pair of JSON that a
	// log line carries escaped, as a quoted body inside a quoted message.
	escapedJSONStringFieldPattern = regexp.MustCompile(`\\"([A-Za-z0-9_-]+)\\"\s*:\s*\\"((?:[^\\]|\\[^"])*)\\"`)
	// jsonKeyPattern finds a JSON key and its colon, plain or escaped, in a body
	// that does not decode.
	jsonKeyPattern = regexp.MustCompile(`(\\?)"([A-Za-z0-9_.-]{1,64})\\?"\s*:`)
	// quotedBodyStart finds a quoted string that holds a JSON object or array.
	quotedBodyStart = regexp.MustCompile(`"\s*[{\[]`)
)

// maxQuotedBodyDepth bounds how many quoted bodies inside quoted bodies are
// decoded.
const maxQuotedBodyDepth = 3

// foldLogKey folds a field name for comparison: lower case, without the
// separators naming styles differ in.
func foldLogKey(key string) string {
	return strings.NewReplacer("_", "", "-", "", ".", "", " ", "").Replace(strings.ToLower(key))
}

// logKeyIsSensitive reports whether a field's value is request text or a
// credential.
func logKeyIsSensitive(key string) bool {
	folded := foldLogKey(key)
	if requestTextLogKeys[folded] {
		return true
	}
	for _, suffix := range secretLogKeySuffixes {
		if strings.HasSuffix(folded, suffix) {
			return true
		}
	}
	return false
}

// redactJSONLogLine rewrites a JSON object line with every sensitive field's
// value replaced, keeping its fields in order, and reports whether line was
// one JSON object.
func redactJSONLogLine(line string) (string, bool) {
	trimmed := strings.TrimSpace(line)
	if !strings.HasPrefix(trimmed, "{") {
		return "", false
	}
	decoder := json.NewDecoder(strings.NewReader(trimmed))
	decoder.UseNumber()
	var out bytes.Buffer
	if err := rewriteLogJSONValue(decoder, &out); err != nil {
		return "", false
	}
	if _, err := decoder.Token(); err != io.EOF {
		return "", false
	}
	return out.String(), true
}

// rewriteLogJSONValue copies the next JSON value from decoder to out: the
// value of a sensitive field as a redaction marker, whatever its shape, and
// any other string through redactLogText.
func rewriteLogJSONValue(decoder *json.Decoder, out *bytes.Buffer) error {
	token, err := decoder.Token()
	if err != nil {
		return err
	}
	switch value := token.(type) {
	case json.Delim:
		closing := map[json.Delim]byte{'{': '}', '[': ']'}[value]
		out.WriteString(value.String())
		for first := true; decoder.More(); first = false {
			if !first {
				out.WriteByte(',')
			}
			if value == '{' {
				keyToken, keyErr := decoder.Token()
				if keyErr != nil {
					return keyErr
				}
				key, _ := keyToken.(string)
				writeLogJSONString(out, key)
				out.WriteByte(':')
				if logKeyIsSensitive(key) {
					var discarded json.RawMessage
					if err := decoder.Decode(&discarded); err != nil {
						return err
					}
					writeLogJSONString(out, redactedLogValue)
					continue
				}
			}
			if err := rewriteLogJSONValue(decoder, out); err != nil {
				return err
			}
		}
		if _, err := decoder.Token(); err != nil {
			return err
		}
		out.WriteByte(closing)
	case string:
		writeLogJSONString(out, redactLogText(value))
	case json.Number:
		out.WriteString(value.String())
	case bool:
		out.WriteString(strconv.FormatBool(value))
	case nil:
		out.WriteString("null")
	}
	return nil
}

func writeLogJSONString(out *bytes.Buffer, value string) {
	encoder := json.NewEncoder(out)
	encoder.SetEscapeHTML(false)
	_ = encoder.Encode(value)
	out.Truncate(out.Len() - 1) // Encode ends the value with a newline.
}

// redactEmbeddedLogJSON rewrites the JSON objects and arrays a text line
// carries, such as an upstream body inside an error message, as
// redactJSONLogLine does a whole line.
func redactEmbeddedLogJSON(text string) string {
	if !strings.ContainsAny(text, "{[") {
		return text
	}
	var out strings.Builder
	for attempts := 0; attempts < 64; attempts++ {
		start := strings.IndexAny(text, "{[")
		if start < 0 {
			break
		}
		decoder := json.NewDecoder(strings.NewReader(text[start:]))
		decoder.UseNumber()
		var rewritten bytes.Buffer
		err := rewriteLogJSONValue(decoder, &rewritten)
		if err != nil && (errors.Is(err, io.ErrUnexpectedEOF) || decoder.InputOffset() > 2) {
			// A body cut short, as a truncated record is, or one that does not
			// decode: nothing after its first sensitive key is shown.
			if cut, ok := cutAtSensitiveJSONKey(text[start:]); ok {
				out.WriteString(text[:start])
				out.WriteString(cut)
				return out.String()
			}
		}
		if err != nil || decoder.InputOffset() <= 2 {
			out.WriteString(text[:start+1])
			text = text[start+1:]
			continue
		}
		out.WriteString(text[:start])
		out.Write(rewritten.Bytes())
		text = text[start+int(decoder.InputOffset()):]
	}
	out.WriteString(text)
	return out.String()
}

// cutAtSensitiveJSONKey ends a body that does not decode at its first
// sensitive key, plain or escaped, with the key's value replaced and the rest
// dropped, and reports whether it held one.
func cutAtSensitiveJSONKey(body string) (string, bool) {
	for _, match := range jsonKeyPattern.FindAllStringSubmatchIndex(body, -1) {
		if !logKeyIsSensitive(body[match[4]:match[5]]) {
			continue
		}
		quote := `"`
		if match[3] > match[2] {
			quote = `\"`
		}
		return body[:match[1]] + quote + redactedLogValue + quote + runtimeLogTruncatedMarker, true
	}
	return "", false
}

// redactQuotedLogBodies decodes each quoted string of a line that holds a JSON
// object or array, such as a request body logged as one string, redacts it as
// a line, and writes it back quoted. A quoted body cut short is ended at its
// first sensitive key.
func redactQuotedLogBodies(text string, depth int) string {
	if depth >= maxQuotedBodyDepth || !strings.Contains(text, `"`) {
		return text
	}
	var out strings.Builder
	for attempts := 0; attempts < 64; attempts++ {
		match := quotedBodyStart.FindStringIndex(text)
		if match == nil {
			break
		}
		start := match[0]
		decoder := json.NewDecoder(strings.NewReader(text[start:]))
		var body string
		if err := decoder.Decode(&body); err != nil {
			if cut, ok := cutAtSensitiveJSONKey(text[start:]); ok {
				out.WriteString(text[:start])
				out.WriteString(cut)
				return out.String()
			}
			out.WriteString(text[:start+1])
			text = text[start+1:]
			continue
		}
		var rewritten bytes.Buffer
		writeLogJSONString(&rewritten, redactLogTextAt(body, depth+1))
		out.WriteString(text[:start])
		out.Write(rewritten.Bytes())
		text = text[start+int(decoder.InputOffset()):]
	}
	out.WriteString(text)
	return out.String()
}

// redactRequestTextFields replaces the value of each request-text field a
// text line writes as key=value: a quoted value whole, an unquoted one up to
// the next field or the end of the line.
func redactRequestTextFields(text string) string {
	var out strings.Builder
	for {
		match := requestTextFieldPattern.FindStringIndex(text)
		if match == nil {
			break
		}
		out.WriteString(text[:match[1]])
		rest := text[match[1]:]
		end := len(rest)
		if strings.HasPrefix(rest, `"`) {
			if unquoted, err := strconv.QuotedPrefix(rest); err == nil {
				end = len(unquoted)
			}
		} else if next := nextLogFieldPattern.FindStringIndex(rest); next != nil {
			end = next[0]
		}
		out.WriteString(redactedLogValue)
		text = rest[end:]
	}
	out.WriteString(text)
	return out.String()
}

// redactLogText removes credentials, request text and email addresses from
// free text: a log line that is not JSON, or one string inside a JSON line.
func redactLogText(text string) string {
	return redactLogTextAt(text, 0)
}

func redactLogTextAt(text string, depth int) string {
	text = redactQuotedLogBodies(text, depth)
	text = redactEmbeddedLogJSON(text)
	text = escapedJSONStringFieldPattern.ReplaceAllStringFunc(text, func(field string) string {
		parts := escapedJSONStringFieldPattern.FindStringSubmatch(field)
		if logKeyIsSensitive(parts[1]) {
			return `\"` + parts[1] + `\":\"` + redactedLogValue + `\"`
		}
		return field
	})
	text = redactURLsForLog(text)
	for _, rule := range runtimeLogCredentialPatterns {
		text = rule.pattern.ReplaceAllString(text, rule.replacement)
	}
	text = redactRequestTextFields(text)
	return logEmailPattern.ReplaceAllString(text, "[REDACTED EMAIL]")
}
