package llmprotocol

import (
	"bytes"
	"encoding/json"
	"fmt"
	"slices"
	"strconv"
	"unicode/utf16"
	"unicode/utf8"
)

// customToolInput is the one property of the function a custom tool becomes
// for a backend that has only function tools.
const customToolInput = "input"

// ProjectCustomToolsAsFunctions gives a backend that has only function tools,
// such as Messages, each custom tool as a function with one string property,
// input, that carries the tool's free-form input. A custom call in the
// conversation becomes a call of that function with its input wrapped, and its
// output a function output; a forced custom tool becomes a forced function. A
// call the backend makes to one goes back to the client as the custom call it
// stands for (CustomTools). A grammar, which the backend cannot enforce, goes
// in the input's description, so the caller applies the projection to a
// grammar only when the operator lists LossyFieldCustomToolFormat, and must
// report the returned diagnostic.
func ProjectCustomToolsAsFunctions(request Request, target WireFormat) (Request, Diagnostics) {
	tools := customToolsAsFunctions(request.Tools)
	messages := customCallsAsFunctionCalls(request.Messages)
	choice := request.ToolChoice
	if choice.Kind == ToolKindCustom {
		choice.Kind = ""
	}
	if tools == nil && messages == nil && choice == request.ToolChoice {
		return request, nil
	}
	projected := request
	if tools != nil {
		projected.Tools = tools
	}
	if messages != nil {
		projected.Messages = messages
	}
	projected.ToolChoice = choice
	projected.Generation++ // The source envelope still carries the custom tools.
	grammars := CustomToolGrammars(request.Tools)
	if grammars == 0 {
		return projected, nil
	}
	return projected, Diagnostics{{
		Source: request.Trusted.SourceFormat,
		Target: target,
		Field:  LossyFieldCustomToolFormat,
		Action: DiagnosticApproximated,
		Reason: fmt.Sprintf("%d custom tool grammars sent in their input's description, which the backend cannot hold the input to", grammars),
	}}
}

// CustomToolGrammars counts the custom tools whose input follows a grammar.
func CustomToolGrammars(tools []Tool) int {
	count := 0
	for _, tool := range tools {
		if tool.Kind == ToolKindCustom && tool.CustomFormat != nil {
			count++
		}
	}
	return count
}

func customToolsAsFunctions(tools []Tool) []Tool {
	var projected []Tool
	for index, tool := range tools {
		if tool.Kind != ToolKindCustom {
			continue
		}
		if projected == nil {
			projected = slices.Clone(tools)
		}
		projected[index] = customToolAsFunction(tool)
	}
	return projected
}

func customToolAsFunction(tool Tool) Tool {
	description := "The tool's input, as free-form text."
	if format := tool.CustomFormat; format != nil {
		description = fmt.Sprintf("The tool's input, as free-form text that matches this %s grammar:\n%s", format.Syntax, format.Definition)
	}
	tool.InputSchema, _ = json.Marshal(map[string]any{
		"type":                 "object",
		"properties":           map[string]any{customToolInput: map[string]string{"type": "string", "description": description}},
		"required":             []string{customToolInput},
		"additionalProperties": false,
	})
	tool.Kind, tool.CustomFormat = "", nil
	return tool
}

func customCallsAsFunctionCalls(messages []Message) []Message {
	var projected []Message
	for index, message := range messages {
		content := customContentAsFunctions(message.Content)
		if content == nil {
			continue
		}
		if projected == nil {
			projected = slices.Clone(messages)
		}
		projected[index].Content = content
	}
	return projected
}

func customContentAsFunctions(contents []Content) []Content {
	var projected []Content
	for index, content := range contents {
		switch {
		case content.ToolCall != nil && content.ToolCall.Kind == ToolKindCustom:
			call := *content.ToolCall
			call.Kind, call.Arguments = "", WrapCustomToolInput(call.Arguments)
			content.ToolCall = &call
		case content.ToolResult != nil && content.ToolResult.Kind == ToolKindCustom:
			result := *content.ToolResult
			result.Kind = ""
			content.ToolResult = &result
		default:
			continue
		}
		if projected == nil {
			projected = slices.Clone(contents)
		}
		projected[index] = content
	}
	return projected
}

// WrapCustomToolInput is the arguments of the function call a custom call
// becomes: {"input": input}.
func WrapCustomToolInput(input string) string {
	var wrapped bytes.Buffer
	encoder := json.NewEncoder(&wrapped)
	encoder.SetEscapeHTML(false)
	_ = encoder.Encode(map[string]string{customToolInput: input})
	return string(bytes.TrimSuffix(wrapped.Bytes(), []byte("\n")))
}

// UnwrapCustomToolInput is the free-form input of a call to the function a
// custom tool became: its string input property, nothing for an empty object,
// and the arguments as they are when they hold no such property.
func UnwrapCustomToolInput(arguments string) string {
	var object map[string]json.RawMessage
	if json.Unmarshal([]byte(arguments), &object) != nil {
		return arguments
	}
	raw, found := object[customToolInput]
	if !found {
		if len(object) == 0 {
			return ""
		}
		return arguments
	}
	var input string
	if json.Unmarshal(raw, &input) != nil {
		return arguments
	}
	return input
}

// CustomTools are the flat names of a request's custom tools, which a backend
// sent ProjectCustomToolsAsFunctions calls as functions.
type CustomTools map[string]bool

// RequestCustomTools returns nil when no tool is a custom tool.
func RequestCustomTools(tools []Tool) CustomTools {
	var custom CustomTools
	for _, tool := range tools {
		if tool.Kind != ToolKindCustom {
			continue
		}
		if custom == nil {
			custom = make(CustomTools)
		}
		custom[tool.Name] = true
	}
	return custom
}

// RestoreCall returns the custom call a function call to a custom tool stands
// for. Any other call is returned as it is.
func (tools CustomTools) RestoreCall(call *ToolCall) *ToolCall {
	if call == nil || call.Kind != "" || !tools[call.Name] {
		return call
	}
	restored := *call
	restored.Kind, restored.KindKnown, restored.Arguments = ToolKindCustom, true, UnwrapCustomToolInput(call.Arguments)
	return &restored
}

// RestoreResponse restores every call in a response's output and alternatives.
func (tools CustomTools) RestoreResponse(response *Response) {
	if response == nil || len(tools) == 0 {
		return
	}
	tools.restoreOutput(response.Output)
	for _, alternative := range response.Alternatives {
		tools.restoreOutput(alternative)
	}
}

func (tools CustomTools) restoreOutput(items []OutputItem) {
	for _, item := range items {
		for index := range item.Content {
			item.Content[index].ToolCall = tools.RestoreCall(item.Content[index].ToolCall)
		}
	}
}

// CustomToolStream restores a streamed function call to a custom tool as the
// custom call it stands for. Its deltas carry the input's own text, read out
// of the JSON as it arrives, so they add up to the completed call's input.
type CustomToolStream struct {
	tools  CustomTools
	inputs map[int]*customInputStream
}

// Stream returns nil when there is no custom tool to restore.
func (tools CustomTools) Stream() *CustomToolStream {
	if len(tools) == 0 {
		return nil
	}
	return &CustomToolStream{tools: tools, inputs: make(map[int]*customInputStream)}
}

// Restore rewrites one event of the stream.
func (stream *CustomToolStream) Restore(event *Event) {
	if stream == nil || event == nil || event.ToolCall == nil {
		return
	}
	call := *event.ToolCall
	switch event.Type {
	case EventOutputItemStarted:
		if call.Kind != "" || !stream.tools[call.Name] {
			return
		}
		stream.inputs[event.ItemIndex] = &customInputStream{}
		// Messages opens a call with empty arguments, {}; the input follows
		// in deltas.
		call.Arguments = ""
	case EventToolCallDelta:
		input, found := stream.inputs[event.ItemIndex]
		if !found {
			return
		}
		call.Arguments = input.push(call.Arguments)
	case EventOutputItemCompleted:
		input, found := stream.inputs[event.ItemIndex]
		if !found {
			return
		}
		delete(stream.inputs, event.ItemIndex)
		call.Arguments = input.complete(call.Arguments)
	default:
		return
	}
	call.Kind, call.KindKnown = ToolKindCustom, true
	event.ToolCall = &call
}

// customInputStream reads the JSON of {"input": "..."} fragment by fragment
// and returns the input's text as far as it has arrived. Arguments of another
// shape stream nothing; their call's completion carries the input.
type customInputStream struct {
	state customInputState
	name  []byte
	// escape holds a string escape split between fragments, and high a high
	// surrogate waiting for its low half.
	escape []byte
	high   rune
	text   []byte
}

type customInputState int

const (
	customInputObject customInputState = iota
	customInputName
	customInputNameText
	customInputColon
	customInputValue
	customInputText
	customInputDone
	customInputOther
)

func (stream *customInputStream) push(fragment string) string {
	start := len(stream.text)
	for index := 0; index < len(fragment) && stream.state < customInputDone; index++ {
		stream.read(fragment[index])
	}
	return string(stream.text[start:])
}

func (stream *customInputStream) complete(arguments string) string {
	if stream.state == customInputDone {
		return string(stream.text)
	}
	return UnwrapCustomToolInput(arguments)
}

//nolint:cyclop // One state per token of {"input": "..."}.
func (stream *customInputStream) read(c byte) {
	space := c == ' ' || c == '\t' || c == '\n' || c == '\r'
	switch stream.state {
	case customInputObject:
		stream.expect(space, c == '{', customInputName)
	case customInputName:
		stream.expect(space, c == '"', customInputNameText)
	case customInputNameText:
		switch {
		case c == '"' && string(stream.name) == customToolInput:
			stream.state = customInputColon
		case c == '"' || c == '\\' || len(stream.name) == len(customToolInput):
			stream.state = customInputOther
		default:
			stream.name = append(stream.name, c)
		}
	case customInputColon:
		stream.expect(space, c == ':', customInputValue)
	case customInputValue:
		stream.expect(space, c == '"', customInputText)
	case customInputText:
		stream.readText(c)
	}
}

func (stream *customInputStream) expect(space, match bool, next customInputState) {
	switch {
	case match:
		stream.state = next
	case !space:
		stream.state = customInputOther
	}
}

func (stream *customInputStream) readText(c byte) {
	switch {
	case len(stream.escape) > 0:
		stream.escape = append(stream.escape, c)
		stream.readEscape()
	case c == '\\':
		stream.escape = append(stream.escape, c)
	case c == '"':
		stream.endSurrogate()
		stream.state = customInputDone
	default:
		stream.endSurrogate()
		stream.text = append(stream.text, c)
	}
}

// jsonEscapes are JSON's one-character string escapes.
var jsonEscapes = map[byte]byte{'"': '"', '\\': '\\', '/': '/', 'b': '\b', 'f': '\f', 'n': '\n', 'r': '\r', 't': '\t'}

// readEscape decodes a complete escape as encoding/json does: a lone
// surrogate becomes U+FFFD. An invalid escape makes the arguments invalid
// JSON, so nothing more streams.
func (stream *customInputStream) readEscape() {
	if stream.escape[1] != 'u' {
		decoded, valid := jsonEscapes[stream.escape[1]]
		stream.escape = stream.escape[:0]
		if !valid {
			stream.state = customInputOther
			return
		}
		stream.endSurrogate()
		stream.text = append(stream.text, decoded)
		return
	}
	if len(stream.escape) < 6 {
		return
	}
	code, err := strconv.ParseUint(string(stream.escape[2:6]), 16, 16)
	stream.escape = stream.escape[:0]
	if err != nil {
		stream.state = customInputOther
		return
	}
	r := rune(code)
	switch {
	case r >= 0xD800 && r < 0xDC00:
		stream.endSurrogate()
		stream.high = r
	case r >= 0xDC00 && r < 0xE000 && stream.high != 0:
		stream.text = utf8.AppendRune(stream.text, utf16.DecodeRune(stream.high, r))
		stream.high = 0
	default:
		stream.endSurrogate()
		stream.text = utf8.AppendRune(stream.text, r)
	}
}

// endSurrogate writes a high surrogate no low half followed as U+FFFD.
func (stream *customInputStream) endSurrogate() {
	if stream.high != 0 {
		stream.text = utf8.AppendRune(stream.text, utf8.RuneError)
		stream.high = 0
	}
}
