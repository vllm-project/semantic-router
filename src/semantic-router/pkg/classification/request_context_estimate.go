package classification

import (
	"math/big"
	"strings"

	"github.com/tidwall/gjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

const (
	// RequestContextBytesPerToken deliberately matches the context signal's
	// cold-start byte heuristic. Keeping the prose conversion shared minimizes
	// context-band drift; only the newly explicit role/framing reserve is added.
	RequestContextBytesPerToken = CharactersPerToken

	// RequestContextStructuredBytesPerToken intentionally assumes as little as
	// one byte per token for schemas, tool arguments, and other structured JSON.
	// Punctuation-heavy payloads tokenize much more densely than prose, so the
	// prose 4B/token heuristic is not a safe routing-admission lower bound.
	RequestContextStructuredBytesPerToken = 1

	// RequestContextImageTokenBudget is the provider-neutral routing reserve of
	// an image whose size the estimate cannot read, such as a link: image
	// preprocessing varies by provider, resolution, tiling, and detail mode.
	// An inline image is estimated from its size instead
	// (llmprotocol.InlineImageTokens). Image URLs and base64 payloads stay out
	// of text-derived signals and diagnostics either way.
	RequestContextImageTokenBudget = llmprotocol.InputImageTokens

	// Provider chat templates add role/control tokens that are not present in
	// message content. These fixed reserves are intentionally provider-neutral;
	// they complement (rather than duplicate) counted role/name/id text.
	RequestContextMessageFramingTokens        = 4
	RequestContextToolCallFramingTokens       = 8
	RequestContextToolDefinitionFramingTokens = 8
)

// RequestContextEstimate is a content-free summary of the request components
// that can consume a model context window. TextBytes and StructuredBytes cover
// every message role, structured message content, assistant tool calls, tool
// results, and top-level tool/function schemas. Image payload bytes are
// excluded and represented by ImageCount and ImageTokens, each image's
// estimate from its size or the image-token reserve, and those of an inline
// file by FileTokens (llmprotocol.InlineFileTokens).
//
// TokenFloor is a conservative routing floor. EquivalentBytes is its
// content-free byte equivalent for bounded diagnostics and bookkeeping; it is
// deliberately excluded from prose-token calibration. Neither field is
// intended to reproduce a provider tokenizer exactly.
//
// The admission formula is:
//
//	ceil(TextBytes / 4) + StructuredBytes + ImageTokens +
//	FileTokens + FramingTokens + OutputTokenReserve
type RequestContextEstimate struct {
	TextBytes           int
	StructuredBytes     int
	ImageCount          int
	ImageTokens         int
	FileTokens          int
	MessageCount        int
	ToolCallCount       int
	ToolDefinitionCount int
	FramingTokens       int
	OutputTokenReserve  int
	HasNonText          bool
	TokenFloor          int
	EquivalentBytes     int
	// ReserveTokens is the part of TokenFloor that is conservative reserve
	// rather than a prose-rate count, defined as in llmprotocol.InputEstimate:
	// structured bytes beyond the text rate, image and file estimates, and
	// audio and video payloads. A refusal rests on TokenFloor less
	// ReserveTokens.
	ReserveTokens int
}

type requestContextAccumulator struct {
	textBytes           int
	structuredBytes     int
	imageCount          int
	imageTokens         int
	fileTokens          int
	messageCount        int
	toolCallCount       int
	toolDefinitionCount int
	framingTokens       int
	outputTokenReserve  int
	hasNonText          bool
	mediaBytes          int
}

// EstimateOpenAIRequestContext estimates the context represented by an
// OpenAI-compatible Chat Completions envelope. The walker consumes raw JSON so
// structured values, including integers larger than 2^53, retain their exact
// lexical size instead of passing through float64.
func EstimateOpenAIRequestContext(body []byte) RequestContextEstimate {
	var estimate requestContextAccumulator

	messages := gjson.GetBytes(body, "messages")
	if messages.Exists() {
		if messages.IsArray() {
			messages.ForEach(func(_, message gjson.Result) bool {
				estimate.addOpenAIMessage(message)
				return true
			})
		} else {
			estimate.addStructuredJSON(messages)
		}
	}

	estimate.addToolDefinitions(gjson.GetBytes(body, "tools"))
	estimate.addToolDefinitions(gjson.GetBytes(body, "functions"))
	estimate.addStructuredJSON(gjson.GetBytes(body, "tool_choice"))
	estimate.addStructuredJSON(gjson.GetBytes(body, "function_call"))
	estimate.addStructuredJSON(gjson.GetBytes(body, "response_format"))
	estimate.addEffectiveOutputReserve(
		gjson.GetBytes(body, "max_completion_tokens"),
		gjson.GetBytes(body, "max_tokens"),
	)

	return estimate.result()
}

// EstimateAnthropicRequestContext estimates the context represented by an
// Anthropic Messages envelope using the same byte and image budgets as the
// OpenAI-compatible path.
func EstimateAnthropicRequestContext(body []byte) RequestContextEstimate {
	var estimate requestContextAccumulator

	if system := gjson.GetBytes(body, "system"); system.Exists() {
		estimate.addSyntheticMessageRole("system")
		estimate.addAnthropicContent(system)
	}

	estimate.addAnthropicMessages(gjson.GetBytes(body, "messages"))

	estimate.addToolDefinitions(gjson.GetBytes(body, "tools"))
	estimate.addStructuredJSON(gjson.GetBytes(body, "tool_choice"))
	estimate.addEffectiveOutputReserve(gjson.GetBytes(body, "max_tokens"))
	return estimate.result()
}

func (estimate *requestContextAccumulator) addAnthropicMessages(messages gjson.Result) {
	if !messages.Exists() {
		return
	}
	if !messages.IsArray() {
		estimate.addStructuredJSON(messages)
		return
	}
	messages.ForEach(func(_, message gjson.Result) bool {
		estimate.addAnthropicMessage(message)
		return true
	})
}

func (estimate *requestContextAccumulator) addAnthropicMessage(message gjson.Result) {
	if !message.IsObject() {
		estimate.messageCount = saturatingAddContextEstimate(estimate.messageCount, 1)
		estimate.addFramingTokens(RequestContextMessageFramingTokens)
		estimate.addStructuredJSON(message)
		return
	}
	estimate.addMessageEnvelope(message)
	estimate.addAnthropicContent(message.Get("content"))
}

func (estimate *requestContextAccumulator) addOpenAIMessage(message gjson.Result) {
	if !message.IsObject() {
		estimate.messageCount = saturatingAddContextEstimate(estimate.messageCount, 1)
		estimate.addFramingTokens(RequestContextMessageFramingTokens)
		estimate.addStructuredJSON(message)
		return
	}
	estimate.addMessageEnvelope(message)
	role := strings.TrimSpace(message.Get("role").String())
	if strings.EqualFold(role, "tool") || strings.EqualFold(role, "function") {
		estimate.addOpenAIToolResultContent(message.Get("content"))
	} else {
		estimate.addOpenAIContent(message.Get("content"))
	}
	estimate.addTextResult(message.Get("refusal"))
	estimate.addTextResult(message.Get("reasoning_content"))
	estimate.addOpenAIToolCalls(message.Get("tool_calls"))
	estimate.addOpenAIFunctionCall(message.Get("function_call"))
}

func (estimate *requestContextAccumulator) addOpenAIToolResultContent(content gjson.Result) {
	estimate.hasNonText = true
	estimate.addFramingTokens(RequestContextToolCallFramingTokens)
	if !content.Exists() || content.Type == gjson.Null {
		return
	}
	if !content.IsArray() {
		if content.IsObject() && isContextImageType(content) {
			estimate.addImage(content)
			return
		}
		estimate.addStructuredJSON(content)
		return
	}
	content.ForEach(func(_, part gjson.Result) bool {
		if part.IsObject() {
			switch strings.ToLower(strings.TrimSpace(part.Get("type").String())) {
			case "image", "image_url", "input_image":
				estimate.addImage(part)
				return true
			}
		}
		estimate.addPart(part)
		return true
	})
}

func (estimate *requestContextAccumulator) addOpenAIContent(content gjson.Result) {
	if !content.Exists() || content.Type == gjson.Null {
		return
	}
	if content.Type == gjson.String {
		estimate.addTextBytes(len(content.String()))
		return
	}
	if content.IsObject() {
		estimate.addOpenAIContentPart(content)
		return
	}
	if !content.IsArray() {
		estimate.addStructuredJSON(content)
		return
	}

	content.ForEach(func(_, part gjson.Result) bool {
		estimate.addOpenAIContentPart(part)
		return true
	})
}

func (estimate *requestContextAccumulator) addOpenAIContentPart(part gjson.Result) {
	if !part.IsObject() {
		estimate.addStructuredJSON(part)
		return
	}
	switch strings.ToLower(strings.TrimSpace(part.Get("type").String())) {
	case "image", "image_url", "input_image":
		estimate.addImage(part)
	case "text", "input_text", "output_text":
		text := part.Get("text")
		if text.Exists() {
			estimate.addTextResult(text)
		} else {
			estimate.addStructuredJSON(part)
		}
	default:
		// Unknown structured content still consumes prompt context. Count its
		// exact raw representation instead of silently dropping it.
		estimate.addPart(part)
	}
}

func (estimate *requestContextAccumulator) addOpenAIToolCalls(toolCalls gjson.Result) {
	if !toolCalls.Exists() || toolCalls.Type == gjson.Null {
		return
	}
	if !toolCalls.IsArray() {
		estimate.addStructuredJSON(toolCalls)
		return
	}
	toolCalls.ForEach(func(_, call gjson.Result) bool {
		function := call.Get("function")
		if !function.Exists() || !function.IsObject() {
			estimate.toolCallCount = saturatingAddContextEstimate(estimate.toolCallCount, 1)
			estimate.addFramingTokens(RequestContextToolCallFramingTokens)
			// Count the malformed call exactly once as structured data rather
			// than separately recounting its id/type fields.
			estimate.addStructuredJSON(call)
			return true
		}
		estimate.addToolCallEnvelope(call)
		estimate.addTextResult(function.Get("name"))
		estimate.addStructuredJSON(function.Get("arguments"))
		return true
	})
}

func (estimate *requestContextAccumulator) addOpenAIFunctionCall(function gjson.Result) {
	if !function.Exists() || function.Type == gjson.Null {
		return
	}
	if !function.IsObject() {
		estimate.addStructuredJSON(function)
		return
	}
	estimate.hasNonText = true
	estimate.toolCallCount = saturatingAddContextEstimate(estimate.toolCallCount, 1)
	estimate.addFramingTokens(RequestContextToolCallFramingTokens)
	estimate.addTextResult(function.Get("name"))
	estimate.addStructuredJSON(function.Get("arguments"))
}

func (estimate *requestContextAccumulator) addAnthropicContent(content gjson.Result) {
	if !content.Exists() || content.Type == gjson.Null {
		return
	}
	if content.Type == gjson.String {
		estimate.addTextBytes(len(content.String()))
		return
	}
	if content.IsObject() {
		estimate.addAnthropicContentBlock(content)
		return
	}
	if !content.IsArray() {
		estimate.addStructuredJSON(content)
		return
	}

	content.ForEach(func(_, block gjson.Result) bool {
		estimate.addAnthropicContentBlock(block)
		return true
	})
}

func (estimate *requestContextAccumulator) addAnthropicContentBlock(block gjson.Result) {
	if !block.IsObject() {
		estimate.addStructuredJSON(block)
		return
	}
	switch strings.ToLower(strings.TrimSpace(block.Get("type").String())) {
	case "image":
		estimate.addImage(block)
	case "text", "input_text", "output_text":
		text := block.Get("text")
		if text.Exists() {
			estimate.addTextResult(text)
		} else {
			estimate.addStructuredJSON(block)
		}
	case "tool_use":
		estimate.addToolCallEnvelope(block)
		estimate.addTextResult(block.Get("name"))
		estimate.addStructuredJSON(block.Get("input"))
	case "tool_result":
		estimate.hasNonText = true
		estimate.addFramingTokens(RequestContextToolCallFramingTokens)
		estimate.addTextResult(block.Get("tool_use_id"))
		estimate.addAnthropicToolResultContent(block.Get("content"))
	default:
		estimate.addPart(block)
	}
}

func (estimate *requestContextAccumulator) addAnthropicToolResultContent(content gjson.Result) {
	if !content.Exists() || content.Type == gjson.Null {
		return
	}
	if !content.IsArray() {
		if content.IsObject() && isContextImageType(content) {
			estimate.addImage(content)
			return
		}
		estimate.addStructuredJSON(content)
		return
	}
	content.ForEach(func(_, block gjson.Result) bool {
		if block.IsObject() && strings.EqualFold(
			strings.TrimSpace(block.Get("type").String()),
			"image",
		) {
			estimate.addImage(block)
			return true
		}
		estimate.addPart(block)
		return true
	})
}

func isContextImageType(value gjson.Result) bool {
	switch strings.ToLower(strings.TrimSpace(value.Get("type").String())) {
	case "image", "image_url", "input_image":
		return true
	default:
		return false
	}
}

func (estimate *requestContextAccumulator) addTextResult(value gjson.Result) {
	if !value.Exists() || value.Type == gjson.Null {
		return
	}
	if value.Type == gjson.String {
		estimate.addTextBytes(len(value.String()))
		return
	}
	estimate.addStructuredJSON(value)
}

func (estimate *requestContextAccumulator) addMessageEnvelope(message gjson.Result) {
	estimate.messageCount = saturatingAddContextEstimate(estimate.messageCount, 1)
	estimate.addFramingTokens(RequestContextMessageFramingTokens)
	estimate.addTextResult(message.Get("role"))
	estimate.addTextResult(message.Get("name"))
	estimate.addTextResult(message.Get("tool_call_id"))
}

func (estimate *requestContextAccumulator) addSyntheticMessageRole(role string) {
	estimate.messageCount = saturatingAddContextEstimate(estimate.messageCount, 1)
	estimate.addFramingTokens(RequestContextMessageFramingTokens)
	estimate.addTextBytes(len(role))
}

func (estimate *requestContextAccumulator) addToolCallEnvelope(call gjson.Result) {
	estimate.hasNonText = true
	estimate.toolCallCount = saturatingAddContextEstimate(estimate.toolCallCount, 1)
	estimate.addFramingTokens(RequestContextToolCallFramingTokens)
	estimate.addTextResult(call.Get("id"))
	estimate.addTextResult(call.Get("type"))
	estimate.addTextResult(call.Get("tool_call_id"))
}

func (estimate *requestContextAccumulator) addToolDefinitions(definitions gjson.Result) {
	if !definitions.Exists() || definitions.Type == gjson.Null {
		return
	}
	if !definitions.IsArray() {
		estimate.addStructuredJSON(definitions)
		return
	}
	definitions.ForEach(func(_, definition gjson.Result) bool {
		estimate.toolDefinitionCount = saturatingAddContextEstimate(
			estimate.toolDefinitionCount,
			1,
		)
		estimate.addFramingTokens(RequestContextToolDefinitionFramingTokens)
		// Count each schema exactly once. Its function name, description,
		// parameters, and exact numeric literals are all inside this value.
		estimate.addStructuredJSON(definition)
		return true
	})
}

func (estimate *requestContextAccumulator) addEffectiveOutputReserve(values ...gjson.Result) {
	for _, value := range values {
		if !value.Exists() || value.Type == gjson.Null {
			continue
		}
		reserve, ok := exactNonNegativeJSONInteger(value)
		if !ok {
			// A malformed value is normally rejected before routing. A focused
			// caller still gets conservative structured accounting instead of a
			// silently missing component.
			estimate.addStructuredJSON(value)
			return
		}
		estimate.outputTokenReserve = reserve
		return
	}
}

func exactNonNegativeJSONInteger(value gjson.Result) (int, bool) {
	raw := strings.TrimSpace(value.Raw)
	if raw == "" || strings.ContainsAny(raw, ".eE") {
		return 0, false
	}
	parsed := new(big.Int)
	if _, ok := parsed.SetString(raw, 10); !ok || parsed.Sign() < 0 {
		return 0, false
	}
	maxIntValue := maxContextEstimateInt()
	maxInt := new(big.Int).SetInt64(int64(maxIntValue))
	if parsed.Cmp(maxInt) > 0 {
		return maxIntValue, true
	}
	return int(parsed.Int64()), true
}

func (estimate *requestContextAccumulator) addStructuredJSON(value gjson.Result) {
	if !value.Exists() || value.Type == gjson.Null {
		return
	}
	raw := strings.TrimSpace(value.Raw)
	if raw == "" {
		raw = value.String()
	}
	// Count the raw lexical representation. This retains escaped JSON strings
	// (the common tool-arguments form) and exact integer width without a decode
	// through float64. Whitespace is deliberately retained as a conservative
	// fallback for malformed or provider-specific structured values.
	estimate.addStructuredBytes(len(raw))
}

// addPart counts a content part that is neither text nor an image. An inline
// file has an estimate of its own. Audio, video and other files are media too:
// their bytes count as structured data, and all of them as reserve.
func (estimate *requestContextAccumulator) addPart(part gjson.Result) {
	if tokens, inline := requestContextFileTokens(part); inline {
		estimate.hasNonText = true
		estimate.fileTokens = saturatingAddContextEstimate(estimate.fileTokens, tokens)
		return
	}
	before := estimate.structuredBytes
	estimate.addStructuredJSON(part)
	if part.IsObject() && isContextMediaType(part) {
		estimate.mediaBytes = saturatingAddContextEstimate(estimate.mediaBytes, estimate.structuredBytes-before)
	}
}

func isContextMediaType(value gjson.Result) bool {
	switch strings.ToLower(strings.TrimSpace(value.Get("type").String())) {
	case "audio", "input_audio", "video", "video_url", "input_video", "file", "input_file", "document":
		return true
	default:
		return false
	}
}

func (estimate *requestContextAccumulator) addTextBytes(count int) {
	estimate.textBytes = saturatingAddContextEstimate(estimate.textBytes, count)
}

func (estimate *requestContextAccumulator) addStructuredBytes(count int) {
	if count > 0 {
		estimate.hasNonText = true
	}
	estimate.structuredBytes = saturatingAddContextEstimate(estimate.structuredBytes, count)
}

func (estimate *requestContextAccumulator) addFramingTokens(count int) {
	estimate.framingTokens = saturatingAddContextEstimate(estimate.framingTokens, count)
}

func (estimate *requestContextAccumulator) addImage(part gjson.Result) {
	estimate.hasNonText = true
	if estimate.imageCount < maxContextEstimateInt() {
		estimate.imageCount++
	}
	estimate.imageTokens = saturatingAddContextEstimate(estimate.imageTokens, requestContextImageTokens(part))
}

// requestContextImageTokens estimates one image part's tokens from the size
// of an inline image: an Anthropic base64 source, or a data URL in a Chat or
// Responses part. Any other image keeps RequestContextImageTokenBudget.
func requestContextImageTokens(part gjson.Result) int {
	if source := part.Get("source"); source.IsObject() {
		if data := source.Get("data"); strings.EqualFold(source.Get("type").String(), "base64") && data.Type == gjson.String {
			return llmprotocol.InlineImageTokens(data.String())
		}
		return RequestContextImageTokenBudget
	}
	for _, path := range []string{"image_url.url", "image_url", "url"} {
		if url := part.Get(path); url.Type == gjson.String {
			return llmprotocol.DataURLImageTokens(url.String())
		}
	}
	return RequestContextImageTokenBudget
}

// requestContextFileTokens estimates a part that is an inline file: an
// Anthropic base64 document, or a Chat or Responses part with file_data. It
// reports false for any other part.
func requestContextFileTokens(part gjson.Result) (int, bool) {
	path := ""
	switch strings.ToLower(strings.TrimSpace(part.Get("type").String())) {
	case "document":
		if strings.EqualFold(part.Get("source.type").String(), "base64") {
			path = "source.data"
		}
	case "file":
		path = "file.file_data"
	case "input_file":
		path = "file_data"
	}
	if path == "" || part.Get(path).String() == "" {
		return 0, false
	}
	data := part.Get(path).String()
	if _, inline, isURL := strings.Cut(data, ";base64,"); isURL {
		data = inline
	}
	return llmprotocol.InlineFileTokens(data), true
}

func (estimate requestContextAccumulator) result() RequestContextEstimate {
	textTokens := ceilContextEstimateDivision(
		estimate.textBytes,
		RequestContextBytesPerToken,
	)
	structuredTokens := ceilContextEstimateDivision(
		estimate.structuredBytes,
		RequestContextStructuredBytesPerToken,
	)
	tokenFloor := saturatingAddContextEstimate(textTokens, structuredTokens)
	tokenFloor = saturatingAddContextEstimate(tokenFloor, estimate.imageTokens)
	tokenFloor = saturatingAddContextEstimate(tokenFloor, estimate.fileTokens)
	tokenFloor = saturatingAddContextEstimate(tokenFloor, estimate.framingTokens)
	tokenFloor = saturatingAddContextEstimate(tokenFloor, estimate.outputTokenReserve)
	withoutReserves := saturatingAddContextEstimate(textTokens, ceilContextEstimateDivision(
		estimate.structuredBytes-estimate.mediaBytes,
		RequestContextBytesPerToken,
	))
	withoutReserves = saturatingAddContextEstimate(withoutReserves, estimate.framingTokens)
	withoutReserves = saturatingAddContextEstimate(withoutReserves, estimate.outputTokenReserve)
	return RequestContextEstimate{
		TextBytes:           estimate.textBytes,
		StructuredBytes:     estimate.structuredBytes,
		ImageCount:          estimate.imageCount,
		ImageTokens:         estimate.imageTokens,
		FileTokens:          estimate.fileTokens,
		MessageCount:        estimate.messageCount,
		ToolCallCount:       estimate.toolCallCount,
		ToolDefinitionCount: estimate.toolDefinitionCount,
		FramingTokens:       estimate.framingTokens,
		OutputTokenReserve:  estimate.outputTokenReserve,
		HasNonText:          estimate.hasNonText,
		TokenFloor:          tokenFloor,
		EquivalentBytes:     saturatingMultiplyContextEstimate(tokenFloor, RequestContextBytesPerToken),
		ReserveTokens:       max(0, tokenFloor-withoutReserves),
	}
}

func ceilContextEstimateDivision(value, divisor int) int {
	if value <= 0 || divisor <= 0 {
		return 0
	}
	return 1 + (value-1)/divisor
}

func saturatingAddContextEstimate(left, right int) int {
	if right <= 0 {
		return left
	}
	maxInt := maxContextEstimateInt()
	if left > maxInt-right {
		return maxInt
	}
	return left + right
}

func saturatingMultiplyContextEstimate(left, right int) int {
	if left <= 0 || right <= 0 {
		return 0
	}
	maxInt := maxContextEstimateInt()
	if left > maxInt/right {
		return maxInt
	}
	return left * right
}

func maxContextEstimateInt() int {
	return int(^uint(0) >> 1)
}
