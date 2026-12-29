package llmprotocol

import "math"

// These provider-neutral reserves are estimates, not tokenizer bounds. Media
// preprocessing can differ by provider; callers must not present them as exact.
// InputImageTokens is the reserve of an image whose size is unknown
// (InlineImageTokens).
const (
	InputTextBytesPerToken = 4
	// InputEncryptedBytesPerToken is the rate of reasoning that comes back
	// encrypted. OpenAI counts for it what the model thought: a token for every
	// 15 to 20 bytes of a long thought, and for more of a short one.
	InputEncryptedBytesPerToken      = 12
	InputImageTokens                 = 8 * 1024
	InputMessageFramingTokens        = 4
	InputToolCallFramingTokens       = 8
	InputToolDefinitionFramingTokens = 8
)

// InputEstimate excludes generation limits. Consumers add the effective output
// reserve exactly once after resolving the selected model's known limits.
type InputEstimate struct {
	Tokens          int
	TextBytes       int
	StructuredBytes int
	EquivalentBytes int
	HasNonText      bool
	// ReserveTokens is the part of Tokens that is conservative reserve rather
	// than a prose-rate count: structured bytes beyond the text rate, image,
	// file and encrypted reasoning estimates, and audio and video payloads.
	// Tokens less ReserveTokens is an optimistic count, the only one a refusal
	// may rest on.
	ReserveTokens int
	// FileTokens is the part of ReserveTokens that stands for inline files
	// (InlineFileTokens), and ImageTokens the one that stands for images.
	FileTokens  int
	ImageTokens int
}

// EstimateInput walks neutral content, including retained history and tool
// results. It performs no tokenization, media fetching, or model inference.
func EstimateInput(request *Request) InputEstimate {
	if request == nil {
		return InputEstimate{}
	}
	var estimate InputEstimate
	framing := saturatedMultiply(len(request.Messages)+len(request.Instructions), InputMessageFramingTokens)
	mediaBytes, encryptedBytes := 0, 0
	var consume func([]Content)
	consume = func(contents []Content) {
		for _, content := range contents {
			switch content.Kind {
			case ContentText, ContentRefusal, ContentReasoning:
				estimate.TextBytes = SaturatingTokenSum(estimate.TextBytes, len(content.Text))
				if detail := content.ReasoningDetail; detail != nil {
					estimate.TextBytes = SaturatingTokenSum(estimate.TextBytes, len(detail.Text.Value), len(detail.Summary.Value))
					estimate.StructuredBytes = SaturatingTokenSum(estimate.StructuredBytes, len(detail.Signature.Value),
						len(detail.ToolName.Value), len(detail.ToolCallID.Value), len(detail.Arguments.Value), len(detail.Result.Value))
					encryptedBytes = SaturatingTokenSum(encryptedBytes, len(detail.Data.Value))
					estimate.HasNonText = estimate.HasNonText || detail.PayloadBytes() > len(detail.Text.Value)+len(detail.Summary.Value)
				}
			case ContentImage:
				estimate.HasNonText = true
				estimate.ImageTokens = SaturatingTokenSum(estimate.ImageTokens, imageTokens(content))
			case ContentAudio, ContentVideo, ContentFile:
				estimate.HasNonText = true
				if content.Kind == ContentFile && content.Data != "" {
					estimate.FileTokens = SaturatingTokenSum(estimate.FileTokens, InlineFileTokens(content.Data))
					continue
				}
				estimate.StructuredBytes = SaturatingTokenSum(estimate.StructuredBytes, len(content.URL), len(content.Data), len(content.FileID))
				mediaBytes = SaturatingTokenSum(mediaBytes, len(content.URL), len(content.Data), len(content.FileID))
			case ContentToolCall:
				framing = SaturatingTokenSum(framing, InputToolCallFramingTokens)
				if content.ToolCall != nil {
					estimate.StructuredBytes = SaturatingTokenSum(estimate.StructuredBytes, len(content.ToolCall.Name), len(content.ToolCall.Arguments))
				}
			case ContentToolResult:
				estimate.HasNonText = true
				if content.ToolResult != nil {
					consume(content.ToolResult.Content)
				}
			}
		}
	}
	for _, instruction := range request.Instructions {
		consume(instruction.Content)
	}
	for _, message := range request.Messages {
		consume(message.Content)
	}
	for _, tool := range request.Tools {
		estimate.TextBytes = SaturatingTokenSum(estimate.TextBytes, len(tool.Name), len(tool.Description))
		estimate.StructuredBytes = SaturatingTokenSum(estimate.StructuredBytes, len(tool.InputSchema))
		if tool.CustomFormat != nil {
			estimate.StructuredBytes = SaturatingTokenSum(estimate.StructuredBytes, len(tool.CustomFormat.Definition))
		}
		framing = SaturatingTokenSum(framing, InputToolDefinitionFramingTokens)
	}
	// A constrained output schema is prompt-bearing structure, even though it
	// is carried outside messages on the wire. Reserve its bytes consistently
	// with tool schemas; this is conservative accounting, not tokenization.
	estimate.StructuredBytes = SaturatingTokenSum(estimate.StructuredBytes, len(request.OutputFormat.Schema), len(request.OutputFormat.Name), len(request.OutputFormat.Description))
	estimate.Tokens = SaturatingTokenSum(textRateTokens(estimate.TextBytes), estimate.StructuredBytes, estimate.ImageTokens, estimate.FileTokens,
		encryptedBytes/InputEncryptedBytesPerToken, framing)
	estimate.EquivalentBytes = saturatedMultiply(estimate.Tokens, InputTextBytesPerToken)
	optimistic := SaturatingTokenSum(textRateTokens(estimate.TextBytes), textRateTokens(estimate.StructuredBytes-mediaBytes), framing)
	estimate.ReserveTokens = max(0, estimate.Tokens-optimistic)
	return estimate
}

func textRateTokens(bytes int) int {
	if bytes <= 0 {
		return 0
	}
	return (bytes + InputTextBytesPerToken - 1) / InputTextBytesPerToken
}

// SaturatingTokenSum avoids overflowing admission calculations.
func SaturatingTokenSum(values ...int) int {
	total := 0
	for _, value := range values {
		if value <= 0 {
			continue
		}
		if total > math.MaxInt-value {
			return math.MaxInt
		}
		total += value
	}
	return total
}

func saturatedMultiply(value, factor int) int {
	if value <= 0 || factor <= 0 {
		return 0
	}
	if value > math.MaxInt/factor {
		return math.MaxInt
	}
	return value * factor
}
