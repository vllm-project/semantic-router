package extproc

import (
	"encoding/json"
	"maps"
	"slices"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// toolResultTextExtraction describes the portion of tool-result content that
// the text-only readers (the pii, systemone and keyword rules with
// input.tool_results) could inspect. Each text is one tool result, so a rule
// evaluates a tool result as a unit regardless of how many text blocks carry
// it. Texts deliberately preserve duplicates; request-scoped deduplication
// belongs to the PII collector, where content from all configured sources can
// share the same detector cache.
type toolResultTextExtraction struct {
	texts         []string
	incomplete    bool
	skippedBlocks int
}

// extractToolResultTexts returns the text of each tool result in request
// order, joining a tool result's text blocks with a newline, and reports
// whether any tool-result block was not inspectable by the text-only
// readers. A request with no tool results is complete; a tool result
// containing only unsupported content is incomplete even when no text exists.
func extractToolResultTexts(req *llmprotocol.Request) toolResultTextExtraction {
	if req == nil {
		return toolResultTextExtraction{}
	}

	var extraction toolResultTextExtraction
	for _, message := range req.Messages {
		for _, content := range message.Content {
			if content.Kind == llmprotocol.ContentServerTool {
				extraction.addServerToolResult(content.Raw)
				continue
			}
			if content.Kind != llmprotocol.ContentToolResult {
				continue
			}
			if content.ToolResult == nil {
				extraction.incomplete = true
				extraction.skippedBlocks++
				continue
			}

			blocks, skipped := toolResultTextBlocks(content.ToolResult)
			if skipped > 0 {
				extraction.incomplete = true
				extraction.skippedBlocks += skipped
			}
			extraction.addResult(blocks)
		}
	}

	return extraction
}

// toolResultTextBlocks returns the text blocks of one tool result the
// text-only readers inspect, and how many of its blocks they cannot.
func toolResultTextBlocks(result *llmprotocol.ToolResult) (blocks []string, skipped int) {
	for _, content := range result.Content {
		switch content.Kind {
		case llmprotocol.ContentText, llmprotocol.ContentRefusal, llmprotocol.ContentReasoning:
			if content.Text != "" {
				blocks = append(blocks, content.Text)
			}
		default:
			skipped++
		}
	}
	return blocks, skipped
}

// serverToolResultMetadata are the fields of an Anthropic server tool block
// that name or describe it rather than carry what the tool returned. A
// page's url and title are read, since either can carry personal data.
var serverToolResultMetadata = map[string]bool{
	"type": true, "id": true, "tool_use_id": true, "page_age": true,
	"media_type": true, "retrieved_at": true, "file_id": true,
}

// addResult adds one tool result as one text: its text blocks, or the fields
// an Anthropic server tool returned, joined with a newline.
func (e *toolResultTextExtraction) addResult(texts []string) {
	if len(texts) > 0 {
		e.texts = append(e.texts, strings.Join(texts, "\n"))
	}
}

// addServerToolResult adds the text an Anthropic server tool returned, as
// serverToolResultTexts reads it.
func (e *toolResultTextExtraction) addServerToolResult(raw json.RawMessage) {
	texts, complete := serverToolResultTexts(raw)
	e.addResult(texts)
	if !complete {
		e.incomplete = true
		e.skippedBlocks++
	}
}

// serverToolResultTexts reads the text an Anthropic server tool returned, such
// as a fetched page or a code run's output, which the codec keeps as written,
// and reports whether it read all of it. Its call, server_tool_use, carries
// no result. A base64 document, such as a fetched PDF, and a search result's
// encrypted_content reach the model but not the detector, so they leave the
// read incomplete. Every field but the metadata is read, so a field a later
// tool version adds is scanned rather than skipped.
func serverToolResultTexts(raw json.RawMessage) (texts []string, complete bool) {
	var block map[string]any
	if json.Unmarshal(raw, &block) != nil {
		return nil, false
	}
	if block["type"] == "server_tool_use" {
		return nil, true
	}
	complete = true
	var walk func(value any)
	walk = func(value any) {
		switch value := value.(type) {
		case string:
			if value != "" {
				texts = append(texts, value)
			}
		case []any:
			for _, item := range value {
				walk(item)
			}
		case map[string]any:
			if _, encrypted := value["encrypted_content"]; encrypted || value["type"] == "base64" {
				complete = false
				return
			}
			for _, key := range slices.Sorted(maps.Keys(value)) {
				if !serverToolResultMetadata[key] {
					walk(value[key])
				}
			}
		}
	}
	walk(block)
	return texts, complete
}
