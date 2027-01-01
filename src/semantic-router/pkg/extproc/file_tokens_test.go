package extproc

import (
	"bytes"
	"compress/zlib"
	"encoding/base64"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// pdfOf is a PDF of that many pages and about size bytes, in base64.
func pdfOf(pages, size int) string {
	return base64.StdEncoding.EncodeToString(fmt.Appendf(nil,
		"%%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n2 0 obj<</Type/Pages/Kids[3 0 R]/Count %d>>endobj\n4 0 obj<<>>stream\n%s\nendstream endobj\n%%%%EOF\n",
		pages, strings.Repeat("scan", size/4)))
}

// attach is text with a PDF beside it, as the agent's API takes them.
func (agent *loopAgent) attach(text, pdf string) []any {
	switch agent.client {
	case llmprotocol.AnthropicMessagesV1:
		return []any{map[string]any{"type": "text", "text": text}, map[string]any{
			"type": "document", "source": map[string]any{"type": "base64", "media_type": "application/pdf", "data": pdf},
		}}
	case llmprotocol.OpenAIResponsesV1:
		return []any{map[string]any{"type": "input_text", "text": text}, map[string]any{
			"type": "input_file", "filename": "report.pdf", "file_data": "data:application/pdf;base64," + pdf,
		}}
	}
	return []any{map[string]any{"type": "text", "text": text}, map[string]any{
		"type": "file", "file": map[string]any{"filename": "report.pdf", "file_data": "data:application/pdf;base64," + pdf},
	}}
}

// withFileInput has every model that declares its capabilities read files.
func withFileInput(cfg string) string {
	return strings.ReplaceAll(cfg, "reasoning_continuity]", "reasoning_continuity, file_input]")
}

// A PDF of 750 KB with four pages is some ten thousand tokens to a provider, not
// a million: the instruction that brings it stays on its decision and on that
// one's first model, though it has as many bytes as a long conversation has
// tokens, and more than the first model's window.
func TestAnInstructionWithAPDFStaysOnItsDecisionsModel(t *testing.T) {
	long := func(cfg string) string {
		cfg = strings.Replace(cfg, "    signals:\n", "    signals:\n      context:\n        - {name: long, min_tokens: 200K}\n", 1)
		return strings.Replace(cfg, "    decisions:\n", "    decisions:\n      - name: long\n        priority: 300\n"+
			"        rules: {operator: AND, conditions: [{type: context, name: long}]}\n        modelRefs: [{model: chat-b}]\n", 1)
	}
	for _, tc := range loopMoves {
		for name, edits := range map[string][]func(string) string{
			"window": {withWindows(t, map[string]int{tc.from: 1_000_000, tc.to: 1_048_576})},
			"signal": {long},
		} {
			t.Run(tc.name+"/"+name, func(t *testing.T) {
				agent := newLoopAgent(t, tc.client, append([]func(string) string{withLoopModels(tc.from, tc.to), withFileInput}, edits...)...)
				agent.history = append(agent.history, map[string]any{"role": "user", "content": agent.attach("WORK through the report", pdfOf(4, 750_000))})
				call := agent.send(t)
				require.Equal(t, http.StatusOK, call.status, string(call.body))
				require.Equal(t, "work", call.record.Decision)
				require.Equal(t, []string{tc.from}, call.called)
			})
		}
	}
}

// A model that cannot read files gets a note in place of each: a PDF too long
// for its window is no reason to pass it over. It is for a model that reads it.
func TestAModelThatGetsANoteIsJudgedByTheNote(t *testing.T) {
	for reads, want := range map[string]string{"": "chat-a", ", file_input": "claude-b"} {
		t.Run(want, func(t *testing.T) {
			agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("chat-a", "claude-b"),
				withWindows(t, map[string]int{"chat-a": 200_000, "claude-b": 1_000_000}),
				replacing(t, "    - name: chat-a\n", "    - name: chat-a\n      capabilities: [chat, tools, reasoning"+reads+"]\n"),
				replacing(t, "allow_lossy_translation: [reasoning.signature]", "allow_lossy_translation: [reasoning.signature, content.file]"))
			agent.history = append(agent.history, map[string]any{"role": "user", "content": agent.attach("WORK through the report", pdfOf(200, 100_000))})
			call := agent.send(t)
			require.Equal(t, http.StatusOK, call.status, string(call.body))
			require.Equal(t, []string{want}, call.called)
		})
	}
}

// Where the text alone may be too long for that model, the estimate without the
// files decides, whether or not it still has its reserves.
func TestTheFilesOfANoteLeaveTheEstimate(t *testing.T) {
	router := &OpenAIRouter{Config: &config.RouterConfig{
		BackendModels: config.BackendModels{ModelConfig: map[string]config.ModelParams{
			"notes": {ContextWindowSize: 20_000, Capabilities: []string{"tools"}},
			"files": {ContextWindowSize: 20_000, Capabilities: []string{"tools", "file_input"}},
		}},
		RouterOptions: config.RouterOptions{AllowLossyTranslation: []string{llmprotocol.LossyFieldUnreadableFile}},
	}}
	const fits, exceeds = contextFits, contextLikelyExceeds
	for name, tc := range map[string]struct {
		textTokens, schemaBytes         int
		notes, files, notesWithoutSpare contextWindowVerdict
	}{
		"the text fits":                    {15_000, 0, fits, exceeds, fits},
		"the text does not":                {25_000, 0, exceeds, exceeds, exceeds},
		"the tools may not, by their size": {100, 30_000, exceeds, exceeds, fits},
	} {
		t.Run(name, func(t *testing.T) {
			request := testNeutralRequest("vllm-sr/auto", strings.Repeat("four", tc.textTokens))
			request.Messages[0].Content = append(request.Messages[0].Content, llmprotocol.Content{Kind: llmprotocol.ContentFile, MediaType: "application/pdf", Data: pdfOf(200, 1000)})
			request.Tools = []llmprotocol.Tool{{Name: "read", InputSchema: []byte(strings.Repeat(" ", tc.schemaBytes))}}
			estimate := llmprotocol.EstimateInput(request)
			ctx := &RequestContext{SemanticRequest: request, VSRContextTokenCount: estimate.Tokens, VSRContextReserveTokens: estimate.ReserveTokens}
			verdict := func(model string, tokens int) contextWindowVerdict {
				verdict, _ := router.contextWindowVerdict(ctx, nil, model, tokens)
				return verdict
			}
			require.Equal(t, tc.notes, verdict("notes", estimate.Tokens))
			require.Equal(t, tc.files, verdict("files", estimate.Tokens))
			require.Equal(t, tc.notesWithoutSpare, verdict("notes", estimate.Tokens-estimate.ReserveTokens))
		})
	}
}

func TestPDFPageTreeRevisionAndResourcesRouteByPageCount(t *testing.T) {
	for _, tc := range []struct {
		file, threshold, decision, model string
	}{
		{"fresh_1.pdf", "200K", "work", "chat-a"},
		{"fresh_80.pdf", "200K", "long", "chat-b"},
		{"incremental_1.pdf", "200K", "work", "chat-a"},
		{"fresh_12.pdf", "20K", "long", "chat-b"},
		{"nested_resources_12.pdf", "20K", "long", "chat-b"},
		{"commented_objects_12.pdf", "20K", "long", "chat-b"},
	} {
		t.Run(tc.file, func(t *testing.T) {
			data, err := os.ReadFile(filepath.Join("..", "llmprotocol", "testdata", "pdf", tc.file))
			require.NoError(t, err)
			long := func(cfg string) string {
				cfg = strings.Replace(cfg, "    signals:\n", "    signals:\n      context:\n        - {name: long, min_tokens: "+tc.threshold+"}\n", 1)
				return strings.Replace(cfg, "    decisions:\n", "    decisions:\n      - name: long\n        priority: 300\n"+
					"        rules: {operator: AND, conditions: [{type: context, name: long}]}\n        modelRefs: [{model: chat-b}]\n", 1)
			}
			agent := newLoopAgent(t, llmprotocol.OpenAIChatV1, withLoopModels("chat-a", "chat-b"), withFileInput, long)
			agent.history = append(agent.history, map[string]any{"role": "user", "content": agent.attach("WORK through the report", base64.StdEncoding.EncodeToString(data))})
			call := agent.send(t)
			require.Equal(t, http.StatusOK, call.status, string(call.body))
			require.Equal(t, tc.decision, call.record.Decision)
			require.Equal(t, []string{tc.model}, call.called)
		})
	}
}

// Synthetic PDF windows drive the actual Gateway route through its bounded
// attachment estimate. The fixture need not be renderable by a PDF reader.
func TestPDFLinearizedHintRoutesAfterUnpackLimit(t *testing.T) {
	var packed bytes.Buffer
	writer := zlib.NewWriter(&packed)
	_, err := writer.Write(bytes.Repeat([]byte(" "), (1<<20)+4096))
	require.NoError(t, err)
	require.NoError(t, writer.Close())
	stream := fmt.Sprintf("7 0 obj\n<</Type/ObjStm/N 1/First 4/Filter/FlateDecode/Length %d>>stream\n%s\nendstream\nendobj\n", packed.Len(), packed.String())
	hint := "1 0 obj<</Linearized 1/L 99999/O 14/E 5000/N 80/T 90000>>endobj\n"
	latest := "2 0 obj<</Type/Pages/Count 1>>endobj\n"
	long := func(cfg string) string {
		cfg = strings.Replace(cfg, "    signals:\n", "    signals:\n      context:\n        - {name: long, min_tokens: 200K}\n", 1)
		return strings.Replace(cfg, "    decisions:\n", "    decisions:\n      - name: long\n        priority: 300\n"+
			"        rules: {operator: AND, conditions: [{type: context, name: long}]}\n        modelRefs: [{model: chat-b}]\n", 1)
	}
	for _, tc := range []struct {
		name, objects, decision, model string
	}{
		{"hint", hint + stream, "long", "chat-b"},
		{"no hint", stream, "work", "chat-a"},
		{"newer root", hint + stream + latest, "work", "chat-a"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			agent := newLoopAgent(t, llmprotocol.OpenAIChatV1, withLoopModels("chat-a", "chat-b"), withFileInput, long)
			data := base64.StdEncoding.EncodeToString([]byte("%PDF-1.7\n" + tc.objects + "%%EOF\n"))
			agent.history = append(agent.history, map[string]any{"role": "user", "content": agent.attach("WORK through the report", data)})
			call := agent.send(t)
			require.Equal(t, http.StatusOK, call.status, string(call.body))
			require.Equal(t, tc.decision, call.record.Decision)
			require.Equal(t, []string{tc.model}, call.called)
		})
	}
}
