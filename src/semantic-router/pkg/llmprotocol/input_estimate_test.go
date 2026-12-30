package llmprotocol

import (
	"math"
	"strings"
	"testing"
)

func TestInputEstimateCountsHistoryMediaToolsWithoutOutput(t *testing.T) {
	request := Request{
		Instructions: []InstructionBlock{{Role: RoleSystem, Content: []Content{{Kind: ContentText, Text: "1234"}}}},
		Messages:     []Message{{Role: RoleTool, Content: []Content{{Kind: ContentToolResult, ToolResult: &ToolResult{Content: []Content{{Kind: ContentText, Text: "5678"}, {Kind: ContentImage, URL: "https://example.invalid/image"}}}}}}},
		Tools:        []Tool{{Name: "read", InputSchema: []byte(`{}`)}},
		Sampling:     Sampling{MaxOutputTokens: Int64(64)},
	}
	estimate := EstimateInput(&request)
	// 12 text bytes/4 + 2 schema bytes + two message frames + tool frame + image.
	want := 3 + 2 + 8 + 8 + InputImageTokens
	if estimate.Tokens != want || !estimate.HasNonText {
		t.Fatalf("estimate=%+v, want tokens=%d", estimate, want)
	}
	request.Sampling.MaxOutputTokens = Int64(4096)
	if EstimateInput(&request) != estimate {
		t.Fatal("generation budget was counted as input")
	}
	if SaturatingTokenSum(math.MaxInt-1, 10) != math.MaxInt {
		t.Fatal("overflow reduced demand")
	}
}

func TestOutputPolicyDefaultAndCap(t *testing.T) {
	fallback, capValue := 64, 100
	for _, test := range []struct {
		name     string
		supplied *int64
		want     int64
	}{
		{"omitted", nil, 64}, {"explicit smaller", Int64(8), 8}, {"explicit larger", Int64(90), 90}, {"existing cap", Int64(200), 100},
	} {
		t.Run(test.name, func(t *testing.T) {
			request := Request{Sampling: Sampling{MaxOutputTokens: test.supplied}}
			DefaultOutputTokens(&request, &fallback)
			CapOutputTokens(&request, &capValue)
			if request.Sampling.MaxOutputTokens == nil || *request.Sampling.MaxOutputTokens != test.want {
				t.Fatalf("output=%v", request.Sampling.MaxOutputTokens)
			}
			if DefaultOutputTokens(&request, &fallback) || CapOutputTokens(&request, &capValue) {
				t.Fatal("second policy application changed bounded call")
			}
		})
	}
	request := Request{}
	CapOutputTokens(&request, &capValue)
	if request.Sampling.MaxOutputTokens != nil {
		t.Fatal("cap invented a default")
	}
}

func TestInputEstimateIncludesConstrainedOutputSchema(t *testing.T) {
	request := Request{Messages: []Message{{Role: RoleUser, Content: []Content{{Kind: ContentText, Text: "1234"}}}}}
	before := EstimateInput(&request)
	request.OutputFormat = OutputFormat{Kind: OutputJSONSchema, Name: "answer", Description: "a typed result", Schema: []byte(`{"type":"object","properties":{"value":{"type":"string"}}}`)}
	after := EstimateInput(&request)
	added := len(request.OutputFormat.Schema) + len(request.OutputFormat.Name) + len(request.OutputFormat.Description)
	if after.Tokens-before.Tokens != added || after.StructuredBytes-before.StructuredBytes != added {
		t.Fatalf("schema demand before=%+v after=%+v", before, after)
	}
}

func TestInputEstimateIncludesReasoningContinuityHistory(t *testing.T) {
	request := Request{Messages: []Message{{Role: RoleAssistant}}}
	before := EstimateInput(&request)
	request.Messages[0].Content = []Content{
		{Kind: ContentReasoning, ReasoningDetail: &ReasoningDetail{Type: ReasoningDetailText, Text: OptionalString{Present: true, Value: "12345678"}, Signature: OptionalString{Present: true, Value: "signed"}}},
		{Kind: ContentReasoning, ReasoningDetail: &ReasoningDetail{Type: ReasoningDetailEncrypted, Data: OptionalString{Present: true, Value: "opaque-state"}}},
	}
	after := EstimateInput(&request)
	if after.TextBytes-before.TextBytes != 8 || after.StructuredBytes != before.StructuredBytes || after.Tokens-before.Tokens != 3 || !after.HasNonText {
		t.Fatalf("continuity history was not reserved: before=%+v after=%+v", before, after)
	}
}

// Items that GPTs sent, and the tokens they were counted as. A byte a token made a
// Codex session look many times as long as it was.
func TestEncryptedReasoningIsEstimatedNearWhatItCosts(t *testing.T) {
	for _, thought := range []struct {
		items  []int
		tokens int
	}{
		{[]int{2680}, 29},
		{[]int{3000}, 67},
		{[]int{4364}, 187},
		{[]int{7308, 7032, 7268, 3300}, 1616},
		{[]int{8548, 9380, 8780, 5752, 8804, 9464, 9848, 8824, 9612, 8932, 8076, 9720, 8228, 9804, 8548, 9420, 9804, 9188, 8484, 3704}, 9608},
	} {
		request := Request{Messages: []Message{{Role: RoleAssistant}}}
		before := EstimateInput(&request)
		for _, size := range thought.items {
			request.Messages[0].Content = append(request.Messages[0].Content, Content{Kind: ContentReasoning, ReasoningDetail: &ReasoningDetail{
				Type: ReasoningDetailEncrypted, Data: OptionalString{Present: true, Value: strings.Repeat("g", size)},
			}})
		}
		after := EstimateInput(&request)
		if got := after.Tokens - before.Tokens; got < thought.tokens || got > 2*thought.tokens+200 {
			t.Errorf("%d items of %d tokens are estimated at %d", len(thought.items), thought.tokens, got)
		}
		if after.Tokens-after.ReserveTokens != before.Tokens {
			t.Errorf("a refusal rests on the estimate of encrypted reasoning: %+v", after)
		}
	}
}

// Blocks of thinking that Claude Sonnet 5.6 and Claude Opus 5.6 sent, and the tokens
// they were counted as when they came back. The signature has the whole thought, and the
// words are a summary, or none.
func TestSignedThinkingIsEstimatedNearWhatItCosts(t *testing.T) {
	for _, thought := range []struct{ signature, words, tokens int }{{840, 47, 8}, {1204, 495, 164}, {1356, 384, 215}, {41_224, 15_252, 16_639}} {
		signature, words := strings.Repeat("s", thought.signature), strings.Repeat("w", thought.words)
		present := func(value string) OptionalString { return OptionalString{Present: true, Value: value} }
		for name, block := range map[string]Content{
			"a summary": {Kind: ContentReasoning, Text: words, Signature: signature},
			"no words":  {Kind: ContentReasoning, Signature: signature},
			"typed":     {Kind: ContentReasoning, ReasoningDetail: &ReasoningDetail{Type: ReasoningDetailText, Text: present(words), Signature: present(signature)}},
		} {
			request := Request{Messages: []Message{{Role: RoleAssistant}}}
			before := EstimateInput(&request)
			request.Messages[0].Content = []Content{block}
			after := EstimateInput(&request)
			if got := after.Tokens - before.Tokens; got < thought.tokens || got > thought.tokens+thought.tokens/50+20 {
				t.Errorf("%s: a thought of %d tokens is estimated at %d", name, thought.tokens, got)
			}
			if after.Tokens-after.ReserveTokens != before.Tokens+textRateTokens(after.TextBytes) {
				t.Errorf("%s: a refusal rests on the estimate of a signature: %+v", name, after)
			}
			if !after.HasNonText {
				t.Errorf("%s: the block teaches the Router how long text is", name)
			}
		}
	}
}

// Structured bytes beyond the text rate, image reserves and media payloads are
// reserves; a request of prose and framing has none.
func TestInputEstimateSeparatesReserves(t *testing.T) {
	prose := Request{Messages: []Message{{Role: RoleUser, Content: []Content{{Kind: ContentText, Text: "12345678"}}}}}
	if estimate := EstimateInput(&prose); estimate.ReserveTokens != 0 {
		t.Fatalf("prose reserve = %d, want 0", estimate.ReserveTokens)
	}
	agent := prose
	agent.Messages = append(append([]Message(nil), prose.Messages...),
		Message{Role: RoleAssistant, Content: []Content{{Kind: ContentToolCall, ToolCall: &ToolCall{ID: "c", Name: "w", Arguments: string(make([]byte, 399))}}}},
		Message{Role: RoleUser, Content: []Content{{Kind: ContentImage, URL: "https://example.invalid/i"}, {Kind: ContentAudio, Data: string(make([]byte, 1000))}}},
	)
	estimate := EstimateInput(&agent)
	// 400 tool-call bytes keep 100 at the text rate; the image and the audio
	// payload are wholly reserve.
	want := 400 - 100 + InputImageTokens + 1000
	if estimate.ReserveTokens != want {
		t.Fatalf("reserve = %d, want %d (estimate %+v)", estimate.ReserveTokens, want, estimate)
	}
}
