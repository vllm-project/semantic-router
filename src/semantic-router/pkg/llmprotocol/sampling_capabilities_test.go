package llmprotocol

import (
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"
)

// The projection leaves out only the controls the model declares it lacks,
// reports each as dropped, and retires the source bytes that still carry
// them; the request it started from keeps both.
func TestProjectUnsupportedSamplingDropsOnlyDeclaredControls(t *testing.T) {
	minP := 0.05
	request := Request{
		Generation: 3,
		Trusted:    TrustedMetadata{SourceFormat: OpenAIChatV1},
		Sampling:   Sampling{MinP: &minP, LogitBias: map[string]float64{"42": -100}},
	}
	for _, tc := range []struct {
		name     string
		declared []Capability
		dropped  []string
	}{
		{name: "both", declared: []Capability{CapabilitySamplingMinP, CapabilitySamplingLogitBias}, dropped: []string{"min_p", "logit_bias"}},
		{name: "min_p only", declared: []Capability{CapabilitySamplingMinP}, dropped: []string{"min_p"}},
		{name: "logit_bias only", declared: []Capability{CapabilitySamplingLogitBias}, dropped: []string{"logit_bias"}},
		{name: "none"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			projected, diagnostics := ProjectUnsupportedSampling(request, Capabilities(tc.declared...), OpenAIChatV1)
			var fields []string
			for _, diagnostic := range diagnostics {
				if diagnostic.Action != DiagnosticDropped || diagnostic.Source != OpenAIChatV1 || diagnostic.Target != OpenAIChatV1 ||
					diagnostic.Reason != "the selected model does not support "+diagnostic.Field {
					t.Fatalf("diagnostic = %+v", diagnostic)
				}
				fields = append(fields, diagnostic.Field)
			}
			if !reflect.DeepEqual(fields, tc.dropped) {
				t.Fatalf("dropped %v, want %v", fields, tc.dropped)
			}
			keepsMinP, keepsBias := !slices.Contains(tc.dropped, "min_p"), !slices.Contains(tc.dropped, "logit_bias")
			if (projected.Sampling.MinP != nil) != keepsMinP || (projected.Sampling.LogitBias != nil) != keepsBias {
				t.Fatalf("projected sampling = %+v", projected.Sampling)
			}
			wantGeneration := request.Generation
			if len(tc.dropped) > 0 {
				wantGeneration++
			}
			if projected.Generation != wantGeneration {
				t.Fatalf("generation = %d, want %d", projected.Generation, wantGeneration)
			}
			if request.Sampling.MinP == nil || len(request.Sampling.LogitBias) != 1 {
				t.Fatalf("the source request lost its controls: %+v", request.Sampling)
			}
		})
	}
	if _, diagnostics := ProjectUnsupportedSampling(Request{}, Capabilities(CapabilitySamplingMinP, CapabilitySamplingLogitBias), OpenAIChatV1); diagnostics != nil {
		t.Fatalf("a request without the controls reported %+v", diagnostics)
	}
}

// The format projection leaves out each optional sampling control the request
// asks for and the target API cannot carry, says which API lacks it, and
// keeps what the API carries, explicit zero penalties (which ask for nothing)
// and the source request.
func TestProjectSamplingForFormatDropsWhatTheAPICannotCarry(t *testing.T) {
	seed, topK, penalty, zero, repetition, minP := int64(7), int64(40), 0.5, 0.0, 1.1, 0.05
	request := Request{
		Generation: 2,
		Trusted:    TrustedMetadata{SourceFormat: OpenAIChatV1},
		Sampling: Sampling{
			Seed: &seed, TopK: &topK, FrequencyPenalty: &penalty, PresencePenalty: &zero,
			RepetitionPenalty: &repetition, MinP: &minP, LogitBias: map[string]float64{"42": -100},
			Stop: []string{"\n\n"},
		},
	}
	carries := Capabilities(CapabilitySamplingTopK, CapabilityStopSequences)
	projected, diagnostics := ProjectSamplingForFormat(request, carries, AnthropicMessagesV1)
	var fields []string
	for _, diagnostic := range diagnostics {
		if diagnostic.Action != DiagnosticDropped || diagnostic.Source != OpenAIChatV1 || diagnostic.Target != AnthropicMessagesV1 ||
			diagnostic.Reason != "Anthropic Messages has no "+diagnostic.Field+" control" {
			t.Fatalf("diagnostic = %+v", diagnostic)
		}
		fields = append(fields, diagnostic.Field)
	}
	want := []string{"seed", "frequency_penalty", "presence_penalty", "repetition_penalty", "min_p", "logit_bias"}
	if !reflect.DeepEqual(fields, want) {
		t.Fatalf("dropped %v, want %v", fields, want)
	}
	kept := projected.Sampling
	if kept.Seed != nil || kept.FrequencyPenalty != nil || kept.RepetitionPenalty != nil || kept.MinP != nil || kept.LogitBias != nil ||
		kept.TopK == nil || len(kept.Stop) != 1 || projected.Generation != request.Generation+1 {
		t.Fatalf("projected = %+v (generation %d)", kept, projected.Generation)
	}
	if !carries.Contains(RequiredCapabilities(projected)) {
		t.Fatalf("the projected request still requires %v", RequiredCapabilities(projected).Names())
	}
	if request.Sampling.Seed == nil || request.Sampling.MinP == nil {
		t.Fatalf("the source request lost its controls: %+v", request.Sampling)
	}

	quiet := Request{Sampling: Sampling{FrequencyPenalty: &zero, PresencePenalty: &zero}}
	if _, diagnostics := ProjectSamplingForFormat(quiet, carries, AnthropicMessagesV1); diagnostics != nil {
		t.Fatalf("zero penalties ask for nothing, yet %+v", diagnostics)
	}
	if _, diagnostics := ProjectSamplingForFormat(request, Capabilities(CapabilitySamplingSeed, CapabilitySamplingTopK,
		CapabilitySamplingPenalties, CapabilityRepetitionPenalty, CapabilitySamplingMinP, CapabilitySamplingLogitBias,
		CapabilityStopSequences), OpenAIChatV1); diagnostics != nil {
		t.Fatalf("an API that carries every control dropped %+v", diagnostics)
	}
}

// Messages carries top_k but not -1, the value that turns it off; without a
// top_k Messages samples as -1 asks, so the projection leaves it out there.
func TestProjectSamplingForFormatDropsTopKOffForMessagesOnly(t *testing.T) {
	off := int64(-1)
	request := Request{Trusted: TrustedMetadata{SourceFormat: OpenAIChatV1}, Sampling: Sampling{TopK: &off}}
	topK := Capabilities(CapabilitySamplingTopK)
	projected, diagnostics := ProjectSamplingForFormat(request, topK, AnthropicMessagesV1)
	if projected.Sampling.TopK != nil || len(diagnostics) != 1 || diagnostics[0].Field != "top_k" ||
		!strings.Contains(diagnostics[0].Reason, "cannot carry top_k=-1") {
		t.Fatalf("Messages: top_k %v, diagnostics %+v", projected.Sampling.TopK, diagnostics)
	}
	if projected, diagnostics := ProjectSamplingForFormat(request, topK, OpenAIChatV1); projected.Sampling.TopK == nil || diagnostics != nil {
		t.Fatalf("Chat Completions carries top_k=-1: %v, %+v", projected.Sampling.TopK, diagnostics)
	}
}

func TestLogitBiasRequiresItsCapabilityAndBlocks(t *testing.T) {
	request := Request{Sampling: Sampling{LogitBias: map[string]float64{"42": 5}}}
	if !RequiredCapabilities(request).Supports(CapabilitySamplingLogitBias) {
		t.Fatal("logit_bias does not require sampling_logit_bias")
	}
	if RequiredCapabilities(Request{Sampling: Sampling{LogitBias: map[string]float64{}}}).Supports(CapabilitySamplingLogitBias) {
		t.Fatal("an empty logit_bias requires sampling_logit_bias")
	}
	if blocked, err := BlockRequestField(&request, "logit_bias"); err != nil || !blocked || request.Sampling.LogitBias != nil {
		t.Fatalf("logit_bias was not blocked: blocked=%t err=%v sampling=%+v", blocked, err, request.Sampling)
	}
	if blocked, _ := BlockRequestField(&request, "logit_bias"); blocked {
		t.Fatal("blocking an absent logit_bias reported a change")
	}
}

func TestLogitBiasValidation(t *testing.T) {
	limits := DefaultPolicy().Limits
	limits.LogitBiasEntries = 3
	for _, bias := range []map[string]float64{
		{"0": -100, "42": 100, "151643": 2.5},
		{},
	} {
		request := validSemanticRequest()
		request.Sampling.LogitBias = bias
		if err := ValidateRequest(request, limits); err != nil {
			t.Fatalf("valid logit_bias %v refused: %v", bias, err)
		}
	}
	for _, bias := range []map[string]float64{
		{"token": 1},
		{"-1": 1},
		{"+1": 1},
		{"1.5": 1},
		{"": 1},
		{strconv.FormatUint(1<<32, 10): 1},
		{"1": 100.5},
		{"1": -101},
		{"1": 1, "2": 1, "3": 1, "4": 1},
	} {
		request := validSemanticRequest()
		request.Sampling.LogitBias = bias
		if err := ValidateRequest(request, limits); err == nil {
			t.Fatalf("invalid logit_bias %v accepted", bias)
		}
	}
}
