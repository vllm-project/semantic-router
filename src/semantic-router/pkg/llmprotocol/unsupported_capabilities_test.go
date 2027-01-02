package llmprotocol

import (
	"reflect"
	"strings"
	"testing"
)

// A model can declare that its backends reject an optional sampling control,
// as a vLLM backend that runs speculative decoding rejects min_p and
// logit_bias, or an option no answer depends on, as Mistral rejects user, or
// lack the developer role, as DeepSeek V4 does; nothing else can be declared
// unsupported.
func TestOnlyDeclarableCapabilitiesCanBeDeclaredUnsupported(t *testing.T) {
	want := []string{
		"sampling_seed", "sampling_top_k", "sampling_penalties", "repetition_penalty",
		"sampling_min_p", "sampling_logit_bias",
		"end_user_id", "participant_names", "request_metadata", "request_storage", "prompt_cache_key", "prompt_cache_retention",
		"cache_isolation", "text_verbosity", "chat_template_kwargs", "developer_role",
	}
	if got := UnsupportedCapabilityNames(); !reflect.DeepEqual(got, want) {
		t.Fatalf("unsupported capability names = %v, want %v", got, want)
	}
	declared, err := ParseUnsupportedCapabilities([]string{"developer_role", "sampling_logit_bias", "sampling_min_p", "sampling_seed"})
	if err != nil {
		t.Fatal(err)
	}
	if !declared.Supports(CapabilitySamplingMinP) || !declared.Supports(CapabilitySamplingLogitBias) ||
		!declared.Supports(CapabilityDeveloperRole) || !declared.Supports(CapabilitySamplingSeed) {
		t.Fatalf("parsed %v", declared.Names())
	}
	choices := "use one of: " + strings.Join(want, ", ")
	for _, name := range []string{"image_input", "stop_sequences", "Sampling_Min_P", "min_p", "developer", ""} {
		_, err := ParseUnsupportedCapabilities([]string{name})
		if err == nil || !strings.Contains(err.Error(), choices) {
			t.Fatalf("%q was accepted or refused without the choices: %v", name, err)
		}
	}
}
