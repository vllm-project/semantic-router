package dsl

import (
	"fmt"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func TestValidateImageFeatureProjectionInputs(t *testing.T) {
	diagnostics := func(name, source string) []Diagnostic {
		t.Helper()
		diags, errs := Validate(fmt.Sprintf(`
PROJECTION score image {
  method: "weighted_sum"
  inputs: [{ type: "image_features", name: %q, weight: 1.0, value_source: %q }]
}
`, name, source))
		if len(errs) > 0 {
			t.Fatalf("parse errors: %v", errs)
		}
		var found []Diagnostic
		for _, d := range diags {
			if strings.Contains(d.Message, "image_features") {
				found = append(found, d)
			}
		}
		return found
	}
	for _, name := range config.ImageFeatureNames() {
		if diags := diagnostics(name, "raw"); len(diags) != 0 {
			t.Fatalf("%s: unexpected diagnostics %v", name, diags)
		}
	}
	for _, input := range [][2]string{{"sharpness", "raw"}, {"low_contrast", "confidence"}} {
		diags := diagnostics(input[0], input[1])
		if len(diags) != 1 || diags[0].Level != DiagConstraint ||
			!strings.Contains(diags[0].Message, "image_features requires value_source raw and one of blur, edge_density, skew,") {
			t.Fatalf("%v: got %v", input, diags)
		}
	}
}
