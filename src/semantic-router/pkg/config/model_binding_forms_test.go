package config

import (
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

func TestModelBindingAcceptsOnlyADeployment(t *testing.T) {
	for _, removed := range []string{"head", "operating_point", "contract", "adapter", "mapping_path", "pair_scorer"} {
		t.Run(removed, func(t *testing.T) {
			var binding ModelBinding
			err := yaml.Unmarshal([]byte(removed+": x\n"), &binding)
			if err == nil {
				t.Fatalf("ModelBinding accepted removed field %q", removed)
			}
			if !strings.Contains(err.Error(), "is not a binding field") {
				t.Fatalf("error = %v, want a binding-field rejection", err)
			}
		})
	}
	for name, document := range map[string]string{
		"deployment name":   "local-vela\n",
		"deployment object": "deployment: local-vela\n",
	} {
		t.Run(name, func(t *testing.T) {
			var binding ModelBinding
			if err := yaml.Unmarshal([]byte(document), &binding); err != nil {
				t.Fatal(err)
			}
			if binding.Deployment != "local-vela" {
				t.Fatalf("Deployment = %q, want local-vela", binding.Deployment)
			}
		})
	}
}
