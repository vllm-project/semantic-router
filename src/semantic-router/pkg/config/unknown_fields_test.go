package config

import (
	"strings"
	"testing"
)

// newerRouterConfig carries two fields this build does not know, as a config
// written for a newer Router does: one on the provider defaults and one in a
// recipe's decision.
const newerRouterConfig = `
version: v0.5
providers:
  defaults:
    model: private-model
    newer_default_policy: when_client_unset
  models:
    - name: private-model
      backend_refs: [{endpoint: 127.0.0.1:8000, provider: vllm}]
recipes:
  - name: default
    decisions:
      - name: everything
        priority: 100
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: private-model, newer_step_hint: next}]
`

// A reader of a newer Router's config gets the document without the fields
// this build does not know, which then loads, and the loader's diagnostic
// for each removed field.
func TestWithoutUnknownFieldsKeepsWhatThisBuildReads(t *testing.T) {
	if _, err := ParseYAMLBytesWithoutEnvExpansion([]byte(newerRouterConfig)); err == nil || !strings.Contains(err.Error(), "unknown field") {
		t.Fatalf("the strict loader accepted a newer Router's fields: %v", err)
	}
	stripped, removed, err := WithoutUnknownFields([]byte(newerRouterConfig))
	if err != nil {
		t.Fatal(err)
	}
	if len(removed) != 2 || !strings.Contains(removed[0], `"newer_default_policy"`) || !strings.Contains(removed[1], `"newer_step_hint"`) {
		t.Fatalf("removed = %q", removed)
	}
	cfg, err := ParseYAMLBytesWithoutEnvExpansion(stripped)
	if err != nil {
		t.Fatalf("the stripped document does not load: %v\n%s", err, stripped)
	}
	if len(cfg.Decisions) != 1 || cfg.Decisions[0].Name != "everything" || len(cfg.Decisions[0].ModelRefs) != 1 {
		t.Fatalf("the stripped document lost what this build reads: %+v", cfg.Decisions)
	}
}

// A document with nothing unknown comes back as it was.
func TestWithoutUnknownFieldsLeavesAKnownDocumentAlone(t *testing.T) {
	known := strings.ReplaceAll(strings.ReplaceAll(newerRouterConfig, "    newer_default_policy: when_client_unset\n", ""), ", newer_step_hint: next", "")
	stripped, removed, err := WithoutUnknownFields([]byte(known))
	if err != nil || removed != nil || string(stripped) != known {
		t.Fatalf("a known document changed: removed %q, err %v", removed, err)
	}
}
