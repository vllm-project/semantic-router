package config

import (
	"fmt"
	"strings"
	"testing"
)

func TestEvaluateYAMLBytesGoldenCorpus(t *testing.T) {
	t.Setenv("DRYRUN_SECRET_CANARY", "env-secret-must-not-expand")

	tests := []struct {
		name         string
		yaml         string
		wantValid    bool
		wantCode     string
		wantStage    string
		wantField    string
		wantWarning  string
		wantContains string
	}{
		{
			name: "valid canonical config with renamed form warning",
			yaml: `
version: v0.5
providers:
  defaults:
    model: m1
  models:
    - name: m1
      backend_refs:
        - endpoint: 127.0.0.1:8000
recipes:
  - name: default
    signals:
      decision:
        - name: needs_tools
          question: {type: noul, instructions: "Does the request need a tool?"}
`,
			wantValid:   true,
			wantWarning: CodeRenamedSignalType,
		},
		{
			name:      "yaml parse error",
			yaml:      "version: v0.5\nproviders: [unterminated\n",
			wantValid: false,
			wantCode:  DiagnosticCodeYAMLParseError,
			wantStage: DiagnosticStageParse,
		},
		{
			name: "legacy top-level key requires canonical v0.5",
			yaml: `
vllm_endpoints:
  - name: e1
    address: 127.0.0.1
    port: 8000
`,
			wantValid: false,
			wantCode:  DiagnosticCodeCanonicalRequired,
			wantStage: DiagnosticStageNormalize,
		},
		{
			name: "unknown field reports exact path and suggestion",
			yaml: `
version: v0.5
providers:
  defaults:
    model: m1
  models:
    - name: m1
      descriptin: typo
      backend_refs:
        - endpoint: 127.0.0.1:8000
recipes:
  - name: default
`,
			wantValid:    false,
			wantCode:     DiagnosticCodeUnknownField,
			wantStage:    DiagnosticStageValidate,
			wantField:    "providers.models[0]",
			wantContains: `did you mean "description"`,
		},
		{
			name: "unresolved signal reference",
			yaml: `
version: v0.5
providers:
  defaults:
    model: m1
  models:
    - name: m1
      backend_refs:
        - endpoint: 127.0.0.1:8000
recipes:
  - name: default
    decisions:
      - name: triage
        priority: 10
        rules:
          operator: AND
          conditions:
            - type: keyword
              name: missing_keywords
        modelRefs:
          - model: m1
            use_reasoning: false
`,
			wantValid: false,
			wantCode:  DiagnosticCodeUnresolvedReference,
			wantStage: DiagnosticStageResolve,
		},
		{
			name: "projection dependency cycle",
			yaml: `
version: v0.5
providers:
  defaults:
    model: m1
  models:
    - name: m1
      backend_refs:
        - endpoint: 127.0.0.1:8000
recipes:
  - name: default
    projections:
      scores:
        - name: alpha
          method: weighted_sum
          inputs:
            - type: projection
              name: beta
              weight: 1.0
        - name: beta
          method: weighted_sum
          inputs:
            - type: projection
              name: alpha
              weight: 1.0
`,
			wantValid:    false,
			wantCode:     DiagnosticCodeDependencyCycle,
			wantStage:    DiagnosticStageResolve,
			wantContains: "dependency cycle",
		},
		{
			name: "fusion invalid fallback target",
			yaml: `
version: v0.5
providers:
  defaults:
    model: m1
  models:
    - name: m1
      backend_refs:
        - endpoint: 127.0.0.1:8000
recipes:
  - name: default
    decisions:
      - name: panel_route
        priority: 10
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: m1
            use_reasoning: false
        algorithm:
          type: fusion
          fusion:
            analysis_models: [m1]
            model: m1
            quorum_failure_policy: fallback
            quorum_fallback_target: missing-model
`,
			wantValid:    false,
			wantCode:     DiagnosticCodeFallbackInvalid,
			wantStage:    DiagnosticStageValidate,
			wantField:    "algorithm.fusion.quorum_fallback_target",
			wantContains: "missing-model",
		},
		{
			name: "invalid quorum min_successful_responses",
			yaml: `
version: v0.5
providers:
  defaults:
    model: m1
  models:
    - name: m1
      backend_refs:
        - endpoint: 127.0.0.1:8000
recipes:
  - name: default
    decisions:
      - name: panel_route
        priority: 10
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: m1
            use_reasoning: false
        algorithm:
          type: fusion
          fusion:
            analysis_models: [m1]
            model: m1
            min_successful_responses: 5
`,
			wantValid:    false,
			wantCode:     DiagnosticCodeQuorumInvalid,
			wantStage:    DiagnosticStageValidate,
			wantContains: "min_successful_responses",
		},
		{
			name: "invalid algorithm budget max_calls",
			yaml: `
version: v0.5
providers:
  defaults:
    model: m1
  models:
    - name: m1
      backend_refs:
        - endpoint: 127.0.0.1:8000
recipes:
  - name: default
    decisions:
      - name: panel_route
        priority: 10
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: m1
            use_reasoning: false
        algorithm:
          type: fusion
          budget:
            deadline: 10s
            max_calls: 0
          fusion:
            analysis_models: [m1]
            model: m1
`,
			wantValid:    false,
			wantCode:     DiagnosticCodeBudgetInvalid,
			wantStage:    DiagnosticStageValidate,
			wantContains: "max_calls",
		},
		{
			name: "unsupported modality capability",
			yaml: `
version: v0.5
providers:
  defaults:
    model: m1
  models:
    - name: m1
      backend_refs:
        - endpoint: 127.0.0.1:8000
recipes:
  - name: default
    signals:
      input_modality:
        - name: smell_input
          modality: smell
`,
			wantValid:    false,
			wantCode:     DiagnosticCodeCapabilityMismatch,
			wantStage:    DiagnosticStageValidate,
			wantContains: "modality",
		},
		{
			name: "duplicate decision conflict",
			yaml: `
version: v0.5
providers:
  defaults:
    model: m1
  models:
    - name: m1
      backend_refs:
        - endpoint: 127.0.0.1:8000
recipes:
  - name: default
    decisions:
      - name: dup_route
        priority: 10
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: m1
            use_reasoning: false
      - name: dup_route
        priority: 5
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: m1
            use_reasoning: false
`,
			wantValid:    false,
			wantCode:     DiagnosticCodeConflict,
			wantStage:    DiagnosticStageValidate,
			wantContains: "duplicate",
		},
		{
			name: "deprecated removed field",
			yaml: `
version: v0.5
providers:
  defaults:
    model: m1
  models:
    - name: m1
      backend_refs:
        - endpoint: 127.0.0.1:8000
recipes:
  - name: default
global:
  router:
    model_selection:
      lookup_tables: {}
`,
			wantValid:    false,
			wantCode:     DiagnosticCodeDeprecatedField,
			wantStage:    DiagnosticStageNormalize,
			wantContains: "lookup_tables",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			normalized, warnings, errs := EvaluateYAMLBytes([]byte(tc.yaml))
			if strings.Contains(string(normalized), "env-secret-must-not-expand") {
				t.Fatal("EvaluateYAMLBytes expanded environment secret")
			}
			if tc.wantValid {
				if len(errs) != 0 {
					t.Fatalf("expected valid config, got errors: %+v", errs)
				}
				if len(normalized) == 0 {
					t.Fatal("expected non-empty normalized YAML")
				}
				if tc.wantWarning != "" {
					found := false
					for _, w := range warnings {
						if w.Code == tc.wantWarning && w.Severity == DiagnosticSeverityWarning {
							found = true
							break
						}
					}
					if !found {
						t.Fatalf("expected warning %q, got %+v", tc.wantWarning, warnings)
					}
				}
				return
			}

			if len(errs) == 0 {
				t.Fatalf("expected error diagnostic (%s/%s), got none", tc.wantCode, tc.wantStage)
			}
			if len(normalized) != 0 {
				t.Fatalf("expected empty normalized YAML on failure, got %q", string(normalized))
			}
			diag := errs[0]
			if diag.Severity != DiagnosticSeverityError {
				t.Errorf("severity = %q, want %q", diag.Severity, DiagnosticSeverityError)
			}
			if diag.Code != tc.wantCode {
				t.Errorf("code = %q, want %q (diag=%+v)", diag.Code, tc.wantCode, diag)
			}
			if diag.Stage != tc.wantStage {
				t.Errorf("stage = %q, want %q (diag=%+v)", diag.Stage, tc.wantStage, diag)
			}
			if tc.wantField != "" && diag.Field != tc.wantField {
				t.Errorf("field = %q, want %q (diag=%+v)", diag.Field, tc.wantField, diag)
			}
			if tc.wantContains != "" && !strings.Contains(diag.Message, tc.wantContains) {
				t.Errorf("message = %q, want substring %q", diag.Message, tc.wantContains)
			}

			// Parity check: canonical loader without env expansion must agree on validity.
			_, parseErr := ParseYAMLBytesWithoutEnvExpansion([]byte(tc.yaml))
			if parseErr == nil {
				t.Fatalf("parity mismatch: EvaluateYAMLBytes failed with %+v but ParseYAMLBytesWithoutEnvExpansion succeeded", diag)
			}
		})
	}
}

func TestDiffDocumentsRedactionKeyedMatchingAndTruncation(t *testing.T) {
	active := map[string]interface{}{
		"version": "v0.5",
		"providers": map[string]interface{}{
			"models": []interface{}{
				map[string]interface{}{
					"name": "m1",
					"backend_refs": []interface{}{
						map[string]interface{}{
							"endpoint": "127.0.0.1:8000",
							"api_key":  "plain-secret-old",
							"weight":   1,
						},
					},
				},
				map[string]interface{}{
					"name": "m2",
					"backend_refs": []interface{}{
						map[string]interface{}{"endpoint": "127.0.0.1:8001"},
					},
				},
			},
		},
		"recipes": []interface{}{
			map[string]interface{}{
				"name":        "default",
				"description": "initial",
			},
		},
	}
	candidate := map[string]interface{}{
		"version": "v0.5",
		"providers": map[string]interface{}{
			"models": []interface{}{
				map[string]interface{}{
					"name": "m1",
					"backend_refs": []interface{}{
						map[string]interface{}{
							"endpoint":    "127.0.0.1:8000",
							"api_key":     "plain-secret-new",
							"api_key_env": "${MY_KEY}",
							"weight":      2,
						},
					},
				},
				map[string]interface{}{
					"name": "m3",
					"backend_refs": []interface{}{
						map[string]interface{}{"endpoint": "127.0.0.1:8002"},
					},
				},
			},
		},
		"recipes": []interface{}{
			map[string]interface{}{
				"name":        "default",
				"description": "updated",
			},
		},
	}

	diff := DiffDocuments(active, candidate, MaxDiffEntries)
	if diff.Truncated {
		t.Fatal("unexpected truncation for small diff")
	}

	// m2 removed, m3 added, m1 weight changed, default description changed;
	// plaintext api_key rotation remains visible as [REDACTED] -> [REDACTED].
	if len(diff.Added) != 2 {
		t.Fatalf("added = %+v, want 2 entries (m3 and api_key_env)", diff.Added)
	}
	if len(diff.Removed) != 1 || diff.Removed[0].Path != `providers.models[name="m2"]` {
		t.Fatalf("removed = %+v, want providers.models[name=\"m2\"]", diff.Removed)
	}
	changedByPath := map[string]ConfigDiffEntry{}
	for _, entry := range diff.Changed {
		changedByPath[entry.Path] = entry
	}
	weightEntry, ok := changedByPath[`providers.models[name="m1"].backend_refs[0].weight`]
	if !ok || weightEntry.Old != 1 || weightEntry.New != 2 {
		t.Fatalf("weight diff = %+v, want old=1 new=2", weightEntry)
	}
	descEntry, ok := changedByPath[`recipes[name="default"].description`]
	if !ok || descEntry.Old != "initial" || descEntry.New != "updated" {
		t.Fatalf("description diff = %+v, want old=initial new=updated", descEntry)
	}
	apiKeyEntry, ok := changedByPath[`providers.models[name="m1"].backend_refs[0].api_key`]
	if !ok || apiKeyEntry.Old != RedactedValue || apiKeyEntry.New != RedactedValue {
		t.Fatalf("rotated api_key diff = %+v (ok=%v), want old=%q new=%q", apiKeyEntry, ok, RedactedValue, RedactedValue)
	}

	// Verify plaintext -> env reference redacts only the plaintext side.
	candidate2 := map[string]interface{}{
		"providers": map[string]interface{}{
			"api_key": "${MY_KEY}",
		},
	}
	active2 := map[string]interface{}{
		"providers": map[string]interface{}{
			"api_key": "plain-secret-old",
		},
	}
	secretDiff := DiffDocuments(active2, candidate2, MaxDiffEntries)
	if len(secretDiff.Changed) != 1 || secretDiff.Changed[0].Old != RedactedValue || secretDiff.Changed[0].New != "${MY_KEY}" {
		t.Fatalf("secret diff = %+v, want old=%q new=${MY_KEY}", secretDiff.Changed, RedactedValue)
	}
}

func TestDiffDocumentsSecretRotationAndNestedStringSanitization(t *testing.T) {
	t.Run("plaintext secret rotation emits redacted change", func(t *testing.T) {
		active := map[string]interface{}{
			"providers": map[string]interface{}{
				"api_key": "sk-old-secret",
			},
		}
		candidate := map[string]interface{}{
			"providers": map[string]interface{}{
				"api_key": "sk-new-secret",
			},
		}

		diff := DiffDocuments(active, candidate, MaxDiffEntries)
		if len(diff.Added) != 0 || len(diff.Removed) != 0 || len(diff.Changed) != 1 {
			t.Fatalf("diff = %+v, want single changed entry", diff)
		}
		entry := diff.Changed[0]
		if entry.Path != "providers.api_key" || entry.Old != RedactedValue || entry.New != RedactedValue {
			t.Fatalf("changed entry = %+v, want path=providers.api_key old/new=%q", entry, RedactedValue)
		}

		// Unchanged secret must remain a no-op diff.
		same := DiffDocuments(active, active, MaxDiffEntries)
		if len(same.Added) != 0 || len(same.Removed) != 0 || len(same.Changed) != 0 {
			t.Fatalf("unchanged secret diff = %+v, want empty", same)
		}
	})

	t.Run("structured secret value rotation emits redacted change", func(t *testing.T) {
		active := map[string]interface{}{
			"credentials": map[string]interface{}{"token": "old"},
		}
		candidate := map[string]interface{}{
			"credentials": map[string]interface{}{"token": "new"},
		}

		diff := DiffDocuments(active, candidate, MaxDiffEntries)
		if len(diff.Changed) != 1 || diff.Changed[0].Path != "credentials" ||
			diff.Changed[0].Old != RedactedValue || diff.Changed[0].New != RedactedValue {
			t.Fatalf("structured secret diff = %+v, want single [REDACTED]->[REDACTED] change", diff)
		}
	})

	t.Run("nested strings inside added and removed subtrees are capped without mutating inputs", func(t *testing.T) {
		longVal := strings.Repeat("a", 5000)
		longSliceVal := strings.Repeat("b", 5000)
		nestedAdded := map[string]interface{}{
			"note": longVal,
			"tags": []interface{}{longSliceVal},
		}
		nestedRemoved := map[string]interface{}{
			"old_note": longVal,
		}
		active := map[string]interface{}{
			"removed_block": nestedRemoved,
		}
		candidate := map[string]interface{}{
			"added_block": nestedAdded,
		}

		diff := DiffDocuments(active, candidate, MaxDiffEntries)
		if len(diff.Added) != 1 || len(diff.Removed) != 1 || len(diff.Changed) != 0 {
			t.Fatalf("diff counts = added:%d removed:%d changed:%d, want 1/1/0", len(diff.Added), len(diff.Removed), len(diff.Changed))
		}

		wantCappedA := strings.Repeat("a", maxDiffStringBytes) + "..."
		wantCappedB := strings.Repeat("b", maxDiffStringBytes) + "..."
		addedMap, ok := diff.Added[0].New.(map[string]interface{})
		if !ok {
			t.Fatalf("added.New type = %T, want map[string]interface{}", diff.Added[0].New)
		}
		if got := addedMap["note"]; got != wantCappedA {
			t.Fatalf("nested map string len=%d, want capped len=%d", len(fmt.Sprint(got)), len(wantCappedA))
		}
		addedTags, ok := addedMap["tags"].([]interface{})
		if !ok || len(addedTags) != 1 || addedTags[0] != wantCappedB {
			t.Fatalf("nested slice string = %#v, want capped string", addedMap["tags"])
		}

		removedMap, ok := diff.Removed[0].Old.(map[string]interface{})
		if !ok {
			t.Fatalf("removed.Old type = %T, want map[string]interface{}", diff.Removed[0].Old)
		}
		if got := removedMap["old_note"]; got != wantCappedA {
			t.Fatalf("removed nested string = %q, want capped string", got)
		}

		// Caller inputs must remain unmodified.
		if nestedAdded["note"] != longVal || nestedAdded["tags"].([]interface{})[0] != longSliceVal {
			t.Fatal("DiffDocuments mutated caller input map/slice")
		}
		if nestedRemoved["old_note"] != longVal {
			t.Fatal("DiffDocuments mutated caller removed input map")
		}
	})
}

func TestDiffDocumentsTruncatesAtBoundDeterministically(t *testing.T) {
	active := map[string]interface{}{}
	candidate := map[string]interface{}{}
	for i := 0; i < MaxDiffEntries+25; i++ {
		candidate[fmt.Sprintf("field_%03d", i)] = i
	}

	diff1 := DiffDocuments(active, candidate, MaxDiffEntries)
	diff2 := DiffDocuments(active, candidate, MaxDiffEntries)
	if !diff1.Truncated {
		t.Fatal("expected truncated=true when candidate exceeds MaxDiffEntries")
	}
	if got := len(diff1.Added) + len(diff1.Removed) + len(diff1.Changed); got != MaxDiffEntries {
		t.Fatalf("total diff entries = %d, want %d", got, MaxDiffEntries)
	}
	if diff1.Added[0].Path != "field_000" || diff1.Added[len(diff1.Added)-1].Path != fmt.Sprintf("field_%03d", MaxDiffEntries-1) {
		t.Fatalf("diff order not deterministic: first=%q last=%q", diff1.Added[0].Path, diff1.Added[len(diff1.Added)-1].Path)
	}
	if fmt.Sprintf("%+v", diff1) != fmt.Sprintf("%+v", diff2) {
		t.Fatal("diff output is not deterministic across invocations")
	}
}
