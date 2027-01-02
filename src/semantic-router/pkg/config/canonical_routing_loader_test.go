package config

import (
	"fmt"
	"reflect"
	"strings"
	"testing"
)

func TestParseRoutingYAMLBytesMatchesCanonicalContract(t *testing.T) {
	base := `version: %s
tag: %s
providers:
  defaults:
    model: model-a
  models:
    - name: model-a
      backend_refs:
        - endpoint: 127.0.0.1:8000
          provider: vllm
recipes:
  - name: default
`

	tests := []struct {
		name        string
		yaml        string
		wantErr     string
		wantAccept  bool
		checkParity bool
	}{
		{
			name: "omitted version accepted",
			yaml: `recipes:
  - name: default
`,
			wantAccept: true,
		},
		{
			name:        "supported version accepted",
			yaml:        fmt.Sprintf(base, CanonicalConfigVersion, `""`),
			wantAccept:  true,
			checkParity: true,
		},
		{
			name:        "older v0.1 version rejected",
			yaml:        fmt.Sprintf(base, "v0.1", `""`),
			wantErr:     "config schema v0.1 is removed",
			checkParity: true,
		},
		{
			name:        "removed v0.3 version rejected",
			yaml:        fmt.Sprintf(base, "v0.3", `""`),
			wantErr:     "config schema v0.3 is removed",
			checkParity: true,
		},
		{
			name:        "older v0.4 version rejected",
			yaml:        fmt.Sprintf(base, "v0.4", `""`),
			wantErr:     "unsupported config version",
			checkParity: true,
		},
		{
			name:        "future version rejected",
			yaml:        fmt.Sprintf(base, "v99", `""`),
			wantErr:     "unsupported config version",
			checkParity: true,
		},
		{
			name:        "valid max-length tag accepted",
			yaml:        fmt.Sprintf(base, CanonicalConfigVersion, fmt.Sprintf("%q", strings.Repeat("a", MaxConfigTagLength))),
			wantAccept:  true,
			checkParity: true,
		},
		{
			name:        "tag with control character rejected",
			yaml:        fmt.Sprintf(base, CanonicalConfigVersion, `"bad\ntag"`),
			wantErr:     "control characters are not allowed",
			checkParity: true,
		},
		{
			name:        "tag with DEL character rejected",
			yaml:        fmt.Sprintf(base, CanonicalConfigVersion, `"bad\x7ftag"`),
			wantErr:     "control characters are not allowed",
			checkParity: true,
		},
		{
			name:        "over-length tag rejected",
			yaml:        fmt.Sprintf(base, CanonicalConfigVersion, fmt.Sprintf("%q", strings.Repeat("a", MaxConfigTagLength+1))),
			wantErr:     "at most 128 characters",
			checkParity: true,
		},
		{
			name: "streamed_body enabled without max_bytes rejected",
			yaml: `version: v0.5
global:
  router:
    streamed_body:
      enabled: true
providers:
  defaults:
    model: model-a
  models:
    - name: model-a
      backend_refs:
        - endpoint: 127.0.0.1:8000
          provider: vllm
recipes:
  - name: default
`,
			wantErr:     "global.router.streamed_body.max_bytes",
			checkParity: true,
		},
		{
			name: "streamed_body enabled with negative max_bytes rejected",
			yaml: `version: v0.5
global:
  router:
    streamed_body:
      enabled: true
      max_bytes: -1
providers:
  defaults:
    model: model-a
  models:
    - name: model-a
      backend_refs:
        - endpoint: 127.0.0.1:8000
          provider: vllm
recipes:
  - name: default
`,
			wantErr:     "global.router.streamed_body.max_bytes",
			checkParity: true,
		},
		{
			name: "streamed_body enabled with positive max_bytes accepted",
			yaml: `version: v0.5
global:
  router:
    streamed_body:
      enabled: true
      max_bytes: 4096
providers:
  defaults:
    model: model-a
  models:
    - name: model-a
      backend_refs:
        - endpoint: 127.0.0.1:8000
          provider: vllm
recipes:
  - name: default
`,
			wantAccept:  true,
			checkParity: true,
		},
		{
			name: "negative reasoning_min_output_tokens rejected",
			yaml: `version: v0.5
providers:
  defaults:
    model: model-a
    reasoning_min_output_tokens: -1
  models:
    - name: model-a
      backend_refs:
        - endpoint: 127.0.0.1:8000
          provider: vllm
recipes:
  - name: default
`,
			wantErr:     "reasoning_min_output_tokens",
			checkParity: true,
		},
		{
			name: "invalid reasoning_effort_policy rejected",
			yaml: `version: v0.5
providers:
  defaults:
    model: model-a
    reasoning_effort_policy: invalid_policy
  models:
    - name: model-a
      backend_refs:
        - endpoint: 127.0.0.1:8000
          provider: vllm
recipes:
  - name: default
`,
			wantErr:     "providers.defaults.reasoning_effort_policy",
			checkParity: true,
		},
		{
			name: "valid providers.defaults accepted",
			yaml: `version: v0.5
providers:
  defaults:
    model: model-a
    reasoning_min_output_tokens: 128
    reasoning_effort_policy: when_client_unset
  models:
    - name: model-a
      backend_refs:
        - endpoint: 127.0.0.1:8000
          provider: vllm
recipes:
  - name: default
`,
			wantAccept:  true,
			checkParity: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg, routingErr := ParseRoutingYAMLBytes([]byte(tc.yaml))
			var fullErr error
			if tc.checkParity {
				_, fullErr = ParseYAMLBytes([]byte(tc.yaml))
			}

			if tc.wantAccept {
				if routingErr != nil {
					t.Fatalf("ParseRoutingYAMLBytes() unexpected error: %v", routingErr)
				}
				if cfg == nil {
					t.Fatal("ParseRoutingYAMLBytes() returned nil config")
				}
				if tc.checkParity && fullErr != nil {
					t.Fatalf("ParseYAMLBytes() unexpected error: %v", fullErr)
				}
				return
			}

			if routingErr == nil || !strings.Contains(routingErr.Error(), tc.wantErr) {
				t.Fatalf("ParseRoutingYAMLBytes() err = %v, want substring %q", routingErr, tc.wantErr)
			}
			if tc.checkParity {
				if fullErr == nil || !strings.Contains(fullErr.Error(), tc.wantErr) {
					t.Fatalf("ParseYAMLBytes() err = %v, want substring %q matching ParseRoutingYAMLBytes", fullErr, tc.wantErr)
				}
			}
		})
	}
}

func TestClosestFieldDeterministicTieBreaking(t *testing.T) {
	known := map[string]fieldEntry{
		"foo": {},
		"baz": {},
		"bar": {},
		"bat": {},
	}
	const want = "bar"
	for i := 0; i < 50; i++ {
		if got := closestField("ba", known); got != want {
			t.Fatalf("iteration %d: closestField(\"ba\") = %q, want %q", i, got, want)
		}
	}
	if got := closestField("service", map[string]fieldEntry{"version": {}, "tag": {}}); got != "" {
		t.Fatalf("closestField(\"service\") = %q, want empty string for edit distance 4", got)
	}

	// End-to-end check on a real CanonicalConfig document where unknown key "a"
	// under providers.models[0] ties at edit distance 3 with both "name" and
	// "tags", so diagnostics must stay deterministic across repeated runs.
	doc := []byte(`version: v0.5
providers:
  defaults:
    model: model-a
  models:
    - name: model-a
      a: true
      backend_refs:
        - endpoint: 127.0.0.1:8000
          provider: vllm
recipes:
  - name: default
`)
	firstErr := validateKnownFields(mustParseRawConfigMap(t, doc), reflect.TypeOf(CanonicalConfig{}))
	if firstErr == nil {
		t.Fatal("expected unknown field error")
	}
	wantDiag := `unknown field "a" in providers.models[0]; did you mean "name"?`
	if !strings.Contains(firstErr.Error(), wantDiag) {
		t.Fatalf("validateKnownFields() = %q, want %q", firstErr.Error(), wantDiag)
	}
	for i := 0; i < 50; i++ {
		err := validateKnownFields(mustParseRawConfigMap(t, doc), reflect.TypeOf(CanonicalConfig{}))
		if err == nil || err.Error() != firstErr.Error() {
			t.Fatalf("iteration %d: validateKnownFields() = %v, want %v", i, err, firstErr)
		}
	}
}

func mustParseRawConfigMap(t *testing.T, data []byte) map[string]interface{} {
	t.Helper()
	raw, err := parseRawConfigMap(data)
	if err != nil {
		t.Fatalf("parseRawConfigMap() error: %v", err)
	}
	return raw
}
