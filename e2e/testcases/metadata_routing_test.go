package testcases

import (
	"context"
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
)

func TestMetadataRoutingCasesPinTheCanaryBoundary(t *testing.T) {
	positives := 0
	for _, tc := range metadataRoutingCases {
		if tc.shouldMatch {
			positives++
			if tc.metadata["cohort"] != "canary" {
				t.Errorf("%s: positive case must send cohort=canary, got %v", tc.name, tc.metadata)
			}
		} else if tc.metadata["cohort"] == "canary" {
			t.Errorf("%s: negative case sends the matching value", tc.name)
		}
	}
	if positives != 1 || len(metadataRoutingCases) < 2 {
		t.Fatalf("cases = %d with %d positive, want one positive and negatives", len(metadataRoutingCases), positives)
	}
}

func TestRunMetadataRoutingCaseJudgesTheTrace(t *testing.T) {
	positive := metadataRoutingCase{name: "positive", metadata: map[string]string{"cohort": "canary"}, shouldMatch: true}
	negative := metadataRoutingCase{name: "negative", metadata: map[string]string{"cohort": "stable"}}
	for _, tc := range []struct {
		name     string
		testCase metadataRoutingCase
		recipe   string
		decision string
		trace    string
		wantErr  bool
	}{
		{"positive matches", positive, "metadata-policy", "metadata_recipe_decision", `signals=("metadata:canary_cohort")`, false},
		{"positive without rule", positive, "metadata-policy", "metadata_recipe_decision", `signals=()`, true},
		{"negative unmatched", negative, "metadata-policy", "", `signals=()`, false},
		{"negative matched rule", negative, "metadata-policy", "", `signals=("metadata:canary_cohort")`, true},
		{"negative target decision", negative, "metadata-policy", "metadata_recipe_decision", `signals=()`, true},
		{"negative without trace", negative, "metadata-policy", "", "", true},
		{"other recipe", negative, "default", "", `signals=()`, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var request struct {
					Model    string            `json:"model"`
					Metadata map[string]string `json:"metadata"`
				}
				if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
					t.Error(err)
				}
				if request.Model != metadataRoutingEntrypoint || !reflect.DeepEqual(request.Metadata, tc.testCase.metadata) {
					t.Errorf("request model=%q metadata=%v, want %s %v", request.Model, request.Metadata, metadataRoutingEntrypoint, tc.testCase.metadata)
				}
				if r.Header.Get("x-vsr-debug") != "true" {
					t.Error("metadata routing must opt in to the debug trace")
				}
				w.Header().Set("x-vsr-selected-recipe", tc.recipe)
				if tc.decision != "" {
					w.Header().Set("x-vsr-selected-decision", tc.decision)
				}
				if tc.trace != "" {
					w.Header().Set(traceHeader, tc.trace)
				}
				_, _ = w.Write([]byte(`{}`))
			}))
			defer server.Close()
			_, port, err := net.SplitHostPort(strings.TrimPrefix(server.URL, "http://"))
			if err != nil {
				t.Fatal(err)
			}
			err = runMetadataRoutingCase(context.Background(), port, tc.testCase)
			if (err != nil) != tc.wantErr {
				t.Fatalf("err = %v, wantErr %t", err, tc.wantErr)
			}
		})
	}
}
