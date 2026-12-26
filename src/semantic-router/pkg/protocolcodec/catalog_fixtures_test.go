package protocolcodec

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/catalog"
)

// catalogFixtureProblem says why a catalog conformance check's fixture names
// nothing here. The fixture is a path under this package's testdata, with
// #<case> for one named case of a golden file.
func catalogFixtureProblem(fixture string) string {
	path, name, hasCase := strings.Cut(fixture, "#")
	body, err := os.ReadFile(filepath.Join("testdata", filepath.FromSlash(path)))
	if err != nil {
		return "testdata has no file " + path
	}
	if !hasCase {
		return ""
	}
	var golden struct {
		Cases []struct {
			Name string `json:"name"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(body, &golden); err != nil {
		return path + " is not a golden file of named cases"
	}
	for _, goldenCase := range golden.Cases {
		if goldenCase.Name == name {
			return ""
		}
	}
	return path + " has no case " + name
}

// Image builds compile the catalog without this testdata, so the catalog
// generator checks only the form of a replayed check's fixture. Every replayed
// check in the built-in catalog must name a capture here, and a case its golden
// file holds.
func TestCatalogReplayedChecksNameCodecFixtures(t *testing.T) {
	const golden = "golden/capability/061-chat-openrouter-reasoning-details-stream-in.json"
	for _, test := range []struct{ fixture, problem string }{
		{fixture: "providers/ollama-0.40.17-chat-tool-call-stream.sse"},
		{fixture: golden + "#openrouter_gemini_recorded_tool_turn"},
		{
			fixture: "providers/ollama-0.40.17-no-such-capture.sse",
			problem: "testdata has no file providers/ollama-0.40.17-no-such-capture.sse",
		},
		{fixture: "providers", problem: "testdata has no file providers"},
		{fixture: golden + "#no_such_case", problem: golden + " has no case no_such_case"},
		{
			fixture: "providers/ollama-0.40.17-chat-tool-call-stream.sse#first",
			problem: "providers/ollama-0.40.17-chat-tool-call-stream.sse is not a golden file of named cases",
		},
	} {
		if got := catalogFixtureProblem(test.fixture); got != test.problem {
			t.Errorf("catalogFixtureProblem(%q) = %q, want %q", test.fixture, got, test.problem)
		}
	}

	registry, err := catalog.BuiltIn()
	if err != nil {
		t.Fatal(err)
	}
	for _, provider := range registry.Providers() {
		for index, check := range provider.Conformance.Checks {
			if check.Obtained != "replayed" {
				continue
			}
			if problem := catalogFixtureProblem(check.Fixture); problem != "" {
				t.Errorf("%s conformance check %d replays %q, but %s", provider.ID, index, check.Fixture, problem)
			}
		}
	}
}
