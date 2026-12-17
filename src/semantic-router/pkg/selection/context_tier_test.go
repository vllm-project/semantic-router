package selection

import (
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func TestContextTierCandidates(t *testing.T) {
	candidates := []config.ModelRef{{Model: "small"}, {Model: "wide-a"}, {Model: "mid"}, {Model: "unset"}, {Model: "wide-b"}}
	windows := map[string]int{"small": 131_072, "mid": 262_144, "wide-a": 1_048_576, "wide-b": 1_048_576, "unset": 0}
	models := func(refs []config.ModelRef) []string {
		out := make([]string, 0, len(refs))
		for _, ref := range refs {
			out = append(out, ref.Model)
		}
		return out
	}
	for _, tc := range []struct {
		name string
		tier int
		want []string
	}{
		{"the widest tier keeps its models in order", 1_048_576, []string{"wide-a", "wide-b"}},
		{"a wider window reaches a tier", 262_144, []string{"wide-a", "mid", "wide-b"}},
		{"the smallest tier keeps every known window", 131_072, []string{"small", "wide-a", "mid", "wide-b"}},
		{"a window one token short does not reach it", 131_073, []string{"wide-a", "mid", "wide-b"}},
		{"no candidate reaches a tier above every window", 2_000_000, []string{}},
		{"no tier", 0, []string{}},
		{"a negative tier", -1, []string{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := models(ContextTierCandidates(candidates, windows, tc.tier))
			if len(got) != len(tc.want) {
				t.Fatalf("expected %v, got %v", tc.want, got)
			}
			for i := range got {
				if got[i] != tc.want[i] {
					t.Fatalf("expected %v, got %v", tc.want, got)
				}
			}
		})
	}
	if held := ContextTierCandidates(candidates, nil, 1); len(held) != 0 {
		t.Fatalf("without windows no candidate reaches a tier, got %v", models(held))
	}
}
