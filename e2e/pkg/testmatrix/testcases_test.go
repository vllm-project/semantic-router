package testmatrix

import (
	"testing"

	"github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

func TestBaselineInventoryHasNoDuplicates(t *testing.T) {
	full := BaselineCases()
	if len(full) != 36 {
		t.Fatalf("inventory changed: %d cases", len(full))
	}
	seen := map[string]bool{}
	for _, name := range full {
		if seen[name] {
			t.Fatal("duplicate", name)
		}
		seen[name] = true
	}
}

// BaselineSuites is the enumerable form of the scopes testcases.InScope
// accepts. InScope does not read the list, so both directions are checked:
// every listed suite must be accepted, the empty suite must resolve to
// "standard" for every priority, and a suite outside the list must be rejected.
func TestBaselineSuitesEnumerateTheAcceptedScopes(t *testing.T) {
	priorities := []testcases.Priority{testcases.P0, testcases.P1, testcases.P2}
	for _, suite := range BaselineSuites {
		for _, priority := range priorities {
			if _, err := testcases.InScope(testcases.TestCase{Priority: priority}, suite); err != nil {
				t.Fatalf("listed suite %q rejected by testcases.InScope for priority %q: %v", suite, priority, err)
			}
		}
	}
	for _, priority := range priorities {
		tc := testcases.TestCase{Priority: priority}
		standard, err := testcases.InScope(tc, "standard")
		if err != nil {
			t.Fatal(err)
		}
		empty, err := testcases.InScope(tc, "")
		if err != nil {
			t.Fatal(err)
		}
		if empty != standard {
			t.Fatalf("empty suite differs from standard for priority %q: got %v, want %v", priority, empty, standard)
		}
	}
	listed := map[string]bool{}
	for _, suite := range BaselineSuites {
		listed[suite] = true
	}
	if listed["nightly-only"] {
		t.Fatal("test precondition: the probe suite name must not be listed")
	}
	if _, err := testcases.InScope(testcases.TestCase{}, "nightly-only"); err == nil {
		t.Fatal("unlisted suite accepted; add it to BaselineSuites or reject it in testcases.InScope")
	}
}
