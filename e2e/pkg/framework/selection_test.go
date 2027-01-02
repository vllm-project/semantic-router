package framework

// These tests pin the effective-selection contract the runner executes across
// explicit -tests overrides and priority-based scopes (p0, standard, full).

import (
	"context"
	"reflect"
	"testing"

	"k8s.io/client-go/kubernetes"

	"github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

func init() {
	noop := func(context.Context, *kubernetes.Clientset, testcases.TestCaseOptions) error { return nil }
	testcases.Register("selection-test-p0", testcases.TestCase{Priority: testcases.P0, Fn: noop})
	testcases.Register("selection-test-p1", testcases.TestCase{Fn: noop})
	testcases.Register("selection-test-p2", testcases.TestCase{Priority: testcases.P2, Fn: noop})
}

var selectionTestAll = []string{"selection-test-p0", "selection-test-p1", "selection-test-p2"}

func TestEffectiveTestCasesExplicitListBypassesProfileAndSuite(t *testing.T) {
	explicit := []string{"selection-test-p2", "selection-test-p0"}
	opts := &TestOptions{Profile: BaselineSuiteProfile, BaselineSuite: "not-a-suite", TestCases: explicit}

	got, source, err := EffectiveTestCases(BaselineSuiteProfile, selectionTestAll, opts)
	if err != nil {
		t.Fatalf("explicit -tests must not consult the baseline suite: %v", err)
	}
	if source != SelectionExplicit {
		t.Fatalf("source = %q, want %q", source, SelectionExplicit)
	}
	if !reflect.DeepEqual(got, explicit) {
		t.Fatalf("effective = %v, want the explicit list %v", got, explicit)
	}
	got[0] = "mutated"
	if explicit[0] == "mutated" {
		t.Fatal("effective selection aliases the caller's -tests slice")
	}
}

func TestEffectiveTestCasesBaselineProfileScopesFollowPriority(t *testing.T) {
	cases := []struct {
		suite string
		want  []string
	}{
		{suite: "p0", want: []string{"selection-test-p0"}},
		{suite: DefaultBaselineSuite, want: []string{"selection-test-p0", "selection-test-p1"}},
		{suite: "", want: []string{"selection-test-p0", "selection-test-p1"}},
		{suite: "full", want: selectionTestAll},
	}

	for _, tc := range cases {
		opts := &TestOptions{Profile: BaselineSuiteProfile, BaselineSuite: tc.suite}
		got, source, err := EffectiveTestCases(BaselineSuiteProfile, selectionTestAll, opts)
		if err != nil {
			t.Fatalf("suite %q: %v", tc.suite, err)
		}
		if source != SelectionBaselineSuite {
			t.Fatalf("suite %q: source = %q, want %q", tc.suite, source, SelectionBaselineSuite)
		}
		if !reflect.DeepEqual(got, tc.want) {
			t.Fatalf("suite %q: effective = %v, want %v", tc.suite, got, tc.want)
		}
	}
}

func TestEffectiveTestCasesRejectsUnknownSuite(t *testing.T) {
	for _, profile := range []string{BaselineSuiteProfile, "dashboard"} {
		opts := &TestOptions{Profile: profile, BaselineSuite: "stnadard"}
		if _, _, err := EffectiveTestCases(profile, selectionTestAll, opts); err == nil {
			t.Fatalf("profile %q accepted unknown suite", profile)
		}
	}
}

func TestEffectiveTestCasesOtherProfilesFilterByScope(t *testing.T) {
	cases := []struct {
		suite string
		want  []string
	}{
		{suite: "p0", want: []string{"selection-test-p0"}},
		{suite: DefaultBaselineSuite, want: []string{"selection-test-p0", "selection-test-p1"}},
		{suite: "", want: []string{"selection-test-p0", "selection-test-p1"}},
		{suite: "full", want: selectionTestAll},
	}

	for _, tc := range cases {
		opts := &TestOptions{Profile: "dashboard", BaselineSuite: tc.suite}
		got, source, err := EffectiveTestCases("dashboard", selectionTestAll, opts)
		if err != nil {
			t.Fatalf("suite %q: %v", tc.suite, err)
		}
		if source != SelectionProfile {
			t.Fatalf("suite %q: source = %q, want %q", tc.suite, source, SelectionProfile)
		}
		if !reflect.DeepEqual(got, tc.want) {
			t.Fatalf("suite %q: effective = %v, want %v", tc.suite, got, tc.want)
		}
	}
}
