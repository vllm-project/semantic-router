package verification

// Gate E below extends the derived execution contract with the scope
// selection layer #3501 left outside the audit: the runner filters each
// profile's GetTestCases selection by priority scope (dispatched from CI via
// E2E_BASELINE_SUITE and -baseline-suite). Registration side effects for the
// live gates come from the blank imports in gates_test.go. The synthetic pin
// tests at the bottom exercise the pure drift diagnosis against fixed inputs,
// so each scenario stays pinned regardless of live registry state.

import (
	"reflect"
	"testing"

	"github.com/vllm-project/semantic-router/e2e/pkg/framework"
	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
	"github.com/vllm-project/semantic-router/e2e/pkg/testmatrix"
)

func deriveEffectiveSelectionForTest(t *testing.T) (Inventory, EffectiveSelection) {
	t.Helper()
	inventory := buildInventoryForTest(t)
	selection, err := DeriveEffectiveSelection(inventory)
	if err != nil {
		t.Fatalf("deriving effective selection: %v", err)
	}
	return inventory, selection
}

func profileSelectionForTest(t *testing.T, selection EffectiveSelection, profile string) ProfileSelection {
	t.Helper()
	for _, entry := range selection.Profiles {
		if entry.Profile == profile {
			return entry
		}
	}
	t.Fatalf("profile %q has no derived effective selection", profile)
	return ProfileSelection{}
}

// Gate E: the baseline profile's scope layer matches its runtime GetTestCases
// contract and narrows it only by recorded case priorities.
//
// Every GetTestCases case must execute under at least one accepted scope (no
// declared-but-never-run coverage), every per-scope omission must be explained
// by the testcase's registered priority under testcases.InScope, no scope may
// execute a case the profile does not select, and the full scope must execute
// the complete profile selection.
func TestGateEBaselineSuiteLayerMatchesProfileContract(t *testing.T) {
	inventory, selection := deriveEffectiveSelectionForTest(t)

	registered := false
	var selected []string
	for _, profile := range inventory.Profiles {
		if profile.Name == selection.BaselineProfile {
			registered = true
			selected = profile.TestCases
		}
	}
	if !registered {
		t.Fatalf("framework.BaselineSuiteProfile names %q, which has no runtime registration; the suite layer narrows nothing", selection.BaselineProfile)
	}

	entry := profileSelectionForTest(t, selection, selection.BaselineProfile)
	effectiveBySuite := make(map[string][]string, len(entry.Suites))
	for _, suite := range entry.Suites {
		if suite.Source != string(framework.SelectionBaselineSuite) {
			t.Errorf("baseline profile %q suite %q resolved via %q, want %q", selection.BaselineProfile, suite.Suite, suite.Source, framework.SelectionBaselineSuite)
		}
		effectiveBySuite[suite.Suite] = suite.TestCases
	}

	recorded := RecordedSuiteExclusions(selected, selection.Suites)
	drift := DiagnoseSuiteDrift(selected, effectiveBySuite, recorded)
	for _, name := range drift.OmittedFromAllSuites {
		t.Errorf("profile %q selects testcase %q but no scope executes it; fix the selector or drop it from the profile selection", selection.BaselineProfile, name)
	}
	for _, finding := range drift.UnrecordedExclusions {
		t.Errorf("scope %q omits testcase %q that profile %q selects, and testcases.InScope does not explain why", finding.Suite, finding.Name, selection.BaselineProfile)
	}
	for _, finding := range drift.Phantom {
		t.Errorf("scope %q executes testcase %q which profile %q does not select at runtime; fix the selector or the profile selection", finding.Suite, finding.Name, selection.BaselineProfile)
	}
	for _, finding := range drift.StaleExclusions {
		t.Errorf("scope %q recorded exclusion %q is not selected by profile %q", finding.Suite, finding.Name, selection.BaselineProfile)
	}
}

// Gate E: every non-baseline profile's scope layer also matches its runtime
// GetTestCases contract, narrows only by case priority, and executes its full
// selection under the full scope.
func TestGateEAllProfilesScopeLayerMatchesContract(t *testing.T) {
	inventory, selection := deriveEffectiveSelectionForTest(t)
	for _, profile := range inventory.Profiles {
		if profile.Name == selection.BaselineProfile {
			continue
		}
		entry := profileSelectionForTest(t, selection, profile.Name)
		effectiveBySuite := make(map[string][]string, len(entry.Suites))
		for _, suite := range entry.Suites {
			if suite.Source != string(framework.SelectionProfile) {
				t.Errorf("profile %q suite %q resolved via %q, want %q", profile.Name, suite.Suite, suite.Source, framework.SelectionProfile)
			}
			effectiveBySuite[suite.Suite] = suite.TestCases
		}
		recorded := RecordedSuiteExclusions(profile.TestCases, selection.Suites)
		drift := DiagnoseSuiteDrift(profile.TestCases, effectiveBySuite, recorded)
		for _, name := range drift.OmittedFromAllSuites {
			t.Errorf("profile %q selects testcase %q but no scope executes it", profile.Name, name)
		}
		for _, finding := range drift.UnrecordedExclusions {
			t.Errorf("profile %q scope %q omits testcase %q without a priority-scope reason", profile.Name, finding.Suite, finding.Name)
		}
		for _, finding := range drift.Phantom {
			t.Errorf("profile %q scope %q executes testcase %q not in GetTestCases", profile.Name, finding.Suite, finding.Name)
		}
		if !reflect.DeepEqual(effectiveBySuite["full"], profile.TestCases) {
			t.Errorf("profile %q full scope = %v, want full GetTestCases %v", profile.Name, effectiveBySuite["full"], profile.TestCases)
		}
	}
}

// Gate E: the CI planner-to-runner dispatch path must agree with the runtime
// scope contract. Every suite tools/ci/ci_plan.py plans must be one
// testcases.InScope resolves, tools/ci/run_e2e_batch.py must hand bin/e2e
// that exact suite through both framework.BaselineSuiteEnv and
// BaselineSuiteFlag (falling back to framework.DefaultBaselineSuite when a
// record carries none), every accepted scope in testmatrix.BaselineSuites
// must be dispatched by some CI plan for the baseline profile, and every
// dispatched (profile, scope) pair must select at least one testcase.
func TestGateECIWorkflowDispatchesValidBaselineSuite(t *testing.T) {
	_, selection := deriveEffectiveSelectionForTest(t)
	dispatches, err := LoadCISuiteDispatch(repoRootForTest(t))
	if err != nil {
		t.Fatal(err)
	}

	effectiveLookup := make(map[string]map[string][]string, len(selection.Profiles))
	for _, profile := range selection.Profiles {
		bySuite := make(map[string][]string, len(profile.Suites))
		for _, suite := range profile.Suites {
			bySuite[suite.Suite] = suite.TestCases
		}
		effectiveLookup[profile.Profile] = bySuite
	}

	baselineSuites := make(map[string]bool)
	for _, d := range dispatches {
		want := d.PlannedSuite
		if d.Plan == "runner-fallback" {
			want = framework.DefaultBaselineSuite
		} else {
			if _, err := pkgtestcases.InScope(pkgtestcases.TestCase{}, d.PlannedSuite); err != nil || d.PlannedSuite == "" {
				t.Errorf("%s plan dispatches suite %q for profile %q, which testcases.InScope does not accept by name: %v", d.Plan, d.PlannedSuite, d.Profile, err)
			}
			if d.Profile == framework.BaselineSuiteProfile {
				baselineSuites[d.PlannedSuite] = true
			}
			if bySuite, ok := effectiveLookup[d.Profile]; ok {
				if len(bySuite[d.PlannedSuite]) == 0 {
					t.Errorf("%s plan dispatches suite %q for profile %q, which selects zero testcases and would fail before cluster setup", d.Plan, d.PlannedSuite, d.Profile)
				}
			}
		}
		if d.Plan == "standard" && d.PlannedSuite != framework.DefaultBaselineSuite {
			t.Errorf("standard plan dispatches suite %q for profile %q, but the runner default is %q; CI and local runs would execute different baseline scopes by default", d.PlannedSuite, d.Profile, framework.DefaultBaselineSuite)
		}
		if d.EnvSuite != want {
			t.Errorf("%s plan, profile %q: batch runner sets %s=%q, want %q", d.Plan, d.Profile, framework.BaselineSuiteEnv, d.EnvSuite, want)
		}
		if !reflect.DeepEqual(d.FlagSuites, []string{want}) {
			t.Errorf("%s plan, profile %q: batch runner passes %s%v, want exactly one %s%s", d.Plan, d.Profile, BaselineSuiteFlag, d.FlagSuites, BaselineSuiteFlag, want)
		}
	}

	for _, suite := range testmatrix.BaselineSuites {
		if !baselineSuites[suite] {
			t.Errorf("no CI plan dispatches suite %q for profile %q; the cases only that suite executes never run in CI", suite, framework.BaselineSuiteProfile)
		}
	}
}

// Synthetic pins for the pure drift diagnosis. Each scenario uses fixed
// inputs so it is caught even when the live contract is clean.

func TestSuiteDriftPinsOmittedFromAllSuites(t *testing.T) {
	selected := []string{"a", "b", "never-run"}
	effective := map[string][]string{
		"standard": {"a", "b"},
		"full":     {"a", "b"},
	}
	drift := DiagnoseSuiteDrift(selected, effective, nil)
	if !reflect.DeepEqual(drift.OmittedFromAllSuites, []string{"never-run"}) {
		t.Fatalf("OmittedFromAllSuites = %v, want [never-run]", drift.OmittedFromAllSuites)
	}
	// The same case is also an unrecorded exclusion under each suite: the
	// two findings describe one defect from two angles and both must fire.
	want := []SuiteFinding{{Suite: "full", Name: "never-run"}, {Suite: "standard", Name: "never-run"}}
	if !reflect.DeepEqual(drift.UnrecordedExclusions, want) {
		t.Fatalf("UnrecordedExclusions = %v, want %v", drift.UnrecordedExclusions, want)
	}
}

func TestSuiteDriftPinsRecordedPriorityExclusion(t *testing.T) {
	selected := []string{"p0-case", "p1-case", "p2-case"}
	effective := map[string][]string{
		"p0":       {"p0-case"},
		"standard": {"p0-case", "p1-case"},
		"full":     {"p0-case", "p1-case", "p2-case"},
	}
	recorded := map[string][]string{
		"p0":       {"p1-case", "p2-case"},
		"standard": {"p2-case"},
	}
	drift := DiagnoseSuiteDrift(selected, effective, recorded)
	if len(drift.OmittedFromAllSuites)+len(drift.UnrecordedExclusions)+len(drift.Phantom)+len(drift.StaleExclusions) != 0 {
		t.Fatalf("priority-scoped omissions are legitimate, got %+v", drift)
	}
}

func TestSuiteDriftPinsUnrecordedExclusion(t *testing.T) {
	selected := []string{"a", "quietly-dropped"}
	effective := map[string][]string{
		"standard": {"a"},
		"full":     {"a", "quietly-dropped"},
	}
	drift := DiagnoseSuiteDrift(selected, effective, nil)
	want := []SuiteFinding{{Suite: "standard", Name: "quietly-dropped"}}
	if !reflect.DeepEqual(drift.UnrecordedExclusions, want) {
		t.Fatalf("UnrecordedExclusions = %v, want %v", drift.UnrecordedExclusions, want)
	}
	if len(drift.OmittedFromAllSuites) != 0 {
		t.Fatalf("a case the full suite runs is not omitted from all suites, got %v", drift.OmittedFromAllSuites)
	}
}

func TestSuiteDriftPinsPhantom(t *testing.T) {
	selected := []string{"a"}
	effective := map[string][]string{
		"standard": {"a", "ghost"},
		"full":     {"a"},
	}
	drift := DiagnoseSuiteDrift(selected, effective, nil)
	want := []SuiteFinding{{Suite: "standard", Name: "ghost"}}
	if !reflect.DeepEqual(drift.Phantom, want) {
		t.Fatalf("Phantom = %v, want %v", drift.Phantom, want)
	}
}

func TestSuiteDriftPinsStaleExclusion(t *testing.T) {
	selected := []string{"a"}
	effective := map[string][]string{
		"standard": {"a"},
		"full":     {"a"},
	}
	recorded := map[string][]string{
		"standard": {"retired-case"},
	}
	drift := DiagnoseSuiteDrift(selected, effective, recorded)
	want := []SuiteFinding{{Suite: "standard", Name: "retired-case"}}
	if !reflect.DeepEqual(drift.StaleExclusions, want) {
		t.Fatalf("StaleExclusions = %v, want %v", drift.StaleExclusions, want)
	}
}

func TestSuiteDriftCleanContract(t *testing.T) {
	selected := []string{"a", "b", "p2-case"}
	effective := map[string][]string{
		"standard": {"a", "b"},
		"full":     {"a", "b", "p2-case"},
	}
	recorded := map[string][]string{
		"standard": {"p2-case"},
	}
	drift := DiagnoseSuiteDrift(selected, effective, recorded)
	want := SuiteDrift{
		OmittedFromAllSuites: []string{},
		UnrecordedExclusions: []SuiteFinding{},
		Phantom:              []SuiteFinding{},
		StaleExclusions:      []SuiteFinding{},
	}
	if !reflect.DeepEqual(drift, want) {
		t.Fatalf("clean contract reported drift: %+v", drift)
	}
}
