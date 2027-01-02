package framework

import "github.com/vllm-project/semantic-router/e2e/pkg/testcases"

// BaselineSuiteProfile is the canonical baseline E2E profile tracked by the
// effective-selection audit.
const BaselineSuiteProfile = "envoy-ai-gateway"

// BaselineSuiteEnv is the environment variable CI uses to dispatch the
// case scope into the e2e binary (tools/ci/run_e2e_batch.py sets it from
// the suite tools/ci/ci_plan.py plans per record; cmd/e2e reads it as the
// flag default).
const BaselineSuiteEnv = "E2E_BASELINE_SUITE"

// DefaultBaselineSuite is the scope the runner uses when neither the flag
// nor BaselineSuiteEnv names one.
const DefaultBaselineSuite = "standard"

// SelectionSource names the layer that decided the effective testcase
// selection for one runner invocation.
type SelectionSource string

const (
	// SelectionExplicit: the caller passed -tests, which bypasses both the
	// profile selection and the scope filter.
	SelectionExplicit SelectionSource = "explicit-tests"

	// SelectionBaselineSuite: the profile is BaselineSuiteProfile and its
	// selection was filtered by opts.BaselineSuite via testcases.InScope.
	SelectionBaselineSuite SelectionSource = "baseline-suite"

	// SelectionProfile: a non-baseline profile whose GetTestCases selection
	// was filtered by opts.BaselineSuite via testcases.InScope.
	SelectionProfile SelectionSource = "profile"
)

// EffectiveTestCases resolves the testcase names the runner executes for
// profileName, given the profile's runtime GetTestCases selection and the
// run options. It is the single production selection path: selectTestCases
// calls it, and the verification package derives its audit view of effective
// selection from the same function so no second selector can drift from what
// CI actually runs.
//
// The returned slice is always a fresh copy; the returned SelectionSource
// records which layer decided the result. When opts.TestCases is non-empty,
// it bypasses profile selection and scope filtering. Otherwise, profile
// testcases are resolved against the testcase registry and filtered by
// opts.BaselineSuite via testcases.InScope.
func EffectiveTestCases(profileName string, profileSelection []string, opts *TestOptions) ([]string, SelectionSource, error) {
	if len(opts.TestCases) > 0 {
		return append([]string(nil), opts.TestCases...), SelectionExplicit, nil
	}
	cases, err := testcases.ListByNames(profileSelection...)
	if err != nil {
		return nil, "", err
	}
	cases, err = casesInScope(cases, opts.BaselineSuite)
	if err != nil {
		return nil, "", err
	}
	names := make([]string, 0, len(cases))
	for _, tc := range cases {
		names = append(names, tc.Name)
	}
	if profileName == BaselineSuiteProfile {
		return names, SelectionBaselineSuite, nil
	}
	return names, SelectionProfile, nil
}
