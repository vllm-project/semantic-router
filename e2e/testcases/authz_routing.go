package testcases

import (
	"context"
	"fmt"
	"strings"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes"

	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

const (
	// targetAuthzDecision is the admin decision of the authz-rbac profile
	// (see e2e/profiles/authz-rbac/values.yaml).
	targetAuthzDecision = "admin_unrestricted"

	// The authz-rbac profile signs one token per test identity at setup and
	// stores them here (see e2e/profiles/authz-rbac/identity.go), so a run
	// that skips setup reads the tokens the deployed gateway accepts.
	authzTokenSecretNamespace = "default"
	authzTokenSecretName      = "authz-rbac-test-tokens" // #nosec G101 -- the Secret's name, not a credential

	authzTokenPlaceholderPrefix = "{{token:"
)

func init() {
	pkgtestcases.Register("authz-routing", pkgtestcases.TestCase{
		Description: "Test that validated JWT identities route to their authz role decisions",
		Tags:        []string{"authz-rbac", "routing", "authz"},
		Fn:          testAuthzRouting,
	})
}

func testAuthzRouting(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	secret, err := client.CoreV1().Secrets(authzTokenSecretNamespace).Get(ctx, authzTokenSecretName, metav1.GetOptions{})
	if err != nil {
		return fmt.Errorf("read test tokens from %s/%s (written by authz-rbac setup): %w",
			authzTokenSecretNamespace, authzTokenSecretName, err)
	}
	cases, err := loadSignalRoutingCases("e2e/testcases/testdata/authz_routing_cases.json")
	if err != nil {
		return fmt.Errorf("failed to load test cases: %w", err)
	}
	cases, err = resolveAuthzTokens(cases, secret.Data)
	if err != nil {
		return err
	}

	return runSignalRoutingTest(ctx, client, opts, signalRoutingConfig{
		SignalType:     "authz",
		TargetDecision: targetAuthzDecision,
		ResultsTitle:   "AUTHZ ROUTING TEST RESULTS",
		LogLabel:       "Authz",
		Cases:          cases,
		RequireTrace:   true,
	})
}

// resolveAuthzTokens replaces each {{token:<identity>}} in a case's headers
// with that identity's token, and fails on an identity the Secret lacks.
func resolveAuthzTokens(cases []SignalRoutingCase, tokens map[string][]byte) ([]SignalRoutingCase, error) {
	resolved := make([]SignalRoutingCase, len(cases))
	for i, testCase := range cases {
		headers := make(map[string]string, len(testCase.Headers))
		for name, value := range testCase.Headers {
			for key, token := range tokens {
				value = strings.ReplaceAll(value, authzTokenPlaceholderPrefix+key+"}}", string(token))
			}
			if strings.Contains(value, authzTokenPlaceholderPrefix) {
				return nil, fmt.Errorf("case %q header %s names a token %s/%s lacks: %s",
					testCase.Name, name, authzTokenSecretNamespace, authzTokenSecretName, value)
			}
			headers[name] = value
		}
		testCase.Headers = headers
		resolved[i] = testCase
	}
	return resolved, nil
}
