package testcases

import (
	"context"
	"fmt"
	"net/http"
	"time"

	"k8s.io/client-go/kubernetes"

	"github.com/vllm-project/semantic-router/e2e/pkg/fixtures"
	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

func init() {
	pkgtestcases.Register("response-api-owned-by-user", pkgtestcases.TestCase{
		Description: "A stored response belongs to the authenticated user that stored it: another user's continuation, retrieval, input items and delete answer as an unknown id",
		Tags:        []string{"response-api", "security"},
		Fn:          testResponseAPIOwnedByUser,
	})
}

func testResponseAPIOwnedByUser(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	session, err := fixtures.OpenServiceSession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer session.Close()

	// The client sets the user id header the way an authenticator in front of
	// the Router does; this profile's gateway passes it through.
	base := fixtures.NewResponseAPIClient(session, 30*time.Second)
	alice := base.WithHeaders(map[string]string{"x-authz-user-id": "e2e-owner-alice"})
	bob := base.WithHeaders(map[string]string{"x-authz-user-id": "e2e-owner-bob"})
	model := "openai/gpt-oss-20b"
	storeTrue := true

	created, _, err := alice.Create(ctx, fixtures.ResponseAPIRequest{
		Model: model, Input: "owned by alice", Store: &storeTrue,
		Metadata: map[string]string{"test": "response-api-owned-by-user"},
	})
	if err != nil {
		return fmt.Errorf("alice's create failed: %w", err)
	}
	if created.ID == "" {
		return fmt.Errorf("alice's create returned no id")
	}

	for name, other := range map[string]*fixtures.ResponseAPIClient{"bob": bob, "no user": base} {
		checks := []struct {
			path string
			call func() (*fixtures.HTTPResponse, error)
		}{
			{"GET", func() (*fixtures.HTTPResponse, error) { return other.GetRaw(ctx, created.ID) }},
			{"GET input_items", func() (*fixtures.HTTPResponse, error) { return other.InputItemsRaw(ctx, created.ID) }},
			{"DELETE", func() (*fixtures.HTTPResponse, error) { return other.DeleteRaw(ctx, created.ID) }},
			{"previous_response_id", func() (*fixtures.HTTPResponse, error) {
				return other.CreateRaw(ctx, fixtures.ResponseAPIRequest{Model: model, Input: "continue", PreviousResponseID: created.ID})
			}},
		}
		for _, check := range checks {
			raw, callErr := check.call()
			if callErr != nil {
				return fmt.Errorf("%s as %s: %w", check.path, name, callErr)
			}
			if raw.StatusCode != http.StatusNotFound {
				return fmt.Errorf("%s as %s returned %d, want 404: %s", check.path, name, raw.StatusCode, raw.Body)
			}
		}
	}

	if _, _, getErr := alice.Get(ctx, created.ID); getErr != nil {
		return fmt.Errorf("alice's own GET failed after the other callers' attempts: %w", getErr)
	}
	next, _, err := alice.Create(ctx, fixtures.ResponseAPIRequest{Model: model, Input: "continue", PreviousResponseID: created.ID, Store: &storeTrue})
	if err != nil {
		return fmt.Errorf("alice's own continuation failed: %w", err)
	}
	for _, id := range []string{next.ID, created.ID} {
		if _, _, deleteErr := alice.Delete(ctx, id); deleteErr != nil {
			return fmt.Errorf("alice's delete of %s failed: %w", id, deleteErr)
		}
	}
	if opts.Verbose {
		fmt.Println("[Test] response-api-owned-by-user: other callers got 404 on every path; the owner kept access")
	}
	return nil
}
