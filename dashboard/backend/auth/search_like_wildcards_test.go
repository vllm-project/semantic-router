package auth

import (
	"context"
	"path/filepath"
	"testing"
	"time"
)

// Issue #9442: '_' and '%' in the search text must match literally in the
// admin user list and the sign-up list, as they already do in the audit log.
func TestUserListSearchTreatsLikeWildcardsLiterally(t *testing.T) {
	t.Parallel()

	store, err := NewStore(filepath.Join(t.TempDir(), "auth.db"))
	if err != nil {
		t.Fatalf("NewStore() error = %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })
	ctx := context.Background()

	for _, email := range []string{"first_last@example.com", "firstxlast@example.com", "firstlast@example.com", "100%@example.com"} {
		if _, createErr := store.CreateUser(ctx, email, "User", "hash", RoleRead, "active"); createErr != nil {
			t.Fatalf("CreateUser(%q) error = %v", email, createErr)
		}
	}

	cases := []struct {
		query string
		want  []string
	}{
		{query: "first_last", want: []string{"first_last@example.com"}},
		{query: "%", want: []string{"100%@example.com"}},
	}
	for _, tc := range cases {
		options := UserListOptions{Query: tc.query, Sort: "email", Order: "asc", Limit: 50}
		users, listErr := store.ListUsers(ctx, options)
		if listErr != nil {
			t.Fatalf("ListUsers(%q) error = %v", tc.query, listErr)
		}
		got := make([]string, 0, len(users))
		for _, u := range users {
			got = append(got, u.Email)
		}
		if len(got) != len(tc.want) || (len(got) > 0 && got[0] != tc.want[0]) {
			t.Errorf("ListUsers(%q) = %v, want %v", tc.query, got, tc.want)
		}
		total, countErr := store.CountFilteredUsers(ctx, options)
		if countErr != nil || total != len(tc.want) {
			t.Errorf("CountFilteredUsers(%q) = %d, %v; want %d", tc.query, total, countErr, len(tc.want))
		}
	}
}

func TestSignupSearchTreatsLikeWildcardsLiterally(t *testing.T) {
	t.Parallel()

	store, err := NewStore(filepath.Join(t.TempDir(), "auth.db"))
	if err != nil {
		t.Fatalf("NewStore() error = %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })
	ctx := context.Background()

	for _, email := range []string{"first_last@example.com", "firstxlast@example.com", "firstlast@example.com"} {
		if _, createErr := store.CreateSignupUser(ctx, email, "User", "hash", "net", time.Now(), AuditOrigin{}); createErr != nil {
			t.Fatalf("CreateSignupUser(%q) error = %v", email, createErr)
		}
	}

	list, err := store.ListSignups(ctx, "first_last", 1, 50)
	if err != nil {
		t.Fatalf("ListSignups() error = %v", err)
	}
	if list.Total != 1 || len(list.Signups) != 1 || list.Signups[0].Email != "first_last@example.com" {
		got := make([]string, 0, len(list.Signups))
		for _, s := range list.Signups {
			got = append(got, s.Email)
		}
		t.Fatalf("ListSignups(first_last) = %v (total %d), want [first_last@example.com]", got, list.Total)
	}
}
