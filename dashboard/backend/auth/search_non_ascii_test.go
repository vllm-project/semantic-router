package auth

import (
	"context"
	"path/filepath"
	"testing"
	"time"
)

// SQLite's built-in LOWER() folds ASCII letters only, while strings.ToLower
// folds the query over all Unicode. A query typed as the value is stored
// therefore missed whenever the value has a non-ASCII capital, and folding
// only ASCII would lose the strings.ToLower matches (JOSÉ -> José) the
// searches had before.

func TestUserListSearchFindsNonASCIITextAsStored(t *testing.T) {
	t.Parallel()

	store, err := NewStore(filepath.Join(t.TempDir(), "auth.db"))
	if err != nil {
		t.Fatalf("NewStore() error = %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })
	ctx := context.Background()

	if _, err := store.CreateUser(ctx, "emile@example.com", "Émile Zola", "hash", RoleRead, "active"); err != nil {
		t.Fatalf("CreateUser() error = %v", err)
	}
	if _, err := store.CreateUser(ctx, "other@example.com", "Someone Else", "hash", RoleRead, "active"); err != nil {
		t.Fatalf("CreateUser() error = %v", err)
	}
	if _, err := store.CreateUser(ctx, "jose@example.com", "José García", "hash", RoleRead, "active"); err != nil {
		t.Fatalf("CreateUser() error = %v", err)
	}

	for _, tc := range []struct{ query, email string }{
		{"Émile", "emile@example.com"},
		{"ÉMILE", "emile@example.com"},
		{"zola", "emile@example.com"},
		{"ZOLA", "emile@example.com"},
		// strings.ToLower folded É, so a fully upper-case query still has to
		// find the mixed-case stored value.
		{"JOSÉ", "jose@example.com"},
		{"josé", "jose@example.com"},
	} {
		users, listErr := store.ListUsers(ctx, UserListOptions{Query: tc.query, Limit: 20})
		if listErr != nil {
			t.Fatalf("ListUsers(%q) error = %v", tc.query, listErr)
		}
		if len(users) != 1 || users[0].Email != tc.email {
			t.Fatalf("ListUsers(%q) = %#v, want %s", tc.query, users, tc.email)
		}
		total, countErr := store.CountFilteredUsers(ctx, UserListOptions{Query: tc.query})
		if countErr != nil || total != 1 {
			t.Fatalf("CountFilteredUsers(%q) = %d, %v; want 1", tc.query, total, countErr)
		}
	}
}

func TestAuditLogSearchFindsNonASCIITextAsStored(t *testing.T) {
	t.Parallel()

	store, err := NewStore(filepath.Join(t.TempDir(), "auth.db"))
	if err != nil {
		t.Fatalf("NewStore() error = %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })
	ctx := context.Background()

	if err := store.AddAuditLog(ctx, AuditLog{
		UserID: "user-a", Action: "recipe.update", Resource: "recipe/Überblick",
		Method: "PUT", Path: "/api/recipes/Überblick", StatusCode: 200, CreatedAt: 1_704_067_200,
	}); err != nil {
		t.Fatalf("AddAuditLog() error = %v", err)
	}
	if err := store.AddAuditLog(ctx, AuditLog{
		UserID: "user-b", Action: "recipe.update", Resource: "recipe/José",
		Method: "PUT", Path: "/api/recipes/José", StatusCode: 200, CreatedAt: 1_704_067_300,
	}); err != nil {
		t.Fatalf("AddAuditLog() error = %v", err)
	}

	logs, total, queryErr := store.QueryAuditLogs(ctx, AuditLogListOptions{Query: "Überblick", Limit: 20})
	if queryErr != nil {
		t.Fatalf("QueryAuditLogs() error = %v", queryErr)
	}
	if total != 1 || len(logs) != 1 || logs[0].Resource != "recipe/Überblick" {
		t.Fatalf("QueryAuditLogs(Überblick) = %#v, total %d; want recipe/Überblick", logs, total)
	}
	logs, total, queryErr = store.QueryAuditLogs(ctx, AuditLogListOptions{Query: "ÜBERBLICK", Limit: 20})
	if queryErr != nil || total != 1 || len(logs) != 1 {
		t.Fatalf("QueryAuditLogs(ÜBERBLICK) = %#v, total %d, %v; want 1", logs, total, queryErr)
	}
	logs, total, queryErr = store.QueryAuditLogs(ctx, AuditLogListOptions{Query: "JOSÉ", Limit: 20})
	if queryErr != nil || total != 1 || len(logs) != 1 || logs[0].Resource != "recipe/José" {
		t.Fatalf("QueryAuditLogs(JOSÉ) = %#v, total %d, %v; want recipe/José", logs, total, queryErr)
	}
}

func TestListSignupsSearchFindsNonASCIITextAsStored(t *testing.T) {
	t.Parallel()

	store, err := NewStore(filepath.Join(t.TempDir(), "auth.db"))
	if err != nil {
		t.Fatalf("NewStore() error = %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })
	ctx := context.Background()

	user, err := store.CreateUser(ctx, "signup@example.com", "Émile Zola", "hash", RoleRead, "active")
	if err != nil {
		t.Fatalf("CreateUser() error = %v", err)
	}
	if _, execErr := store.db.ExecContext(ctx,
		`INSERT INTO dashboard_signups(user_id, network_hash, created_at) VALUES(?,?,?)`,
		user.ID, "network-hash", time.Now().Unix()); execErr != nil {
		t.Fatalf("insert signup: %v", execErr)
	}
	jose, err := store.CreateUser(ctx, "jose.signup@example.com", "José García", "hash", RoleRead, "active")
	if err != nil {
		t.Fatalf("CreateUser() error = %v", err)
	}
	if _, execErr := store.db.ExecContext(ctx,
		`INSERT INTO dashboard_signups(user_id, network_hash, created_at) VALUES(?,?,?)`,
		jose.ID, "network-hash-jose", time.Now().Unix()); execErr != nil {
		t.Fatalf("insert signup: %v", execErr)
	}

	for _, tc := range []struct{ search, email string }{
		{"Émile", "signup@example.com"},
		{"ÉMILE", "signup@example.com"},
		{"zola", "signup@example.com"},
		{"JOSÉ", "jose.signup@example.com"},
		{"josé", "jose.signup@example.com"},
	} {
		list, listErr := store.ListSignups(ctx, tc.search, 1, 10)
		if listErr != nil {
			t.Fatalf("ListSignups(%q) error = %v", tc.search, listErr)
		}
		if list.Total != 1 || len(list.Signups) != 1 || list.Signups[0].Email != tc.email {
			t.Fatalf("ListSignups(%q) = %#v, want %s", tc.search, list, tc.email)
		}
	}
}
