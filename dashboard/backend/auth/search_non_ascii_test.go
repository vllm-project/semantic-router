package auth

import (
	"context"
	"path/filepath"
	"testing"
	"time"
)

// The auth store's SQLite driver exposes strings.ToLower as unicode_lower();
// SQLite's built-in LOWER() folds ASCII A-Z only. These tests cover a query
// typed in lowercase against a stored non-ASCII capital, and the mixed-case
// queries (JOSÉ -> José) the searches have to keep matching.

func TestAuthStoreUnicodeLowerSQLFunction(t *testing.T) {
	t.Parallel()

	store, err := NewStore(filepath.Join(t.TempDir(), "auth.db"))
	if err != nil {
		t.Fatalf("NewStore() error = %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })

	var got string
	if err := store.db.QueryRow(`SELECT unicode_lower('ÉMILE Zola')`).Scan(&got); err != nil {
		t.Fatalf("unicode_lower() error = %v", err)
	}
	if got != "émile zola" {
		t.Fatalf("unicode_lower('ÉMILE Zola') = %q, want émile zola", got)
	}
}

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
		{"émile", "emile@example.com"},
		{"émile zola", "emile@example.com"},
		{"garcía", "jose@example.com"},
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
	for _, query := range []string{"überblick", "josé"} {
		logs, total, queryErr = store.QueryAuditLogs(ctx, AuditLogListOptions{Query: query, Limit: 20})
		if queryErr != nil || total != 1 || len(logs) != 1 {
			t.Fatalf("QueryAuditLogs(%q) = %#v, total %d, %v; want 1", query, logs, total, queryErr)
		}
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
		{"émile", "signup@example.com"},
		{"garcía", "jose.signup@example.com"},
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

// user_audit_logs lets user_id, method, path, ip, user_agent and extra_json
// be NULL. unicode_lower() rejects a NULL argument ("argument must be BLOB or
// TEXT"), so the nullable columns are COALESCEd to ” like user_id; otherwise
// a query that reaches one of them before its match fails the whole search.
func TestAuditLogSearchHandlesNullableColumns(t *testing.T) {
	t.Parallel()

	store, err := NewStore(filepath.Join(t.TempDir(), "auth.db"))
	if err != nil {
		t.Fatalf("NewStore() error = %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })
	ctx := context.Background()

	if _, err := store.db.ExecContext(ctx,
		`INSERT INTO user_audit_logs(action, resource, path, created_at) VALUES(?,?,?,?)`,
		"recipe.update", "recipe/x", "/api/recipes/Überblick", 1); err != nil {
		t.Fatalf("insert audit log: %v", err)
	}
	if _, err := store.db.ExecContext(ctx,
		`INSERT INTO user_audit_logs(action, resource, ip, user_agent, extra_json, created_at) VALUES(?,?,?,?,?,?)`,
		"recipe.update", "recipe/y", "10.9.8.7", "Console Agent", `{"note":"élan"}`, 2); err != nil {
		t.Fatalf("insert audit log: %v", err)
	}

	for _, query := range []string{"api", "überblick", "10.9.8.7", "console agent", "élan"} {
		logs, total, queryErr := store.QueryAuditLogs(ctx, AuditLogListOptions{Query: query, Limit: 20})
		if queryErr != nil {
			t.Fatalf("QueryAuditLogs(%q) error = %v", query, queryErr)
		}
		if total != 1 || len(logs) != 1 {
			t.Fatalf("QueryAuditLogs(%q) = %#v, total %d; want 1", query, logs, total)
		}
	}
}
