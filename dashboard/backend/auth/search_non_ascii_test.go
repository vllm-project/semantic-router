package auth

import (
	"context"
	"path/filepath"
	"testing"
	"time"
)

// SQLite's built-in LOWER() folds ASCII letters only, while strings.ToLower
// folded the query over all Unicode. A query typed as the value is stored
// therefore missed whenever the value has a non-ASCII capital.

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

	for _, query := range []string{"Émile", "ÉMILE", "zola", "ZOLA"} {
		users, listErr := store.ListUsers(ctx, UserListOptions{Query: query, Limit: 20})
		if listErr != nil {
			t.Fatalf("ListUsers(%q) error = %v", query, listErr)
		}
		if len(users) != 1 || users[0].Email != "emile@example.com" {
			t.Fatalf("ListUsers(%q) = %#v, want Émile Zola", query, users)
		}
		total, countErr := store.CountFilteredUsers(ctx, UserListOptions{Query: query})
		if countErr != nil || total != 1 {
			t.Fatalf("CountFilteredUsers(%q) = %d, %v; want 1", query, total, countErr)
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
	if _, err := store.db.ExecContext(ctx,
		`INSERT INTO dashboard_signups(user_id, network_hash, created_at) VALUES(?,?,?)`,
		user.ID, "network-hash", time.Now().Unix()); err != nil {
		t.Fatalf("insert signup: %v", err)
	}

	for _, search := range []string{"Émile", "ÉMILE", "zola"} {
		list, listErr := store.ListSignups(ctx, search, 1, 10)
		if listErr != nil {
			t.Fatalf("ListSignups(%q) error = %v", search, listErr)
		}
		if list.Total != 1 || len(list.Signups) != 1 || list.Signups[0].Email != "signup@example.com" {
			t.Fatalf("ListSignups(%q) = %#v, want the Émile Zola sign-up", search, list)
		}
	}
}
