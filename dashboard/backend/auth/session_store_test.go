package auth

import (
	"context"
	"database/sql"
	"errors"
	"path/filepath"
	"testing"
	"time"
)

func TestSessionStoreLifecycle(t *testing.T) {
	t.Parallel()

	svc := newTestAuthService(t)
	user := newTestUser(t, svc, "session-store@example.com", RoleRead, "active")
	now := time.Now().Unix()
	sessionID := "session-1"

	if err := svc.store.CreateSession(context.Background(), sessionID, user.ID, now, now+60); err != nil {
		t.Fatalf("CreateSession() error = %v", err)
	}

	active, err := svc.store.SessionActive(context.Background(), sessionID, user.ID, now)
	if err != nil {
		t.Fatalf("SessionActive() error = %v", err)
	}
	if !active {
		t.Fatalf("session should be active before expiry")
	}

	active, err = svc.store.SessionActive(context.Background(), sessionID, user.ID, now+61)
	if err != nil {
		t.Fatalf("SessionActive() after expiry error = %v", err)
	}
	if active {
		t.Fatalf("session should be inactive after expiry")
	}

	if revokeErr := svc.store.RevokeSession(context.Background(), sessionID); revokeErr != nil {
		t.Fatalf("RevokeSession() error = %v", revokeErr)
	}
	active, err = svc.store.SessionActive(context.Background(), sessionID, user.ID, now)
	if err != nil {
		t.Fatalf("SessionActive() after revoke error = %v", err)
	}
	if active {
		t.Fatalf("session should be inactive after revoke")
	}
}

func TestSessionStoreMissingSessionIsInactive(t *testing.T) {
	t.Parallel()

	svc := newTestAuthService(t)
	user := newTestUser(t, svc, "missing-session@example.com", RoleRead, "active")

	active, err := svc.store.SessionActive(context.Background(), "missing-session", user.ID, time.Now().Unix())
	if err != nil {
		t.Fatalf("SessionActive() error = %v", err)
	}
	if active {
		t.Fatalf("missing session should be inactive")
	}
}

func TestPruneInactiveSessionsKeepsRecentInactiveRecords(t *testing.T) {
	t.Parallel()

	svc := newTestAuthService(t)
	user := newTestUser(t, svc, "prune-session@example.com", RoleRead, "active")
	now := time.Now()
	oldCutoff := now.Add(-inactiveAuthSessionRetention - time.Hour).Unix()
	recentCutoff := now.Add(-inactiveAuthSessionRetention + time.Hour).Unix()
	activeExpiry := now.Add(time.Hour).Unix()

	sessions := []struct {
		id         string
		expiresAt  int64
		revokedAt  *int64
		wantActive bool
	}{
		{id: "old-expired", expiresAt: oldCutoff, wantActive: false},
		{id: "recent-expired", expiresAt: recentCutoff, wantActive: false},
		{id: "active", expiresAt: activeExpiry, wantActive: true},
		{id: "old-revoked", expiresAt: activeExpiry, revokedAt: int64Ptr(oldCutoff), wantActive: false},
		{id: "recent-revoked", expiresAt: activeExpiry, revokedAt: int64Ptr(recentCutoff), wantActive: false},
	}

	for _, session := range sessions {
		if err := svc.store.CreateSession(context.Background(), session.id, user.ID, now.Unix(), session.expiresAt); err != nil {
			t.Fatalf("CreateSession(%q) error = %v", session.id, err)
		}
		if session.revokedAt != nil {
			if _, err := svc.store.db.ExecContext(context.Background(), `UPDATE auth_sessions SET revoked_at = ? WHERE id = ?`, *session.revokedAt, session.id); err != nil {
				t.Fatalf("mark revoked %q: %v", session.id, err)
			}
		}
	}

	if err := svc.store.PruneInactiveSessions(context.Background(), now); err != nil {
		t.Fatalf("PruneInactiveSessions() error = %v", err)
	}

	for _, session := range sessions {
		active, err := svc.store.SessionActive(context.Background(), session.id, user.ID, now.Unix())
		if err != nil {
			t.Fatalf("SessionActive(%q) error = %v", session.id, err)
		}
		if active != session.wantActive {
			t.Fatalf("SessionActive(%q) = %v, want %v", session.id, active, session.wantActive)
		}
	}

	for _, sessionID := range []string{"old-expired", "old-revoked"} {
		if sessionExists(t, svc.store, sessionID) {
			t.Fatalf("session %q should be pruned", sessionID)
		}
	}
	for _, sessionID := range []string{"recent-expired", "recent-revoked", "active"} {
		if !sessionExists(t, svc.store, sessionID) {
			t.Fatalf("session %q should be retained", sessionID)
		}
	}
}

func TestNewStorePrunesInactiveSessionsOnOpen(t *testing.T) {
	t.Parallel()

	dbPath := t.TempDir() + "/auth.db"
	initialStore, err := NewStore(dbPath)
	if err != nil {
		t.Fatalf("NewStore() error = %v", err)
	}
	svc := NewService(initialStore, "test-secret", 1)
	user := newTestUser(t, svc, "startup-prune@example.com", RoleRead, "active")
	oldCutoff := time.Now().Add(-inactiveAuthSessionRetention - time.Hour)
	if err := svc.store.CreateSession(context.Background(), "old-expired", user.ID, oldCutoff.Add(-time.Hour).Unix(), oldCutoff.Unix()); err != nil {
		t.Fatalf("CreateSession() error = %v", err)
	}
	if err := initialStore.Close(); err != nil {
		t.Fatalf("Close() error = %v", err)
	}

	store := mustNewStore(t, dbPath)
	t.Cleanup(func() {
		_ = store.Close()
	})
	if sessionExists(t, store, "old-expired") {
		t.Fatalf("old inactive session should be pruned when store opens")
	}
}

func mustNewStore(t *testing.T, dbPath string) *Store {
	t.Helper()
	store, err := NewStore(dbPath)
	if err != nil {
		t.Fatalf("NewStore() error = %v", err)
	}
	t.Cleanup(func() {
		_ = store.Close()
	})
	return store
}

func sessionExists(t *testing.T, store *Store, sessionID string) bool {
	t.Helper()
	var count int
	if err := store.db.QueryRowContext(context.Background(), `SELECT COUNT(*) FROM auth_sessions WHERE id = ?`, sessionID).Scan(&count); err != nil {
		t.Fatalf("count session %q: %v", sessionID, err)
	}
	return count > 0
}

func int64Ptr(value int64) *int64 {
	return &value
}

func sessionRevokedAt(t *testing.T, store *Store, sessionID string) sql.NullInt64 {
	t.Helper()
	var revokedAt sql.NullInt64
	if err := store.db.QueryRowContext(context.Background(), `SELECT revoked_at FROM auth_sessions WHERE id = ?`, sessionID).Scan(&revokedAt); err != nil {
		t.Fatalf("query revoked_at for session %q: %v", sessionID, err)
	}
	return revokedAt
}

func TestDisableUserRevokesOnlyTargetActiveSessions(t *testing.T) {
	t.Parallel()

	svc := newTestAuthService(t)
	ctx := context.Background()
	target := newTestUser(t, svc, "disable-target@example.com", RoleRead, "active")
	bystander := newTestUser(t, svc, "disable-bystander@example.com", RoleRead, "active")
	now := time.Now().Unix()
	expiry := now + 3600
	priorRevokedAt := now - 120

	for _, session := range []struct {
		id        string
		userID    string
		expiresAt int64
	}{
		{id: "target-session-1", userID: target.ID, expiresAt: expiry},
		{id: "target-session-2", userID: target.ID, expiresAt: expiry},
		{id: "target-expired-unrevoked", userID: target.ID, expiresAt: now - 60},
		{id: "target-prior-revoked", userID: target.ID, expiresAt: expiry},
		{id: "bystander-session", userID: bystander.ID, expiresAt: expiry},
	} {
		if err := svc.store.CreateSession(ctx, session.id, session.userID, now-120, session.expiresAt); err != nil {
			t.Fatalf("CreateSession(%q) error = %v", session.id, err)
		}
	}
	if _, err := svc.store.db.ExecContext(ctx, `UPDATE auth_sessions SET revoked_at = ? WHERE id = ?`, priorRevokedAt, "target-prior-revoked"); err != nil {
		t.Fatalf("seed prior revoked_at: %v", err)
	}

	// Role-only and active-status updates must not revoke sessions.
	if _, err := svc.store.UpdateUserRoleOrStatus(ctx, bystander.ID, RoleWrite, ""); err != nil {
		t.Fatalf("role-only UpdateUserRoleOrStatus() error = %v", err)
	}
	if _, err := svc.store.UpdateUserRoleOrStatus(ctx, bystander.ID, RoleRead, "active"); err != nil {
		t.Fatalf("active-status UpdateUserRoleOrStatus() error = %v", err)
	}
	active, err := svc.store.SessionActive(ctx, "bystander-session", bystander.ID, now)
	if err != nil || !active {
		t.Fatalf("bystander session after non-disable updates = (%v, %v), want (true, nil)", active, err)
	}

	// Disabling target revokes every unrevoked session for target only.
	if _, disableErr := svc.store.UpdateUserRoleOrStatus(ctx, target.ID, "", "inactive"); disableErr != nil {
		t.Fatalf("disable UpdateUserRoleOrStatus() error = %v", disableErr)
	}
	// Repeating the disable is idempotent and preserves existing revoked_at values.
	if _, repeatErr := svc.store.UpdateUserRoleOrStatus(ctx, target.ID, "", "inactive"); repeatErr != nil {
		t.Fatalf("repeat disable UpdateUserRoleOrStatus() error = %v", repeatErr)
	}

	for _, sessionID := range []string{"target-session-1", "target-session-2", "target-expired-unrevoked"} {
		sessionIsActive, activeErr := svc.store.SessionActive(ctx, sessionID, target.ID, now)
		if activeErr != nil {
			t.Fatalf("SessionActive(%q) error = %v", sessionID, activeErr)
		}
		if sessionIsActive {
			t.Fatalf("session %q should be revoked after disabling user", sessionID)
		}
		if got := sessionRevokedAt(t, svc.store, sessionID); !got.Valid {
			t.Fatalf("session %q revoked_at should be set", sessionID)
		}
	}

	prior := sessionRevokedAt(t, svc.store, "target-prior-revoked")
	if !prior.Valid || prior.Int64 != priorRevokedAt {
		t.Fatalf("prior revoked_at = %+v, want %d", prior, priorRevokedAt)
	}

	bystanderActive, err := svc.store.SessionActive(ctx, "bystander-session", bystander.ID, now)
	if err != nil || !bystanderActive {
		t.Fatalf("bystander session after target disable = (%v, %v), want (true, nil)", bystanderActive, err)
	}

	// Re-enabling target must not resurrect revoked sessions.
	if _, enableErr := svc.store.UpdateUserRoleOrStatus(ctx, target.ID, "", "active"); enableErr != nil {
		t.Fatalf("re-enable UpdateUserRoleOrStatus() error = %v", enableErr)
	}
	for _, sessionID := range []string{"target-session-1", "target-session-2"} {
		sessionIsActive, activeErr := svc.store.SessionActive(ctx, sessionID, target.ID, now)
		if activeErr != nil {
			t.Fatalf("SessionActive(%q) after re-enable error = %v", sessionID, activeErr)
		}
		if sessionIsActive {
			t.Fatalf("session %q should remain revoked after re-enabling user", sessionID)
		}
	}
}

func TestDisableUserRollsBackStatusWhenSessionRevocationFails(t *testing.T) {
	t.Parallel()

	svc := newTestAuthService(t)
	ctx := context.Background()
	target := newTestUser(t, svc, "rollback-target@example.com", RoleRead, "active")
	now := time.Now().Unix()
	if err := svc.store.CreateSession(ctx, "rollback-session", target.ID, now, now+3600); err != nil {
		t.Fatalf("CreateSession() error = %v", err)
	}
	if _, err := svc.store.db.ExecContext(ctx, `
		CREATE TRIGGER fail_session_revoke BEFORE UPDATE ON auth_sessions
		BEGIN
			SELECT RAISE(ABORT, 'session revoke failed');
		END;`); err != nil {
		t.Fatalf("create trigger: %v", err)
	}

	if _, err := svc.store.UpdateUserRoleOrStatus(ctx, target.ID, "", "inactive"); err == nil {
		t.Fatal("UpdateUserRoleOrStatus() succeeded despite auth_sessions update failure")
	}

	stored, err := svc.store.GetUserByID(ctx, target.ID)
	if err != nil {
		t.Fatalf("GetUserByID() error = %v", err)
	}
	if stored.Status != "active" {
		t.Fatalf("user status = %q after failed session revocation, want active", stored.Status)
	}
	active, err := svc.store.SessionActive(ctx, "rollback-session", target.ID, now)
	if err != nil || !active {
		t.Fatalf("session after rollback = (%v, %v), want (true, nil)", active, err)
	}
}

func TestDisableUserWithRevokedAdminActorLeavesTargetSessionsActive(t *testing.T) {
	t.Parallel()

	svc := newTestAuthService(t)
	ctx := context.Background()
	admin := newTestUser(t, svc, "revoked-admin@example.com", RoleAdmin, "active")
	target := newTestUser(t, svc, "protected-target@example.com", RoleRead, "active")
	adminToken, err := svc.issueToken(admin)
	if err != nil {
		t.Fatalf("issueToken(admin) error = %v", err)
	}
	adminClaims, err := svc.ParseToken(adminToken)
	if err != nil {
		t.Fatalf("ParseToken(admin) error = %v", err)
	}
	now := time.Now().Unix()
	if createErr := svc.store.CreateSession(ctx, "protected-session", target.ID, now, now+3600); createErr != nil {
		t.Fatalf("CreateSession() error = %v", createErr)
	}
	if revokeErr := svc.store.RevokeSession(ctx, adminClaims.ID); revokeErr != nil {
		t.Fatalf("RevokeSession(admin) error = %v", revokeErr)
	}

	actor := AuthContext{UserID: admin.ID, SessionID: adminClaims.ID}
	if _, disableErr := svc.store.UpdateUserRoleOrStatusAuthorized(ctx, actor, target.ID, "", "inactive", AuditOrigin{}); !errors.Is(disableErr, errAdminSessionInvalid) {
		t.Fatalf("UpdateUserRoleOrStatusAuthorized() error = %v, want %v", disableErr, errAdminSessionInvalid)
	}

	stored, err := svc.store.GetUserByID(ctx, target.ID)
	if err != nil || stored.Status != "active" {
		t.Fatalf("target user = (%+v, %v), want active", stored, err)
	}
	active, err := svc.store.SessionActive(ctx, "protected-session", target.ID, now)
	if err != nil || !active {
		t.Fatalf("target session = (%v, %v), want (true, nil)", active, err)
	}
}

func TestCreateSessionRejectsInactiveUserAndRevokedSessionReuse(t *testing.T) {
	t.Parallel()

	svc := newTestAuthService(t)
	ctx := context.Background()
	user := newTestUser(t, svc, "create-session-guard@example.com", RoleRead, "active")
	now := time.Now().Unix()

	// Reusing an already-revoked session ID must fail instead of clearing revoked_at.
	if err := svc.store.CreateSession(ctx, "reused-session", user.ID, now, now+3600); err != nil {
		t.Fatalf("CreateSession() error = %v", err)
	}
	if err := svc.store.RevokeSession(ctx, "reused-session"); err != nil {
		t.Fatalf("RevokeSession() error = %v", err)
	}
	if err := svc.store.CreateSession(ctx, "reused-session", user.ID, now, now+7200); err == nil {
		t.Fatal("CreateSession() succeeded for an already-revoked session ID")
	}
	active, err := svc.store.SessionActive(ctx, "reused-session", user.ID, now)
	if err != nil || active {
		t.Fatalf("SessionActive(reused-session) = (%v, %v), want (false, nil)", active, err)
	}

	// Disabling the user prevents new sessions from being inserted.
	if _, disableErr := svc.store.UpdateUserRoleOrStatus(ctx, user.ID, "", "inactive"); disableErr != nil {
		t.Fatalf("disable user error = %v", disableErr)
	}
	if createErr := svc.store.CreateSession(ctx, "inactive-session", user.ID, now, now+3600); !errors.Is(createErr, ErrUserNotActive) {
		t.Fatalf("CreateSession() for inactive user = %v, want %v", createErr, ErrUserNotActive)
	}
	if sessionExists(t, svc.store, "inactive-session") {
		t.Fatal("inactive user session row should not exist")
	}
}

func TestIssueTokenFailsWhenUserDisabledBeforeSessionCreate(t *testing.T) {
	t.Parallel()

	path := filepath.Join(t.TempDir(), "auth.db")
	store := mustNewStore(t, path)
	disabler := mustNewStore(t, path)
	svc := NewService(store, "concurrent-disable-secret", 1)
	ctx := context.Background()
	target := newTestUser(t, svc, "race-target@example.com", RoleRead, "active")

	// Occupy store's single SQLite connection so issueTokenForContext blocks at
	// CreateSession after the caller has already observed target as active.
	hold, err := store.db.BeginTx(ctx, nil)
	if err != nil {
		t.Fatalf("BeginTx() error = %v", err)
	}
	defer func() { _ = hold.Rollback() }()

	waitBefore := store.db.Stats().WaitCount
	type issueResult struct {
		token string
		err   error
	}
	done := make(chan issueResult, 1)
	go func() {
		tok, issueErr := svc.issueTokenForContext(ctx, target)
		done <- issueResult{token: tok, err: issueErr}
	}()

	deadline := time.Now().Add(5 * time.Second)
	for store.db.Stats().WaitCount == waitBefore && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	if store.db.Stats().WaitCount == waitBefore {
		t.Fatal("issueTokenForContext did not wait for the held connection")
	}

	// Commit the disable on a second connection before releasing the hold.
	if _, disableErr := disabler.UpdateUserRoleOrStatus(ctx, target.ID, "", "inactive"); disableErr != nil {
		t.Fatalf("disable on second connection error = %v", disableErr)
	}
	if rollbackErr := hold.Rollback(); rollbackErr != nil {
		t.Fatalf("hold.Rollback() error = %v", rollbackErr)
	}

	select {
	case res := <-done:
		if !errors.Is(res.err, ErrUserNotActive) || res.token != "" {
			t.Fatalf("issueTokenForContext() = (%q, %v), want (\"\", %v)", res.token, res.err, ErrUserNotActive)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("issueTokenForContext did not finish")
	}

	// Re-enabling the user must leave zero sessions from the aborted login.
	if _, enableErr := store.UpdateUserRoleOrStatus(ctx, target.ID, "", "active"); enableErr != nil {
		t.Fatalf("re-enable error = %v", enableErr)
	}
	var sessionCount int
	if scanErr := store.db.QueryRowContext(ctx, `SELECT COUNT(*) FROM auth_sessions WHERE user_id = ?`, target.ID).Scan(&sessionCount); scanErr != nil {
		t.Fatalf("count auth_sessions: %v", scanErr)
	}
	if sessionCount != 0 {
		t.Fatalf("auth_sessions count = %d after aborted concurrent login, want 0", sessionCount)
	}
}
