package auth

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

const resetTestPassword = "Rotated-Password-2482"

type passwordResetFixture struct {
	svc         *Service
	handler     http.Handler
	admin       *User
	adminToken  string
	target      *User
	targetToken string
}

func newPasswordResetFixture(t *testing.T, svc *Service) *passwordResetFixture {
	t.Helper()
	f := &passwordResetFixture{svc: svc}
	f.admin = newTestUser(t, svc, "reset-admin@example.test", RoleAdmin, defaultUserStatusActive)
	f.target = newTestUser(t, svc, "reset-target@example.test", RoleRead, defaultUserStatusActive)
	f.adminToken = issueTestToken(t, svc, f.admin)
	f.targetToken = issueTestToken(t, svc, f.target)
	f.handler = adminRoutesHandler(svc)
	return f
}

func adminRoutesHandler(svc *Service) http.Handler {
	mux := http.NewServeMux()
	RegisterAdminRoutes(mux, svc)
	return AuthenticateRequest(svc)(mux)
}

func issueTestToken(t *testing.T, svc *Service, user *User) string {
	t.Helper()
	token, err := svc.issueToken(user)
	if err != nil {
		t.Fatalf("issueToken() error = %v", err)
	}
	return token
}

func passwordResetRequest(token, targetID, password, key string) *http.Request {
	body := fmt.Sprintf(`{"userId":%q,"password":%q}`, targetID, password)
	req := httptest.NewRequest(http.MethodPost, "/api/admin/users/password", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer "+token)
	req.Header.Set("Content-Type", "application/json")
	if key != "" {
		req.Header.Set("Idempotency-Key", key)
	}
	return req
}

func (f *passwordResetFixture) reset(t *testing.T, targetID, password, key string) *httptest.ResponseRecorder {
	t.Helper()
	rec := httptest.NewRecorder()
	f.handler.ServeHTTP(rec, passwordResetRequest(f.adminToken, targetID, password, key))
	return rec
}

func wantResetResponse(t *testing.T, rec *httptest.ResponseRecorder, replayed bool) {
	t.Helper()
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %q", rec.Code, rec.Body.String())
	}
	var body map[string]bool
	if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if !body["ok"] || body["replayed"] != replayed {
		t.Fatalf("response = %v, want ok and replayed=%v", body, replayed)
	}
}

func storedPasswordHash(t *testing.T, store *Store, userID string) string {
	t.Helper()
	var hash string
	if err := store.db.QueryRow(`SELECT password_hash FROM users WHERE id = ?`, userID).Scan(&hash); err != nil {
		t.Fatalf("read password hash: %v", err)
	}
	return hash
}

func tableRowCount(t *testing.T, store *Store, table string) int {
	t.Helper()
	var n int
	if err := store.db.QueryRow(`SELECT COUNT(*) FROM ` + table).Scan(&n); err != nil {
		t.Fatalf("count %s: %v", table, err)
	}
	return n
}

func tokenActive(t *testing.T, svc *Service, token string) bool {
	t.Helper()
	claims, err := svc.ParseToken(token)
	if err != nil {
		t.Fatalf("ParseToken() error = %v", err)
	}
	_, _, err = svc.ResolveSessionUser(context.Background(), claims)
	return err == nil
}

// wantResetRolledBack checks that none of the three effects of a reset is
// visible: the hash, the session revocation and the audit and request rows.
func wantResetRolledBack(t *testing.T, f *passwordResetFixture, originalHash string) {
	t.Helper()
	if got := storedPasswordHash(t, f.svc.store, f.target.ID); got != originalHash {
		t.Fatal("password hash changed although the reset failed")
	}
	if !tokenActive(t, f.svc, f.targetToken) {
		t.Fatal("target session was revoked although the reset failed")
	}
	if n := tableRowCount(t, f.svc.store, "user_audit_logs"); n != 0 {
		t.Fatalf("audit rows = %d, want 0", n)
	}
	if n := tableRowCount(t, f.svc.store, "credential_lifecycle_requests"); n != 0 {
		t.Fatalf("credential request rows = %d, want 0", n)
	}
}

func TestPasswordResetCommitsHashRevocationAndAuditTogether(t *testing.T) {
	t.Parallel()
	f := newPasswordResetFixture(t, newTestAuthService(t))

	rec := f.reset(t, f.target.ID, resetTestPassword, "commit-key-1")
	wantResetResponse(t, rec, false)

	hash := storedPasswordHash(t, f.svc.store, f.target.ID)
	if !f.svc.VerifyPassword(hash, resetTestPassword) {
		t.Fatal("stored hash does not verify the new password")
	}
	if tokenActive(t, f.svc, f.targetToken) {
		t.Fatal("pre-reset target session still authenticates")
	}
	if !tokenActive(t, f.svc, f.adminToken) {
		t.Fatal("resetting another user revoked the actor's session")
	}

	var actorID, action, extra string
	var status int
	if err := f.svc.store.db.QueryRow(`SELECT user_id, action, status_code, extra_json FROM user_audit_logs`).
		Scan(&actorID, &action, &status, &extra); err != nil {
		t.Fatalf("read audit row: %v", err)
	}
	var event credentialAuditEvent
	if err := json.Unmarshal([]byte(extra), &event); err != nil {
		t.Fatalf("decode audit event: %v", err)
	}
	want := credentialAuditEvent{
		Event: CredentialActionAdminPasswordReset, TargetUserID: f.target.ID, Outcome: "success",
		CorrelationKey: "commit-key-1", RevokedSessions: 1,
	}
	if actorID != f.admin.ID || action != passwordResetAuditAction || status != http.StatusOK || event != want {
		t.Fatalf("audit row = %s %s %d %+v, want actor %s and %+v", actorID, action, status, event, f.admin.ID, want)
	}
	if n := tableRowCount(t, f.svc.store, "user_audit_logs"); n != 1 {
		t.Fatalf("audit rows = %d, want 1", n)
	}

	var reqActor, reqTarget, reqAction string
	var resultStatus int
	if err := f.svc.store.db.QueryRow(`SELECT actor_id, target_id, action, result_status FROM credential_lifecycle_requests WHERE idem_key = ?`,
		"commit-key-1").Scan(&reqActor, &reqTarget, &reqAction, &resultStatus); err != nil {
		t.Fatalf("read request row: %v", err)
	}
	if reqActor != f.admin.ID || reqTarget != f.target.ID || reqAction != string(CredentialActionAdminPasswordReset) || resultStatus != http.StatusOK {
		t.Fatalf("request row = %s %s %s %d", reqActor, reqTarget, reqAction, resultStatus)
	}
}

func TestPasswordResetStoresNoCredentialMaterial(t *testing.T) {
	t.Parallel()
	f := newPasswordResetFixture(t, newTestAuthService(t))
	oldHash := storedPasswordHash(t, f.svc.store, f.target.ID)

	wantResetResponse(t, f.reset(t, f.target.ID, resetTestPassword, "secret-scan-key"), false)
	newHash := storedPasswordHash(t, f.svc.store, f.target.ID)

	for _, query := range []string{
		`SELECT COALESCE(user_id,'')||'|'||action||'|'||resource||'|'||COALESCE(method,'')||'|'||COALESCE(path,'')||'|'||
			COALESCE(ip,'')||'|'||COALESCE(user_agent,'')||'|'||COALESCE(extra_json,'') FROM user_audit_logs`,
		`SELECT idem_key||'|'||actor_id||'|'||target_id||'|'||action||'|'||result_status||'|'||created_at
			FROM credential_lifecycle_requests`,
	} {
		var row string
		if err := f.svc.store.db.QueryRow(query).Scan(&row); err != nil {
			t.Fatalf("read row: %v", err)
		}
		for name, secret := range map[string]string{
			"password": resetTestPassword, "new hash": newHash, "old hash": oldHash,
			"actor token": f.adminToken, "target token": f.targetToken,
		} {
			if strings.Contains(row, secret) {
				t.Fatalf("stored row contains the %s: %s", name, row)
			}
		}
	}
}

func TestPasswordResetSelfResetRevokesActorSessions(t *testing.T) {
	t.Parallel()
	f := newPasswordResetFixture(t, newTestAuthService(t))
	otherAdminSession := issueTestToken(t, f.svc, f.admin)

	wantResetResponse(t, f.reset(t, f.admin.ID, resetTestPassword, "self-key"), false)
	if tokenActive(t, f.svc, f.adminToken) || tokenActive(t, f.svc, otherAdminSession) {
		t.Fatal("self-reset left an actor session active")
	}

	// The retry carries the revoked session, so it must sign in again.
	if rec := f.reset(t, f.admin.ID, resetTestPassword, "self-key"); rec.Code != http.StatusUnauthorized {
		t.Fatalf("retry after self-reset status = %d, want 401", rec.Code)
	}
}

func TestPasswordResetRejectsMissingOrInvalidIdempotencyKey(t *testing.T) {
	t.Parallel()
	f := newPasswordResetFixture(t, newTestAuthService(t))
	originalHash := storedPasswordHash(t, f.svc.store, f.target.ID)

	for name, key := range map[string]string{
		"missing":   "",
		"blank":     "   ",
		"oversized": strings.Repeat("k", maxIdempotencyKeyLength+1),
		"control":   "key\x01",
		"non-ascii": "ключ",
	} {
		if rec := f.reset(t, f.target.ID, resetTestPassword, key); rec.Code != http.StatusBadRequest {
			t.Fatalf("%s key: status = %d, want 400", name, rec.Code)
		}
	}
	wantResetRolledBack(t, f, originalHash)

	wantResetResponse(t, f.reset(t, f.target.ID, resetTestPassword, strings.Repeat("k", maxIdempotencyKeyLength)), false)
}

func TestPasswordResetUnknownTargetIsNotFound(t *testing.T) {
	t.Parallel()
	f := newPasswordResetFixture(t, newTestAuthService(t))
	if rec := f.reset(t, "missing-user", resetTestPassword, "missing-target-key"); rec.Code != http.StatusNotFound {
		t.Fatalf("status = %d, want 404", rec.Code)
	}
	if n := tableRowCount(t, f.svc.store, "credential_lifecycle_requests"); n != 0 {
		t.Fatalf("credential request rows = %d, want 0", n)
	}
}

func TestPasswordResetRollsBackWhenAuditInsertFails(t *testing.T) {
	f := newPasswordResetFixture(t, newTestAuthService(t))
	originalHash := storedPasswordHash(t, f.svc.store, f.target.ID)
	if _, err := f.svc.store.db.Exec(`CREATE TRIGGER fail_reset_audit BEFORE INSERT ON user_audit_logs
		BEGIN SELECT RAISE(ABORT, 'injected audit failure'); END;`); err != nil {
		t.Fatal(err)
	}
	before := credentialTerminalFailureCount(CredentialActionAdminPasswordReset, credentialFailureStore)

	if rec := f.reset(t, f.target.ID, resetTestPassword, "audit-fail-key"); rec.Code != http.StatusInternalServerError {
		t.Fatalf("status = %d, want 500", rec.Code)
	}
	wantResetRolledBack(t, f, originalHash)
	if got := credentialTerminalFailureCount(CredentialActionAdminPasswordReset, credentialFailureStore); got != before+1 {
		t.Fatalf("store failure count = %d, want %d", got, before+1)
	}
}

func TestPasswordResetRollsBackWhenDiskIsFull(t *testing.T) {
	f := newPasswordResetFixture(t, newTestAuthService(t))
	originalHash := storedPasswordHash(t, f.svc.store, f.target.ID)
	// The last write of the reset grows the file past max_page_count, so every
	// earlier write in the transaction must roll back with it.
	if _, err := f.svc.store.db.Exec(`CREATE TABLE disk_filler(payload BLOB);
		CREATE TRIGGER fill_disk_on_request BEFORE INSERT ON credential_lifecycle_requests
		BEGIN INSERT INTO disk_filler(payload) VALUES (zeroblob(1048576)); END;`); err != nil {
		t.Fatal(err)
	}
	var pages int
	if err := f.svc.store.db.QueryRow(`PRAGMA page_count`).Scan(&pages); err != nil {
		t.Fatal(err)
	}
	if _, err := f.svc.store.db.Exec(fmt.Sprintf(`PRAGMA max_page_count = %d`, pages)); err != nil {
		t.Fatal(err)
	}
	before := credentialTerminalFailureCount(CredentialActionAdminPasswordReset, credentialFailureFull)

	if rec := f.reset(t, f.target.ID, resetTestPassword, "disk-full-key"); rec.Code != http.StatusInternalServerError {
		t.Fatalf("status = %d, want 500", rec.Code)
	}
	wantResetRolledBack(t, f, originalHash)
	if got := credentialTerminalFailureCount(CredentialActionAdminPasswordReset, credentialFailureFull); got != before+1 {
		t.Fatalf("full failure count = %d, want %d", got, before+1)
	}
}

func TestPasswordResetRollsBackWhenDatabaseIsLocked(t *testing.T) {
	path := filepath.Join(t.TempDir(), "auth.db")
	store, err := NewStore(path + "?_busy_timeout=50")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = store.Close() })
	f := newPasswordResetFixture(t, NewService(store, "test-secret", 1))
	originalHash := storedPasswordHash(t, store, f.target.ID)

	lockDB, err := sql.Open("sqlite3", path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = lockDB.Close() })
	lock, err := lockDB.Conn(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := lock.ExecContext(context.Background(), `BEGIN IMMEDIATE`); err != nil {
		t.Fatal(err)
	}
	before := credentialTerminalFailureCount(CredentialActionAdminPasswordReset, credentialFailureBusy)

	rec := f.reset(t, f.target.ID, resetTestPassword, "locked-key")
	if _, err := lock.ExecContext(context.Background(), `ROLLBACK`); err != nil {
		t.Fatal(err)
	}
	_ = lock.Close()
	if rec.Code != http.StatusInternalServerError {
		t.Fatalf("status = %d, want 500", rec.Code)
	}
	wantResetRolledBack(t, f, originalHash)
	if got := credentialTerminalFailureCount(CredentialActionAdminPasswordReset, credentialFailureBusy); got != before+1 {
		t.Fatalf("busy failure count = %d, want %d", got, before+1)
	}

	// The same key succeeds once the lock is gone: nothing was recorded.
	wantResetResponse(t, f.reset(t, f.target.ID, resetTestPassword, "locked-key"), false)
}

func TestPasswordResetCanceledContextReportsFailure(t *testing.T) {
	f := newPasswordResetFixture(t, newTestAuthService(t))
	originalHash := storedPasswordHash(t, f.svc.store, f.target.ID)
	before := credentialTerminalFailureCount(CredentialActionAdminPasswordReset, credentialFailureCanceled)

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	req := passwordResetRequest("", f.target.ID, resetTestPassword, "canceled-key")
	req = req.WithContext(WithAuthContext(ctx, AuthContext{
		UserID: f.admin.ID, Role: RoleAdmin, Perms: map[string]bool{PermUsersManage: true},
	}))
	rec := httptest.NewRecorder()
	adminUserPasswordHandler(f.svc)(rec, req)

	if rec.Code != http.StatusInternalServerError {
		t.Fatalf("status = %d, want 500", rec.Code)
	}
	wantResetRolledBack(t, f, originalHash)
	if got := credentialTerminalFailureCount(CredentialActionAdminPasswordReset, credentialFailureCanceled); got != before+1 {
		t.Fatalf("canceled failure count = %d, want %d", got, before+1)
	}
}

func TestPasswordResetReplaysIdenticalRetryAfterRestart(t *testing.T) {
	t.Parallel()
	path := filepath.Join(t.TempDir(), "auth.db")
	store, err := NewStore(path)
	if err != nil {
		t.Fatal(err)
	}
	f := newPasswordResetFixture(t, NewService(store, "test-secret", 1))

	wantResetResponse(t, f.reset(t, f.target.ID, resetTestPassword, "restart-key"), false)
	committedHash := storedPasswordHash(t, store, f.target.ID)
	if closeErr := store.Close(); closeErr != nil {
		t.Fatal(closeErr)
	}

	reopened, err := NewStore(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = reopened.Close() })
	f.svc = NewService(reopened, "test-secret", 1)
	f.handler = adminRoutesHandler(f.svc)

	wantResetResponse(t, f.reset(t, f.target.ID, resetTestPassword, "restart-key"), true)
	if storedPasswordHash(t, reopened, f.target.ID) != committedHash {
		t.Fatal("replay after restart rewrote the hash")
	}
	if n := tableRowCount(t, reopened, "user_audit_logs"); n != 1 {
		t.Fatalf("audit rows = %d, want 1", n)
	}
	if n := tableRowCount(t, reopened, "credential_lifecycle_requests"); n != 1 {
		t.Fatalf("credential request rows = %d, want 1", n)
	}
}

type failingResponseWriter struct{ header http.Header }

func (w *failingResponseWriter) Header() http.Header       { return w.header }
func (w *failingResponseWriter) WriteHeader(int)           {}
func (w *failingResponseWriter) Write([]byte) (int, error) { return 0, errors.New("client went away") }

func TestPasswordResetReplaysAfterResponseWriteFailure(t *testing.T) {
	f := newPasswordResetFixture(t, newTestAuthService(t))
	before := credentialTerminalFailureCount(CredentialActionAdminPasswordReset, credentialFailureResponseWrite)

	f.handler.ServeHTTP(&failingResponseWriter{header: http.Header{}},
		passwordResetRequest(f.adminToken, f.target.ID, resetTestPassword, "lost-response-key"))
	if got := credentialTerminalFailureCount(CredentialActionAdminPasswordReset, credentialFailureResponseWrite); got != before+1 {
		t.Fatalf("response write failure count = %d, want %d", got, before+1)
	}
	committedHash := storedPasswordHash(t, f.svc.store, f.target.ID)
	if !f.svc.VerifyPassword(committedHash, resetTestPassword) {
		t.Fatal("reset did not commit before the response failed")
	}

	wantResetResponse(t, f.reset(t, f.target.ID, resetTestPassword, "lost-response-key"), true)
	if storedPasswordHash(t, f.svc.store, f.target.ID) != committedHash {
		t.Fatal("replay rewrote the hash")
	}
	if n := tableRowCount(t, f.svc.store, "user_audit_logs"); n != 1 {
		t.Fatalf("audit rows = %d, want 1", n)
	}
}

func TestPasswordResetRejectsReusedKey(t *testing.T) {
	t.Parallel()
	for _, test := range []struct {
		name  string
		setup func(t *testing.T, f *passwordResetFixture)
		retry func(t *testing.T, f *passwordResetFixture) *httptest.ResponseRecorder
	}{
		{"different password", nil, func(t *testing.T, f *passwordResetFixture) *httptest.ResponseRecorder {
			return f.reset(t, f.target.ID, "Another-Password-2482", "reused-key")
		}},
		{"different target", nil, func(t *testing.T, f *passwordResetFixture) *httptest.ResponseRecorder {
			other := newTestUser(t, f.svc, "reset-other@example.test", RoleRead, defaultUserStatusActive)
			return f.reset(t, other.ID, resetTestPassword, "reused-key")
		}},
		{"different actor", nil, func(t *testing.T, f *passwordResetFixture) *httptest.ResponseRecorder {
			other := newTestUser(t, f.svc, "reset-admin-2@example.test", RoleAdmin, defaultUserStatusActive)
			rec := httptest.NewRecorder()
			f.handler.ServeHTTP(rec, passwordResetRequest(issueTestToken(t, f.svc, other), f.target.ID, resetTestPassword, "reused-key"))
			return rec
		}},
		{"password reset again by another admin", func(t *testing.T, f *passwordResetFixture) {
			other := newTestUser(t, f.svc, "reset-admin-3@example.test", RoleAdmin, defaultUserStatusActive)
			rec := httptest.NewRecorder()
			f.handler.ServeHTTP(rec, passwordResetRequest(issueTestToken(t, f.svc, other), f.target.ID, "Another-Password-2482", "other-admin-key"))
			wantResetResponse(t, rec, false)
		}, func(t *testing.T, f *passwordResetFixture) *httptest.ResponseRecorder {
			return f.reset(t, f.target.ID, resetTestPassword, "reused-key")
		}},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			f := newPasswordResetFixture(t, newTestAuthService(t))
			wantResetResponse(t, f.reset(t, f.target.ID, resetTestPassword, "reused-key"), false)
			if test.setup != nil {
				test.setup(t, f)
			}
			audits := tableRowCount(t, f.svc.store, "user_audit_logs")
			hash := storedPasswordHash(t, f.svc.store, f.target.ID)

			if rec := test.retry(t, f); rec.Code != http.StatusConflict {
				t.Fatalf("status = %d, want 409; body = %q", rec.Code, rec.Body.String())
			}
			if storedPasswordHash(t, f.svc.store, f.target.ID) != hash {
				t.Fatal("conflicting retry changed the hash")
			}
			if n := tableRowCount(t, f.svc.store, "user_audit_logs"); n != audits {
				t.Fatalf("audit rows = %d, want %d", n, audits)
			}
		})
	}
}

// The body read is paused after the middleware admitted the request, then the
// actor loses its authority. The reset must not commit.
func TestPasswordResetRejectsActorRevokedWhileBodyIsPaused(t *testing.T) {
	for _, test := range []struct {
		name   string
		revoke func(store *Store, admin *User, sessionID string) error
		want   int
	}{
		{"authorized control", func(*Store, *User, string) error { return nil }, http.StatusOK},
		{"session revoked", func(store *Store, _ *User, sessionID string) error {
			return store.RevokeSession(context.Background(), sessionID)
		}, http.StatusUnauthorized},
		{"actor disabled", func(store *Store, admin *User, _ string) error {
			_, err := store.UpdateUserRoleOrStatus(context.Background(), admin.ID, "", "inactive")
			return err
		}, http.StatusUnauthorized},
		{"actor demoted", func(store *Store, admin *User, _ string) error {
			_, err := store.UpdateUserRoleOrStatus(context.Background(), admin.ID, RoleRead, "")
			return err
		}, http.StatusForbidden},
	} {
		for _, stack := range []string{"auth middleware", "policy middleware"} {
			t.Run(test.name+"/"+stack, func(t *testing.T) {
				f := newPasswordResetFixture(t, newTestAuthService(t))
				if stack == "policy middleware" {
					mux := NewPolicyMux()
					RegisterAdminRoutes(mux, f.svc)
					mux.Seal()
					f.handler = AuthenticateRequest(f.svc, mux)(mux)
				}
				originalHash := storedPasswordHash(t, f.svc.store, f.target.ID)
				claims, err := f.svc.ParseToken(f.adminToken)
				if err != nil {
					t.Fatal(err)
				}

				req := passwordResetRequest(f.adminToken, f.target.ID, resetTestPassword, "paused-key")
				body := &pausedBody{
					entered: make(chan struct{}), release: make(chan struct{}),
					body: strings.NewReader(fmt.Sprintf(`{"userId":%q,"password":%q}`, f.target.ID, resetTestPassword)),
				}
				req.Body = body
				rec := httptest.NewRecorder()
				done := make(chan struct{})
				go func() {
					f.handler.ServeHTTP(rec, req)
					close(done)
				}()
				<-body.entered
				if err := test.revoke(f.svc.store, f.admin, claims.ID); err != nil {
					t.Fatal(err)
				}
				close(body.release)
				select {
				case <-done:
				case <-time.After(10 * time.Second):
					t.Fatal("reset did not finish")
				}

				if rec.Code != test.want {
					t.Fatalf("status = %d, want %d; body = %q", rec.Code, test.want, rec.Body.String())
				}
				if test.want == http.StatusOK {
					return
				}
				wantResetRolledBack(t, f, originalHash)
			})
		}
	}
}

func TestPasswordResetPrunesExpiredRequestsInBoundedBatches(t *testing.T) {
	t.Parallel()
	f := newPasswordResetFixture(t, newTestAuthService(t))
	now := time.Now()
	expired := now.Add(-credentialRequestRetention - time.Hour).Unix()
	recent := now.Add(-time.Hour).Unix()
	insert := func(key string, createdAt int64) {
		if _, err := f.svc.store.db.Exec(`INSERT INTO credential_lifecycle_requests
			(idem_key, actor_id, target_id, action, result_status, created_at) VALUES (?, ?, ?, ?, 200, ?)`,
			key, f.admin.ID, f.target.ID, string(CredentialActionAdminPasswordReset), createdAt); err != nil {
			t.Fatal(err)
		}
	}
	for i := 0; i < credentialRequestPruneBatch+50; i++ {
		insert(fmt.Sprintf("expired-%d", i), expired)
	}
	insert("recent", recent)
	countExpired := func() int {
		var n int
		if err := f.svc.store.db.QueryRow(`SELECT COUNT(*) FROM credential_lifecycle_requests WHERE created_at = ?`, expired).Scan(&n); err != nil {
			t.Fatal(err)
		}
		return n
	}

	wantResetResponse(t, f.reset(t, f.target.ID, resetTestPassword, "prune-key-1"), false)
	if n := countExpired(); n != 50 {
		t.Fatalf("expired rows after one reset = %d, want 50", n)
	}
	wantResetResponse(t, f.reset(t, f.target.ID, resetTestPassword, "prune-key-2"), false)
	if n := countExpired(); n != 0 {
		t.Fatalf("expired rows after two resets = %d, want 0", n)
	}
	// The recent row and the two new rows stay for the retry window.
	if n := tableRowCount(t, f.svc.store, "credential_lifecycle_requests"); n != 3 {
		t.Fatalf("credential request rows = %d, want 3", n)
	}
}

func TestPasswordResetReplaysAfterTargetActivity(t *testing.T) {
	t.Parallel()
	for name, activity := range map[string]func(t *testing.T, f *passwordResetFixture){
		"target signs in": func(t *testing.T, f *passwordResetFixture) {
			if _, _, err := f.svc.Login(context.Background(), f.target.Email, resetTestPassword); err != nil {
				t.Fatalf("Login() error = %v", err)
			}
		},
		"role and status re-sent": func(t *testing.T, f *passwordResetFixture) {
			if _, err := f.svc.store.UpdateUserRoleOrStatus(context.Background(), f.target.ID, RoleRead, defaultUserStatusActive); err != nil {
				t.Fatal(err)
			}
		},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			f := newPasswordResetFixture(t, newTestAuthService(t))
			wantResetResponse(t, f.reset(t, f.target.ID, resetTestPassword, "activity-key"), false)
			committedHash := storedPasswordHash(t, f.svc.store, f.target.ID)
			// Push updated_at past the commit second, as a later sign-in would.
			if _, err := f.svc.store.db.Exec(`UPDATE users SET updated_at = updated_at + 5 WHERE id = ?`, f.target.ID); err != nil {
				t.Fatal(err)
			}
			activity(t, f)

			wantResetResponse(t, f.reset(t, f.target.ID, resetTestPassword, "activity-key"), true)
			if storedPasswordHash(t, f.svc.store, f.target.ID) != committedHash {
				t.Fatal("replay rewrote the hash")
			}
			if n := tableRowCount(t, f.svc.store, "user_audit_logs"); n != 1 {
				t.Fatalf("audit rows = %d, want 1", n)
			}
		})
	}
}

func TestPasswordResetForgetsKeysPastRetention(t *testing.T) {
	t.Parallel()
	f := newPasswordResetFixture(t, newTestAuthService(t))
	originalHash := storedPasswordHash(t, f.svc.store, f.target.ID)
	expired := time.Now().Add(-credentialRequestRetention - time.Minute).Unix()
	// A row for another target: inside the window it would be a 409.
	if _, err := f.svc.store.db.Exec(`INSERT INTO credential_lifecycle_requests
		(idem_key, actor_id, target_id, action, result_status, created_at) VALUES (?, ?, ?, ?, 200, ?)`,
		"expired-key", f.admin.ID, "someone-else", string(CredentialActionAdminPasswordReset), expired); err != nil {
		t.Fatal(err)
	}

	wantResetResponse(t, f.reset(t, f.target.ID, resetTestPassword, "expired-key"), false)
	if storedPasswordHash(t, f.svc.store, f.target.ID) == originalHash {
		t.Fatal("a key past retention did not apply a new reset")
	}
	var targetID string
	if err := f.svc.store.db.QueryRow(`SELECT target_id FROM credential_lifecycle_requests WHERE idem_key = ?`,
		"expired-key").Scan(&targetID); err != nil || targetID != f.target.ID {
		t.Fatalf("request row target = %q, %v; want the new reset's target", targetID, err)
	}
}

// The guard runs before the key lookup, so an actor who lost authority after
// the first commit cannot obtain a replay with the same key.
func TestPasswordResetReplayRechecksActor(t *testing.T) {
	t.Parallel()
	for _, test := range []struct {
		name   string
		revoke func(store *Store, admin *User, sessionID string) error
		want   error
	}{
		{"session revoked", func(store *Store, _ *User, sessionID string) error {
			return store.RevokeSession(context.Background(), sessionID)
		}, errAdminSessionInvalid},
		{"actor disabled", func(store *Store, admin *User, _ string) error {
			_, err := store.UpdateUserRoleOrStatus(context.Background(), admin.ID, "", "inactive")
			return err
		}, errAdminSessionInvalid},
		{"actor demoted", func(store *Store, admin *User, _ string) error {
			_, err := store.UpdateUserRoleOrStatus(context.Background(), admin.ID, RoleRead, "")
			return err
		}, ErrPermissionDenied},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			f := newPasswordResetFixture(t, newTestAuthService(t))
			claims, err := f.svc.ParseToken(f.adminToken)
			if err != nil {
				t.Fatal(err)
			}
			actor := AuthContext{UserID: f.admin.ID, SessionID: claims.ID}
			ctx := context.Background()
			if _, firstErr := f.svc.ResetPasswordAtomically(ctx, actor, f.target.ID, resetTestPassword, "replay-guard-key", CredentialAuditOrigin{}); firstErr != nil {
				t.Fatalf("first reset: %v", firstErr)
			}
			if revokeErr := test.revoke(f.svc.store, f.admin, claims.ID); revokeErr != nil {
				t.Fatal(revokeErr)
			}

			result, err := f.svc.ResetPasswordAtomically(ctx, actor, f.target.ID, resetTestPassword, "replay-guard-key", CredentialAuditOrigin{})
			if !errors.Is(err, test.want) {
				t.Fatalf("retry = %+v, %v; want %v", result, err, test.want)
			}
		})
	}
}
