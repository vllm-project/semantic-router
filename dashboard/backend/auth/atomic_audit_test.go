package auth

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/golang-jwt/jwt/v5"
)

func auditExec(t *testing.T, svc *Service, query string, args ...any) {
	t.Helper()
	if _, err := svc.store.db.ExecContext(context.Background(), query, args...); err != nil {
		t.Fatal(err)
	}
}

func auditScalar[T any](t *testing.T, svc *Service, query string, args ...any) T {
	t.Helper()
	var value T
	if err := svc.store.db.QueryRowContext(context.Background(), query, args...).Scan(&value); err != nil {
		t.Fatal(err)
	}
	return value
}

func installAuditTrigger(t *testing.T, svc *Service, field, value, raise string) {
	t.Helper()
	value = strings.ReplaceAll(value, "'", "''")
	auditExec(t, svc, `CREATE TRIGGER atomic_audit BEFORE INSERT ON user_audit_logs
		WHEN NEW.`+field+` = '`+value+`'
		BEGIN SELECT RAISE(`+raise+`); END;`)
}

func failAuditInsert(t *testing.T, svc *Service, action string) {
	t.Helper()
	installAuditTrigger(t, svc, "action", action, "ABORT, 'audit unavailable'")
}

func ignoreAuditInsert(t *testing.T, svc *Service, action string) {
	t.Helper()
	installAuditTrigger(t, svc, "action", action, "IGNORE")
}

func dropAuditTrigger(t *testing.T, svc *Service) {
	t.Helper()
	auditExec(t, svc, `DROP TRIGGER atomic_audit`)
}

func countAuditAction(t *testing.T, svc *Service, action string) int {
	t.Helper()
	return auditScalar[int](t, svc, `SELECT COUNT(*) FROM user_audit_logs WHERE action = ?`, action)
}

func latestAuditAction(t *testing.T, svc *Service, action string) AuditLog {
	t.Helper()
	var latest AuditLog
	for _, row := range auditActions(t, svc) {
		if row.Action == action && row.ID > latest.ID {
			latest = row
		}
	}
	if latest.ID == 0 {
		t.Fatalf("missing audit action %q", action)
	}
	return latest
}

// Exact field equality also rejects unexpected emails, credentials, and tokens.
func checkAuditExtra(t *testing.T, svc *Service, action string, want map[string]any) AuditLog {
	t.Helper()
	row := latestAuditAction(t, svc, action)
	var got map[string]any
	if err := json.Unmarshal([]byte(row.ExtraJSON), &got); err != nil || !reflect.DeepEqual(got, want) {
		t.Fatalf("%s extra_json = %s, want %v (decode error %v)", action, row.ExtraJSON, want, err)
	}
	return row
}

func auditAdminMux(svc *Service) *http.ServeMux {
	mux := http.NewServeMux()
	RegisterAdminRoutes(mux, svc)
	return mux
}

func serveAdmin(t *testing.T, svc *Service, actor *User, method, path, body string) *httptest.ResponseRecorder {
	t.Helper()
	req := newAuthenticatedRequest(t, svc, actor, method, path, body)
	rec := httptest.NewRecorder()
	AuthenticateRequest(svc)(auditAdminMux(svc)).ServeHTTP(rec, req)
	return rec
}

func checkAuditStatus(t *testing.T, rec *httptest.ResponseRecorder, want int) {
	t.Helper()
	if rec.Code != want {
		t.Fatalf("HTTP %d, want %d, body %s", rec.Code, want, rec.Body.String())
	}
}

func TestAdminUserMutationsAtomicAudit(t *testing.T) {
	ctx := context.Background()
	svc := newTestAuthService(t)
	admin := newTestUser(t, svc, "admin@example.com", RoleAdmin, "active")
	target := newTestUser(t, svc, "target@example.com", RoleRead, "active")
	path := "/api/admin/users/" + target.ID
	mutate := func(method, body string, code int) {
		t.Helper()
		checkAuditStatus(t, serveAdmin(t, svc, admin, method, path, body), code)
	}
	checkUser := func(role, status string, updates int) *User {
		t.Helper()
		user, err := svc.store.GetUserByID(ctx, target.ID)
		if err != nil || user.Role != role || user.Status != status {
			t.Fatalf("want user role=%s status=%s, got %+v, err=%v", role, status, user, err)
		}
		if got := countAuditAction(t, svc, "user.update"); got != updates {
			t.Fatalf("user.update count = %d, want %d", got, updates)
		}
		return user
	}

	const promote = `{"role":"admin","status":"active"}`
	for _, block := range []func(*testing.T, *Service, string){failAuditInsert, ignoreAuditInsert} {
		block(t, svc, "user.update")
		mutate(http.MethodPatch, promote, http.StatusInternalServerError)
		checkUser(RoleRead, "active", 0)
		dropAuditTrigger(t, svc)
	}
	mutate(http.MethodPatch, promote, http.StatusOK)
	promoted := checkUser(RoleAdmin, "active", 1)
	checkAuditExtra(t, svc, "user.update", map[string]any{
		"targetUserId": target.ID, "role": RoleAdmin, "status": "active",
	})

	// Reuse the same issued session across both disable attempts.
	probe := newAuthenticatedRequest(t, svc, promoted, http.MethodGet, "/api/admin/users", "")
	checkSession := func(code int) {
		t.Helper()
		rec := httptest.NewRecorder()
		AuthenticateRequest(svc)(auditAdminMux(svc)).ServeHTTP(rec, probe.Clone(probe.Context()))
		checkAuditStatus(t, rec, code)
	}
	checkSession(http.StatusOK)
	failAuditInsert(t, svc, "user.update")
	mutate(http.MethodPatch, `{"status":"inactive"}`, http.StatusInternalServerError)
	checkUser(RoleAdmin, "active", 1)
	checkSession(http.StatusOK)
	dropAuditTrigger(t, svc)

	mutate(http.MethodPatch, `{"status":"inactive"}`, http.StatusOK)
	checkUser(RoleAdmin, "inactive", 2)
	checkAuditExtra(t, svc, "user.update", map[string]any{
		"targetUserId": target.ID, "role": RoleAdmin, "status": "inactive",
	})

	// Reactivation isolates session revocation from the inactive-account check.
	if _, err := svc.store.UpdateUserRoleOrStatus(ctx, target.ID, "", "active"); err != nil {
		t.Fatal(err)
	}
	checkSession(http.StatusUnauthorized)

	failAuditInsert(t, svc, "user.delete")
	mutate(http.MethodDelete, "", http.StatusInternalServerError)
	checkUser(RoleAdmin, "active", 2)
	dropAuditTrigger(t, svc)
	mutate(http.MethodDelete, "", http.StatusNoContent)
	if auditScalar[int](t, svc, `SELECT COUNT(*) FROM users WHERE id = ?`, target.ID) != 0 {
		t.Fatal("deleted user still exists")
	}
	checkAuditExtra(t, svc, "user.delete", map[string]any{"targetUserId": target.ID})
}

func TestAdminInvitationMutationsAtomicAudit(t *testing.T) {
	svc := newTestAuthService(t)
	admin := newTestUser(t, svc, "admin@example.com", RoleAdmin, "active")
	const base = "/api/admin/invitations"
	const body = `{"kind":"personal","email":"guest@example.com","name":"Guest","role":"read"}`
	mutate := func(method, path, payload string, code int) {
		t.Helper()
		checkAuditStatus(t, serveAdmin(t, svc, admin, method, path, payload), code)
	}
	count := func() int { return auditScalar[int](t, svc, `SELECT COUNT(*) FROM dashboard_invitations`) }

	failAuditInsert(t, svc, "invitation.create")
	mutate(http.MethodPost, base, body, http.StatusInternalServerError)
	if count() != 0 {
		t.Fatal("invitation survived failed create audit")
	}
	dropAuditTrigger(t, svc)
	mutate(http.MethodPost, base, body, http.StatusCreated)
	if count() != 1 {
		t.Fatal("expected exactly one invitation")
	}
	id := auditScalar[string](t, svc, `SELECT id FROM dashboard_invitations`)
	path := base + "/" + id
	extra := map[string]any{"invitationId": id}
	checkAuditExtra(t, svc, "invitation.create", extra)

	digest := func() string {
		return auditScalar[string](t, svc, `SELECT token_digest FROM dashboard_invitations WHERE id = ?`, id)
	}
	original := digest()
	failAuditInsert(t, svc, "invitation.rotate")
	mutate(http.MethodPost, path+"/rotate", "", http.StatusInternalServerError)
	if original == "" || digest() != original {
		t.Fatal("failed rotation changed the original token digest")
	}
	dropAuditTrigger(t, svc)
	mutate(http.MethodPost, path+"/rotate", "", http.StatusOK)
	if rotated := digest(); rotated == "" || rotated == original {
		t.Fatal("successful rotation did not replace the token digest")
	}
	checkAuditExtra(t, svc, "invitation.rotate", extra)

	status := func() string {
		return auditScalar[string](t, svc, `SELECT status FROM dashboard_invitations WHERE id = ?`, id)
	}
	failAuditInsert(t, svc, "invitation.revoke")
	mutate(http.MethodDelete, path, "", http.StatusInternalServerError)
	if status() != InvitationPending {
		t.Fatal("failed revoke changed invitation status")
	}
	dropAuditTrigger(t, svc)
	mutate(http.MethodDelete, path, "", http.StatusNoContent)
	if status() != InvitationRevoked {
		t.Fatal("invitation was not revoked")
	}
	checkAuditExtra(t, svc, "invitation.revoke", extra)
}

func TestSignupAndSettingsAtomicAudit(t *testing.T) {
	ctx := context.Background()
	svc := newSignupService(t, SignupConfig{}, "")
	if err := svc.SetSignupOpen(ctx, true, "admin"); err != nil {
		t.Fatal(err)
	}
	const email, peer = "owner@example.com", "192.0.2.1:1234"
	failAuditInsert(t, svc, "user.signup")
	rec := signUp(t, svc, email, peer)
	checkAuditStatus(t, rec, http.StatusInternalServerError)
	if sessionCookie(rec) != nil || countAuditAction(t, svc, "user.signup") != 0 {
		t.Fatal("failed signup issued a session or success audit")
	}
	for _, table := range []string{"users", "dashboard_signups", "dashboard_signup_events"} {
		if n := auditScalar[int](t, svc, `SELECT COUNT(*) FROM `+table); n != 0 {
			t.Fatalf("%s has %d rows after rollback", table, n)
		}
	}
	dropAuditTrigger(t, svc)
	signup := func(address, remote string) string {
		t.Helper()
		checkAuditStatus(t, signUp(t, svc, address, remote), http.StatusCreated)
		id := auditScalar[string](t, svc, `SELECT id FROM users WHERE email = ?`, address)
		row := checkAuditExtra(t, svc, "user.signup", map[string]any{"targetUserId": id})
		if row.UserID != id {
			t.Fatalf("signup audit actor = %q, want %q", row.UserID, id)
		}
		return id
	}
	owner := signup(email, peer)
	s1 := signup("first@example.com", "198.51.100.1:1234")
	s2 := signup("second@example.com", "203.0.113.1:1234")
	admin, promoteErr := svc.store.UpdateUserRoleOrStatus(ctx, owner, RoleAdmin, "")
	if promoteErr != nil {
		t.Fatal(promoteErr)
	}

	const settings = "/api/admin/signup-settings"
	checkOpen := func(want bool) {
		t.Helper()
		if open := svc.SignupOpen(ctx); open != want {
			t.Fatalf("SignupOpen = %t, want %t", open, want)
		}
	}
	failAuditInsert(t, svc, "signup.settings")
	checkAuditStatus(t, serveAdmin(t, svc, admin, http.MethodPut, settings, `{"open":false}`), http.StatusInternalServerError)
	checkOpen(true)
	dropAuditTrigger(t, svc)
	checkAuditStatus(t, serveAdmin(t, svc, admin, http.MethodPut, settings, `{"open":false}`), http.StatusOK)
	checkOpen(false)
	row := checkAuditExtra(t, svc, "signup.settings", map[string]any{"open": false})
	if row.Resource != "signup.open=false" {
		t.Fatalf("unexpected settings resource %q", row.Resource)
	}

	// Revoke after authentication to exercise the transaction's live authorization check.
	req := newAuthenticatedRequest(t, svc, admin, http.MethodPut, settings, `{"open":true}`)
	rec = httptest.NewRecorder()
	AuthenticateRequest(svc)(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		revokeErr := svc.store.withTx(ctx, func(tx *sql.Tx) error {
			return revokeUserSessionsTx(ctx, tx, admin.ID, nowUnix())
		})
		if revokeErr != nil {
			t.Fatal(revokeErr)
		}
		auditAdminMux(svc).ServeHTTP(w, r)
	})).ServeHTTP(rec, req)
	checkAuditStatus(t, rec, http.StatusUnauthorized)
	checkOpen(false)

	body := fmt.Sprintf(`{"ids":[%q,%q,%q]}`, s1, s2, admin.ID)
	remove := func(code, removed int) {
		t.Helper()
		res := serveAdmin(t, svc, admin, http.MethodDelete, "/api/admin/signups", body)
		checkAuditStatus(t, res, code)
		if code == http.StatusOK && strings.TrimSpace(res.Body.String()) != `{"removed":2}` {
			t.Fatalf("unexpected removal response %s", res.Body.String())
		}
		users := auditScalar[int](t, svc, `SELECT COUNT(*) FROM users WHERE id IN (?, ?)`, s1, s2)
		signups := auditScalar[int](t, svc, `SELECT COUNT(*) FROM dashboard_signups WHERE user_id IN (?, ?)`, s1, s2)
		if users != 2-removed || signups != 2-removed || countAuditAction(t, svc, "user.delete") != removed {
			t.Fatalf("inconsistent batch result, users=%d signups=%d want removed=%d", users, signups, removed)
		}
	}
	installAuditTrigger(t, svc, "resource", "signup/"+s2, "ABORT, 'audit unavailable'")
	remove(http.StatusInternalServerError, 0)
	dropAuditTrigger(t, svc)
	remove(http.StatusOK, 2)
	if auditScalar[int](t, svc, `SELECT COUNT(*) FROM users u
		JOIN dashboard_signups s ON s.user_id = u.id WHERE u.id = ?`, admin.ID) != 1 {
		t.Fatal("bulk removal deleted the acting administrator or their signup marker")
	}
}

func TestBootstrapRegisterAtomicAudit(t *testing.T) {
	ctx := context.Background()
	svc := newBootstrapService(t, true)
	const email = "bootstrap@example.com"
	failAuditInsert(t, svc, "user.bootstrap")
	rec := postRegister(svc, email)
	checkAuditStatus(t, rec, http.StatusInternalServerError)
	if n, err := svc.store.CountUsers(ctx); err != nil || n != 0 || sessionCookie(rec) != nil {
		t.Fatalf("failed bootstrap persisted a user or session, users=%d err=%v", n, err)
	}
	dropAuditTrigger(t, svc)
	checkAuditStatus(t, postRegister(svc, email), http.StatusOK)
	if n, err := svc.store.CountUsers(ctx); err != nil || n != 1 {
		t.Fatalf("bootstrap users=%d, want 1, err=%v", n, err)
	}
	id := auditScalar[string](t, svc, `SELECT id FROM users WHERE email = ?`, email)
	checkAuditExtra(t, svc, "user.bootstrap", map[string]any{"targetUserId": id})
}

func TestOIDCAccountSyncAtomicAudit(t *testing.T) {
	idp := newFakeIdP(t)
	svc := newOIDCService(t, idp, nil)
	login := func(claimRole, failure string) {
		t.Helper()
		rec := signIn(t, idp, svc, "/routing/topology", func(claims jwt.MapClaims) {
			claims["app_role"] = claimRole
		})
		if failure != "" {
			refusedWith(t, rec, failure)
			return
		}
		checkAuditStatus(t, rec, http.StatusFound)
		if sessionCookie(rec) == nil {
			t.Fatal("successful OIDC login did not issue a session")
		}
	}

	const created, synced = "auth.oidc.created", "auth.oidc.role_synced"
	failAuditInsert(t, svc, created)
	login("user", "error")
	if n, err := svc.store.CountUsers(context.Background()); err != nil || n != 0 || countAuditAction(t, svc, created) != 0 {
		t.Fatalf("OIDC creation survived rollback, users=%d err=%v", n, err)
	}
	dropAuditTrigger(t, svc)
	login("user", "")
	if countAuditAction(t, svc, created) != 1 {
		t.Fatal("expected exactly one OIDC creation audit")
	}

	email := auditScalar[string](t, svc, `SELECT email FROM users`)
	auditExec(t, svc, `UPDATE users SET last_login_at = 1 WHERE email = ?`, email)
	lastLogin := func() int64 {
		return auditScalar[int64](t, svc, `SELECT last_login_at FROM users WHERE email = ?`, email)
	}
	failAuditInsert(t, svc, synced)
	login("admin", "error")
	if userRole(t, svc, email) != RoleViewer || lastLogin() != 1 {
		t.Fatal("failed OIDC role sync changed the role or login timestamp")
	}
	if countAuditAction(t, svc, synced) != 0 || countAuditAction(t, svc, "user.update") != 0 {
		t.Fatal("failed OIDC role sync emitted a success audit")
	}
	dropAuditTrigger(t, svc)
	login("admin", "")
	if userRole(t, svc, email) != RoleAdmin || lastLogin() <= 1 || countAuditAction(t, svc, synced) != 1 {
		t.Fatal("OIDC role sync did not commit exactly once")
	}
	checkAuditExtra(t, svc, synced, map[string]any{
		"outcome": "role_synced", "role": RoleAdmin, "domain": "example.com",
	})
	login("admin", "")
	if countAuditAction(t, svc, "auth.oidc.linked") != 1 || countAuditAction(t, svc, created) != 1 ||
		countAuditAction(t, svc, synced) != 1 || countAuditAction(t, svc, "user.update") != 0 {
		t.Fatal("unexpected or duplicate OIDC success audits")
	}
}
