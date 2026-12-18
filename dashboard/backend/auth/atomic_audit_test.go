package auth

import (
	"database/sql"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/golang-jwt/jwt/v5"
)

const (
	atomicUsersPath       = "/api/admin/users/"
	atomicSignupsPath     = "/api/admin/signups"
	atomicInvitationsPath = "/api/admin/invitations"
	atomicSettingsPath    = "/api/admin/signup-settings"
	atomicSignupPath      = "/api/auth/signup"
	atomicBootstrapPath   = "/api/auth/bootstrap/register"
	atomicOIDCPath        = "/api/auth/oidc/callback"

	atomicInvitationResource = "dashboard-invitations"
	atomicInvitationEmail    = "invitee@example.test"
	atomicInvitationBody     = `{"kind":"personal","email":"invitee@example.test","name":"Invitee","role":"read"}`
	atomicSettingsBody       = `{"open":false}`

	atomicLastLogin int64 = 1_700_000_000
)

type atomicAdminClient struct {
	svc     *Service
	actor   *User
	handler http.Handler
}

type atomicUserUpdateEvent struct {
	TargetUserID   string `json:"targetUserId"`
	PreviousRole   string `json:"previousRole"`
	Role           string `json:"role"`
	PreviousStatus string `json:"previousStatus"`
	Status         string `json:"status"`
}

type atomicAccountEvent struct {
	TargetUserID string `json:"targetUserId"`
	Role         string `json:"role"`
}

type atomicInvitationEvent struct {
	InvitationID string `json:"invitationId"`
	Kind         string `json:"kind"`
	Role         string `json:"role"`
	MaxUses      int    `json:"maxUses"`
	ExpiresAt    int64  `json:"expiresAt"`
}

type atomicInvitationState struct {
	TokenDigest string
	ExpiresAt   int64
	Status      string
	RevokedAt   sql.NullInt64
}

type atomicOIDCEvent struct {
	Outcome      string `json:"outcome"`
	Role         string `json:"role"`
	Domain       string `json:"domain"`
	PreviousRole string `json:"previousRole"`
}

func atomicExec(t *testing.T, svc *Service, statement string, args ...any) {
	t.Helper()

	if _, err := svc.store.db.ExecContext(t.Context(), statement, args...); err != nil {
		t.Fatalf("execute SQL %q: %v", statement, err)
	}
}

func atomicValue[T any](t *testing.T, svc *Service, query string, args ...any) T {
	t.Helper()

	var value T
	if err := svc.store.db.QueryRowContext(t.Context(), query, args...).Scan(&value); err != nil {
		t.Fatalf("query SQL %q: %v", query, err)
	}

	return value
}

func atomicCount(t *testing.T, svc *Service, want int, query string, args ...any) {
	t.Helper()

	if got := atomicValue[int](t, svc, query, args...); got != want {
		t.Fatalf("query %q returned %d rows, want %d", query, got, want)
	}
}

func atomicCountUsers(t *testing.T, svc *Service, want int) {
	t.Helper()

	got, err := svc.store.CountUsers(t.Context())
	if err != nil {
		t.Fatalf("CountUsers: %v", err)
	}
	if got != want {
		t.Fatalf("CountUsers = %d, want %d", got, want)
	}
}

func atomicDecode[T any](t *testing.T, raw string) T {
	t.Helper()

	var value T
	if err := json.Unmarshal([]byte(raw), &value); err != nil {
		t.Fatalf("decode JSON %q: %v", raw, err)
	}

	return value
}

func atomicAssertStatus(t *testing.T, rec *httptest.ResponseRecorder, want int) {
	t.Helper()

	if rec.Code != want {
		t.Fatalf("HTTP status = %d, want %d; body = %q", rec.Code, want, rec.Body.String())
	}
}

func atomicAssertPrivate(t *testing.T, raw string, forbidden ...string) {
	t.Helper()

	lower := strings.ToLower(raw)
	for _, value := range forbidden {
		if value == "" {
			t.Fatal("cannot check audit privacy against an empty value")
		}
		if strings.Contains(lower, strings.ToLower(value)) {
			t.Fatalf("audit data %q contains a forbidden private value %q", raw, value)
		}
	}
}

func atomicAssertNoSession(t *testing.T, rec *httptest.ResponseRecorder) {
	t.Helper()

	if sessionCookie(rec) != nil {
		t.Fatal("failed operation issued a session cookie")
	}
}

// Bind the filter values through a separate table because SQLite does not
// support bound parameters in CREATE TRIGGER statements.
func atomicRejectAudit(t *testing.T, svc *Service, action, resource string) {
	t.Helper()

	atomicExec(t, svc, `
		CREATE TABLE atomic_audit_filter AS
		SELECT ? AS wanted_action, ? AS wanted_resource
	`, action, resource)

	atomicExec(t, svc, `
		CREATE TRIGGER fail_audit
		BEFORE INSERT ON user_audit_logs
		WHEN EXISTS (
			SELECT 1
			FROM atomic_audit_filter
			WHERE (wanted_action = '' OR wanted_action = NEW.action)
			  AND (wanted_resource = '' OR wanted_resource = NEW.resource)
		)
		BEGIN
			SELECT RAISE(ABORT, 'audit unavailable');
		END;
	`)
}

func atomicAllowAudit(t *testing.T, svc *Service) {
	t.Helper()

	atomicExec(t, svc, `DROP TRIGGER fail_audit`)
	atomicExec(t, svc, `DROP TABLE atomic_audit_filter`)
}

func atomicIgnoreAudit(t *testing.T, svc *Service) {
	t.Helper()

	atomicExec(t, svc, `
		CREATE TRIGGER ignore_audit
		BEFORE INSERT ON user_audit_logs
		BEGIN
			SELECT RAISE(IGNORE);
		END;
	`)
}

// Compare complete rows so that equal timestamps and result ordering cannot
// cause an earlier audit entry to be mistaken for a newly inserted entry.
func atomicNewLogs(t *testing.T, svc *Service, before []AuditLog, want int) []AuditLog {
	t.Helper()

	after := auditActions(t, svc)
	if len(after) != len(before)+want {
		t.Fatalf(
			"audit row count changed from %d to %d, want %d new rows",
			len(before), len(after), want,
		)
	}

	for i := range before {
		match := -1
		for j := range after {
			if reflect.DeepEqual(&before[i], &after[j]) {
				match = j
				break
			}
		}

		if match < 0 {
			t.Fatal("an existing audit row was removed or modified")
		}

		after = slices.Delete(after, match, match+1)
	}

	return after
}

func atomicAssertLog(
	t *testing.T,
	entry *AuditLog,
	userID, action, resource string,
	status int,
) {
	t.Helper()

	if entry.UserID != userID {
		t.Fatalf("audit UserID = %q, want %q", entry.UserID, userID)
	}
	if entry.Action != action {
		t.Fatalf("audit Action = %q, want %q", entry.Action, action)
	}
	if entry.Resource != resource {
		t.Fatalf("audit Resource = %q, want %q", entry.Resource, resource)
	}
	if entry.StatusCode != status {
		t.Fatalf("audit StatusCode = %d, want %d", entry.StatusCode, status)
	}
}

func newAtomicAdminClient(svc *Service, actor *User) *atomicAdminClient {
	mux := http.NewServeMux()
	RegisterAdminRoutes(mux, svc)

	return &atomicAdminClient{
		svc:     svc,
		actor:   actor,
		handler: AuthenticateRequest(svc)(mux),
	}
}

func (client *atomicAdminClient) serve(
	t *testing.T,
	req *http.Request,
	wantStatus, wantLogs int,
) (*httptest.ResponseRecorder, []AuditLog) {
	t.Helper()

	before := auditActions(t, client.svc)
	rec := httptest.NewRecorder()
	client.handler.ServeHTTP(rec, req)

	if rec.Code != wantStatus {
		t.Fatalf(
			"%s %s returned HTTP %d, want %d; body = %q",
			req.Method, req.URL.Path, rec.Code, wantStatus, rec.Body.String(),
		)
	}

	return rec, atomicNewLogs(t, client.svc, before, wantLogs)
}

func (client *atomicAdminClient) request(
	t *testing.T,
	method, path, body string,
	wantStatus, wantLogs int,
) (*httptest.ResponseRecorder, []AuditLog) {
	t.Helper()

	req := newAuthenticatedRequest(t, client.svc, client.actor, method, path, body)

	return client.serve(t, req, wantStatus, wantLogs)
}

func atomicUserByEmail(t *testing.T, svc *Service, email string) *User {
	t.Helper()

	var user User
	err := svc.store.db.QueryRowContext(
		t.Context(),
		`SELECT id, email, role, status FROM users WHERE email = ?`,
		email,
	).Scan(&user.ID, &user.Email, &user.Role, &user.Status)
	if err != nil {
		t.Fatalf("load user by email: %v", err)
	}

	return &user
}

func atomicAssertUser(t *testing.T, svc *Service, id, role, status string) {
	t.Helper()

	var gotRole, gotStatus string
	err := svc.store.db.QueryRowContext(
		t.Context(),
		`SELECT role, status FROM users WHERE id = ?`,
		id,
	).Scan(&gotRole, &gotStatus)
	if err != nil {
		t.Fatalf("load user %q: %v", id, err)
	}
	if gotRole != role || gotStatus != status {
		t.Fatalf(
			"user %q has role %q and status %q, want %q and %q",
			id, gotRole, gotStatus, role, status,
		)
	}
}

func atomicAssertSignupRows(t *testing.T, svc *Service, id string, want int) {
	t.Helper()

	atomicCount(t, svc, want, `SELECT COUNT(*) FROM users WHERE id = ?`, id)
	atomicCount(t, svc, want, `SELECT COUNT(*) FROM dashboard_signups WHERE user_id = ?`, id)
}

func atomicAssertDeleteEvent(
	t *testing.T,
	entry *AuditLog,
	targetID, previousRole, previousStatus string,
) {
	t.Helper()

	event := atomicDecode[userDeleteAuditEvent](t, entry.ExtraJSON)
	if event.TargetUserID != targetID {
		t.Fatalf("delete targetUserId = %q, want %q", event.TargetUserID, targetID)
	}
	if event.PreviousRole != previousRole {
		t.Fatalf("delete previousRole = %q, want %q", event.PreviousRole, previousRole)
	}
	if event.PreviousStatus != previousStatus {
		t.Fatalf("delete previousStatus = %q, want %q", event.PreviousStatus, previousStatus)
	}

	atomicAssertPrivate(t, entry.ExtraJSON, "@", "email")
}

func TestInsertAuditLogDetectsSilentRaiseIgnore(t *testing.T) {
	svc := newTestAuthService(t)
	admin := newTestUser(t, svc, "admin@example.test", RoleAdmin, "active")
	target := newTestUser(t, svc, "target@example.test", RoleRead, "active")
	client := newAtomicAdminClient(svc, admin)

	atomicIgnoreAudit(t, svc)
	before := auditActions(t, svc)

	err := svc.store.AddAuditLog(t.Context(), AuditLog{
		UserID:     admin.ID,
		Action:     "user.update",
		Resource:   atomicUsersPath,
		Path:       atomicUsersPath + target.ID,
		StatusCode: http.StatusOK,
		ExtraJSON:  `{}`,
	})
	if !errors.Is(err, ErrAuditWrite) {
		t.Fatalf("AddAuditLog error = %v, want ErrAuditWrite", err)
	}

	atomicNewLogs(t, svc, before, 0)

	client.request(
		t,
		http.MethodPatch,
		atomicUsersPath+target.ID,
		`{"role":"write","status":"inactive"}`,
		http.StatusInternalServerError,
		0,
	)

	atomicAssertUser(t, svc, target.ID, RoleRead, "active")
	atomicNewLogs(t, svc, before, 0)
}

func TestAdminUserPatchAndDeleteAtomicAudit(t *testing.T) {
	svc := newTestAuthService(t)
	admin := newTestUser(t, svc, "admin@example.test", RoleAdmin, "active")
	target := newTestUser(t, svc, "target@example.test", RoleRead, "active")
	client := newAtomicAdminClient(svc, admin)
	path := atomicUsersPath + target.ID

	atomicRejectAudit(t, svc, "", "")

	failures := []struct {
		name   string
		method string
		body   string
	}{
		{
			name:   "disable rollback",
			method: http.MethodPatch,
			body:   `{"status":"inactive"}`,
		},
		{
			name:   "role rollback",
			method: http.MethodPatch,
			body:   `{"role":"write"}`,
		},
		{
			name:   "delete rollback",
			method: http.MethodDelete,
		},
	}

	for _, tc := range failures {
		t.Run(tc.name, func(t *testing.T) {
			client.request(t, tc.method, path, tc.body, http.StatusInternalServerError, 0)
			atomicAssertUser(t, svc, target.ID, RoleRead, "active")
		})
	}

	atomicAllowAudit(t, svc)

	checkPatch := func(
		t *testing.T,
		body, previousRole, previousStatus, role, status string,
	) {
		t.Helper()

		_, logs := client.request(t, http.MethodPatch, path, body, http.StatusOK, 1)
		atomicAssertUser(t, svc, target.ID, role, status)

		entry := &logs[0]
		atomicAssertLog(t, entry, admin.ID, "user.update", atomicUsersPath, http.StatusOK)
		atomicAssertPrivate(t, entry.ExtraJSON, target.Email, admin.Email, "@", "email")

		got := atomicDecode[atomicUserUpdateEvent](t, entry.ExtraJSON)
		want := atomicUserUpdateEvent{
			TargetUserID:   target.ID,
			PreviousRole:   previousRole,
			Role:           role,
			PreviousStatus: previousStatus,
			Status:         status,
		}
		if got != want {
			t.Fatalf("user.update event = %+v, want %+v", got, want)
		}
	}

	t.Run("role and status", func(t *testing.T) {
		checkPatch(
			t,
			`{"role":"write","status":"inactive"}`,
			RoleRead,
			"active",
			RoleWrite,
			"inactive",
		)
	})

	t.Run("no-op", func(t *testing.T) {
		checkPatch(t, `{}`, RoleWrite, "inactive", RoleWrite, "inactive")
	})

	t.Run("partial patch preserves current role", func(t *testing.T) {
		checkPatch(t, `{"status":"active"}`, RoleWrite, "inactive", RoleWrite, "active")
		checkPatch(t, `{"status":"inactive"}`, RoleWrite, "active", RoleWrite, "inactive")
	})

	t.Run("delete", func(t *testing.T) {
		_, logs := client.request(t, http.MethodDelete, path, "", http.StatusNoContent, 1)

		atomicCount(t, svc, 0, `SELECT COUNT(*) FROM users WHERE id = ?`, target.ID)
		atomicAssertLog(t, &logs[0], admin.ID, "user.delete", atomicUsersPath, http.StatusNoContent)
		atomicAssertDeleteEvent(t, &logs[0], target.ID, RoleWrite, "inactive")
	})

	t.Run("missing user", func(t *testing.T) {
		client.request(t, http.MethodPatch, path, `{"role":"write"}`, http.StatusNotFound, 0)
		client.request(t, http.MethodDelete, path, "", http.StatusNotFound, 0)
	})

	t.Run("self mutation blocked", func(t *testing.T) {
		adminPath := atomicUsersPath + admin.ID

		atomicCountUsers(t, svc, 1)
		client.request(t, http.MethodPatch, adminPath, `{"role":"read"}`, http.StatusConflict, 0)
		atomicAssertUser(t, svc, admin.ID, RoleAdmin, "active")

		client.request(t, http.MethodPatch, adminPath, `{"status":"inactive"}`, http.StatusConflict, 0)
		atomicAssertUser(t, svc, admin.ID, RoleAdmin, "active")

		client.request(t, http.MethodDelete, adminPath, "", http.StatusConflict, 0)
		atomicAssertUser(t, svc, admin.ID, RoleAdmin, "active")
	})

	t.Run("last active user manager blocked in transaction", func(t *testing.T) {
		before := auditActions(t, svc)
		externalActor := AuthContext{UserID: "external-actor"}

		roleRead := RoleRead
		if _, err := svc.store.PatchUserAuthorized(
			t.Context(),
			externalActor,
			admin.ID,
			UserUpdatePatch{Role: &roleRead},
			AuditOrigin{},
		); !errors.Is(err, ErrLastUserManager) {
			t.Fatalf("PatchUserAuthorized(demote last manager) error = %v, want ErrLastUserManager", err)
		}

		statusInactive := "inactive"
		if _, err := svc.store.PatchUserAuthorized(
			t.Context(),
			externalActor,
			admin.ID,
			UserUpdatePatch{Status: &statusInactive},
			AuditOrigin{},
		); !errors.Is(err, ErrLastUserManager) {
			t.Fatalf("PatchUserAuthorized(disable last manager) error = %v, want ErrLastUserManager", err)
		}

		if err := svc.store.DeleteUserWithAudit(
			t.Context(),
			externalActor,
			admin.ID,
			AuditOrigin{},
		); !errors.Is(err, ErrLastUserManager) {
			t.Fatalf("DeleteUserWithAudit(last manager) error = %v, want ErrLastUserManager", err)
		}

		atomicAssertUser(t, svc, admin.ID, RoleAdmin, "active")
		atomicNewLogs(t, svc, before, 0)
	})
}

func atomicCreateSignup(t *testing.T, svc *Service, email, peer string) *User {
	t.Helper()

	rec := signUp(t, svc, email, peer)
	atomicAssertStatus(t, rec, http.StatusCreated)

	user := atomicUserByEmail(t, svc, email)
	atomicAssertUser(t, svc, user.ID, RoleViewer, "active")
	atomicAssertSignupRows(t, svc, user.ID, 1)

	return user
}

func atomicSignupPair(t *testing.T) (*Service, *User, *User) {
	t.Helper()

	svc := newSignupService(t, SignupConfig{Open: true}, "")
	first := atomicCreateSignup(t, svc, "first@example.test", "192.0.2.10:4100")
	second := atomicCreateSignup(t, svc, "second@example.test", "192.0.2.11:4101")

	return svc, first, second
}

func atomicPromoteSignup(t *testing.T, svc *Service, user *User) {
	t.Helper()

	atomicExec(t, svc, `UPDATE users SET role = ? WHERE id = ?`, RoleAdmin, user.ID)
	atomicAssertUser(t, svc, user.ID, RoleAdmin, "active")
	atomicAssertSignupRows(t, svc, user.ID, 1)

	user.Role = RoleAdmin
}

func atomicSignupDeleteBody(t *testing.T, ids ...string) string {
	t.Helper()

	body, err := json.Marshal(struct {
		IDs []string `json:"ids"`
	}{
		IDs: ids,
	})
	if err != nil {
		t.Fatalf("encode signup deletion request: %v", err)
	}

	return string(body)
}

func atomicAssertRemoved(t *testing.T, rec *httptest.ResponseRecorder, want int) {
	t.Helper()

	response := atomicDecode[struct {
		Removed *int `json:"removed"`
	}](t, rec.Body.String())

	if response.Removed == nil {
		t.Fatal("signup deletion response omitted removed")
	}
	if *response.Removed != want {
		t.Fatalf("removed = %d, want %d", *response.Removed, want)
	}
}

func TestAdminSignupsBulkDeleteAtomicAuditAndGuards(t *testing.T) {
	t.Run("whole batch rollback and successful deletion", func(t *testing.T) {
		svc, first, second := atomicSignupPair(t)
		admin := newTestUser(t, svc, "admin@example.test", RoleAdmin, "active")
		invited := newTestUser(t, svc, "invited@example.test", RoleRead, "active")
		client := newAtomicAdminClient(svc, admin)

		atomicCount(t, svc, 0, `SELECT COUNT(*) FROM dashboard_signups WHERE user_id = ?`, invited.ID)

		events := atomicValue[int](t, svc, `SELECT COUNT(*) FROM dashboard_signup_events`)
		if events == 0 {
			t.Fatal("signup fixture created no signup events")
		}

		body := atomicSignupDeleteBody(t, first.ID, second.ID)

		checkRollback := func(t *testing.T) {
			t.Helper()

			client.request(
				t,
				http.MethodDelete,
				atomicSignupsPath,
				body,
				http.StatusInternalServerError,
				0,
			)

			atomicAssertSignupRows(t, svc, first.ID, 1)
			atomicAssertSignupRows(t, svc, second.ID, 1)
			atomicAssertUser(t, svc, first.ID, RoleViewer, "active")
			atomicAssertUser(t, svc, second.ID, RoleViewer, "active")
			atomicCount(t, svc, events, `SELECT COUNT(*) FROM dashboard_signup_events`)
		}

		t.Run("all audit inserts rejected", func(t *testing.T) {
			atomicRejectAudit(t, svc, "", "")
			defer atomicAllowAudit(t, svc)

			checkRollback(t)
		})

		t.Run("only second audit insert rejected", func(t *testing.T) {
			atomicRejectAudit(t, svc, "user.delete", "signup/"+second.ID)
			defer atomicAllowAudit(t, svc)

			checkRollback(t)
		})

		t.Run("deduplicate and skip non-signups", func(t *testing.T) {
			requestBody := atomicSignupDeleteBody(t, first.ID, first.ID, second.ID, invited.ID)
			rec, logs := client.request(
				t,
				http.MethodDelete,
				atomicSignupsPath,
				requestBody,
				http.StatusOK,
				2,
			)

			atomicAssertRemoved(t, rec, 2)
			atomicAssertSignupRows(t, svc, first.ID, 0)
			atomicAssertSignupRows(t, svc, second.ID, 0)
			atomicAssertUser(t, svc, invited.ID, RoleRead, "active")
			atomicCount(t, svc, events, `SELECT COUNT(*) FROM dashboard_signup_events`)

			pending := map[string]bool{
				first.ID:  true,
				second.ID: true,
			}

			for i := range logs {
				entry := &logs[i]
				event := atomicDecode[userDeleteAuditEvent](t, entry.ExtraJSON)
				if !pending[event.TargetUserID] {
					t.Fatalf("unexpected or duplicate signup deletion for %q", event.TargetUserID)
				}

				atomicAssertLog(
					t,
					entry,
					admin.ID,
					"user.delete",
					"signup/"+event.TargetUserID,
					http.StatusOK,
				)
				atomicAssertDeleteEvent(t, entry, event.TargetUserID, RoleViewer, "active")

				delete(pending, event.TargetUserID)
			}

			if len(pending) != 0 {
				t.Fatalf("missing audit events for %d deleted signups", len(pending))
			}
		})

		t.Run("only non-signup IDs", func(t *testing.T) {
			other := newTestUser(t, svc, "member@example.test", RoleWrite, "active")
			requestBody := atomicSignupDeleteBody(t, invited.ID, other.ID)

			rec, _ := client.request(
				t,
				http.MethodDelete,
				atomicSignupsPath,
				requestBody,
				http.StatusOK,
				0,
			)

			atomicAssertRemoved(t, rec, 0)
			atomicAssertUser(t, svc, invited.ID, RoleRead, "active")
			atomicAssertUser(t, svc, other.ID, RoleWrite, "active")
			atomicCount(t, svc, events, `SELECT COUNT(*) FROM dashboard_signup_events`)
		})
	})

	t.Run("promoted signup cannot delete itself in a batch", func(t *testing.T) {
		svc, other, admin := atomicSignupPair(t)
		atomicPromoteSignup(t, svc, admin)

		client := newAtomicAdminClient(svc, admin)
		body := atomicSignupDeleteBody(t, other.ID, admin.ID)

		client.request(t, http.MethodDelete, atomicSignupsPath, body, http.StatusConflict, 0)

		atomicAssertSignupRows(t, svc, other.ID, 1)
		atomicAssertSignupRows(t, svc, admin.ID, 1)
		atomicAssertUser(t, svc, other.ID, RoleViewer, "active")
		atomicAssertUser(t, svc, admin.ID, RoleAdmin, "active")
	})

	t.Run("batch cannot remove all active user managers", func(t *testing.T) {
		svc, first, second := atomicSignupPair(t)
		atomicPromoteSignup(t, svc, first)
		atomicPromoteSignup(t, svc, second)
		atomicCountUsers(t, svc, 2)

		before := auditActions(t, svc)

		// An external actor isolates the last-manager guard from the
		// self-deletion guard and contributes no additional manager.
		_, err := svc.store.DeleteSignupsAuthorized(
			t.Context(),
			AuthContext{UserID: "external-actor"},
			[]string{first.ID, second.ID},
			AuditOrigin{},
		)
		if !errors.Is(err, ErrLastUserManager) {
			t.Fatalf("DeleteSignupsAuthorized error = %v, want ErrLastUserManager", err)
		}

		atomicAssertSignupRows(t, svc, first.ID, 1)
		atomicAssertSignupRows(t, svc, second.ID, 1)
		atomicAssertUser(t, svc, first.ID, RoleAdmin, "active")
		atomicAssertUser(t, svc, second.ID, RoleAdmin, "active")
		atomicNewLogs(t, svc, before, 0)
	})
}

func atomicReadInvitation(t *testing.T, svc *Service, id string) atomicInvitationState {
	t.Helper()

	var state atomicInvitationState
	err := svc.store.db.QueryRowContext(
		t.Context(),
		`SELECT token_digest, expires_at, status, revoked_at
		 FROM dashboard_invitations
		 WHERE id = ?`,
		id,
	).Scan(&state.TokenDigest, &state.ExpiresAt, &state.Status, &state.RevokedAt)
	if err != nil {
		t.Fatalf("load invitation %q: %v", id, err)
	}

	return state
}

func atomicAssertPendingInvitation(
	t *testing.T,
	svc *Service,
	id string,
	want atomicInvitationState,
) {
	t.Helper()

	got := atomicReadInvitation(t, svc, id)
	if got.Status != InvitationPending || got.RevokedAt.Valid {
		t.Fatalf("invitation %q is no longer pending: status=%q revokedAt=%v", id, got.Status, got.RevokedAt)
	}
	if got.TokenDigest != want.TokenDigest {
		t.Fatalf("invitation %q token digest changed", id)
	}
	if got.ExpiresAt != want.ExpiresAt {
		t.Fatalf("invitation %q expiry changed from %d to %d", id, want.ExpiresAt, got.ExpiresAt)
	}
}

func atomicInvitationToken(t *testing.T, rec *httptest.ResponseRecorder) string {
	t.Helper()

	response := atomicDecode[struct {
		Token string `json:"token"`
	}](t, rec.Body.String())

	if response.Token == "" {
		t.Fatal("invitation response omitted the token")
	}

	return response.Token
}

func atomicCreateInvitation(t *testing.T, client *atomicAdminClient) (string, string) {
	t.Helper()

	rec, logs := client.request(
		t,
		http.MethodPost,
		atomicInvitationsPath,
		atomicInvitationBody,
		http.StatusCreated,
		1,
	)

	id := atomicValue[string](
		t,
		client.svc,
		`SELECT id FROM dashboard_invitations WHERE status = ?`,
		InvitationPending,
	)
	token := atomicInvitationToken(t, rec)

	entry := &logs[0]
	atomicAssertLog(
		t,
		entry,
		client.actor.ID,
		"invitation.create",
		atomicInvitationResource,
		http.StatusCreated,
	)
	atomicAssertPrivate(t, entry.ExtraJSON, atomicInvitationEmail, "@", token)

	event := atomicDecode[atomicInvitationEvent](t, entry.ExtraJSON)
	if event.InvitationID != id {
		t.Fatalf("invitation.create invitationId = %q, want %q", event.InvitationID, id)
	}
	if event.Kind != InvitationPersonal {
		t.Fatalf("invitation.create kind = %q, want %q", event.Kind, InvitationPersonal)
	}
	if event.Role != RoleRead {
		t.Fatalf("invitation.create role = %q, want %q", event.Role, RoleRead)
	}
	if event.MaxUses != 1 {
		t.Fatalf("personal invitation maxUses = %d, want 1", event.MaxUses)
	}
	if event.ExpiresAt <= 0 {
		t.Fatalf("invitation.create expiresAt = %d, want positive timestamp", event.ExpiresAt)
	}

	return id, token
}

func TestAdminInvitationMutationsAtomicAudit(t *testing.T) {
	svc := newTestAuthService(t)
	admin := newTestUser(t, svc, "admin@example.test", RoleAdmin, "active")
	client := newAtomicAdminClient(svc, admin)

	originalID, originalToken := atomicCreateInvitation(t, client)
	// Pin a distinct future expiry so rotation rollback verifies both digest and expiry.
	pinnedExpiry := time.Now().Add(24 * time.Hour).Unix()
	atomicExec(t, svc, `UPDATE dashboard_invitations SET expires_at = ? WHERE id = ?`, pinnedExpiry, originalID)

	original := atomicReadInvitation(t, svc, originalID)
	if original.Status != InvitationPending || original.RevokedAt.Valid || original.TokenDigest == "" || original.ExpiresAt != pinnedExpiry {
		t.Fatalf("initial invitation state unexpected: %+v", original)
	}

	atomicCount(t, svc, 1, `SELECT COUNT(*) FROM dashboard_invitations`)
	atomicRejectAudit(t, svc, "", "")

	failures := []struct {
		name   string
		method string
		path   string
		body   string
	}{
		{
			name:   "replacement creation restores prior invitation",
			method: http.MethodPost,
			path:   atomicInvitationsPath,
			body:   atomicInvitationBody,
		},
		{
			name:   "rotation restores token digest and expiry",
			method: http.MethodPost,
			path:   atomicInvitationsPath + "/" + originalID + "/rotate",
			body:   `{}`,
		},
		{
			name:   "revocation restores pending invitation",
			method: http.MethodDelete,
			path:   atomicInvitationsPath + "/" + originalID,
		},
	}

	for _, tc := range failures {
		t.Run(tc.name, func(t *testing.T) {
			client.request(t, tc.method, tc.path, tc.body, http.StatusInternalServerError, 0)

			atomicCount(t, svc, 1, `SELECT COUNT(*) FROM dashboard_invitations`)
			atomicAssertPendingInvitation(t, svc, originalID, original)
		})
	}

	atomicAllowAudit(t, svc)

	id, token := atomicCreateInvitation(t, client)
	if id == originalID {
		t.Fatal("replacement invitation reused the original ID")
	}
	if token == originalToken {
		t.Fatal("replacement invitation reused the original token")
	}

	atomicCount(t, svc, 2, `SELECT COUNT(*) FROM dashboard_invitations`)
	atomicCount(t, svc, 1, `SELECT COUNT(*) FROM dashboard_invitations WHERE status = ?`, InvitationPending)

	if prior := atomicReadInvitation(t, svc, originalID); prior.Status != InvitationRevoked || !prior.RevokedAt.Valid {
		t.Fatalf("successful replacement did not revoke prior invitation: %+v", prior)
	}

	created := atomicReadInvitation(t, svc, id)
	if created.Status != InvitationPending || created.RevokedAt.Valid {
		t.Fatalf("new invitation is not pending: %+v", created)
	}

	path := atomicInvitationsPath + "/" + id
	resource := atomicInvitationResource + "/" + id

	rotateRec, rotateLogs := client.request(
		t,
		http.MethodPost,
		path+"/rotate",
		`{}`,
		http.StatusOK,
		1,
	)

	rotatedToken := atomicInvitationToken(t, rotateRec)
	if rotatedToken == token {
		t.Fatal("rotation returned the previous token")
	}

	rotated := atomicReadInvitation(t, svc, id)
	if rotated.TokenDigest == created.TokenDigest {
		t.Fatal("successful rotation did not change token_digest")
	}
	if rotated.Status != InvitationPending || rotated.RevokedAt.Valid {
		t.Fatalf("rotation left invitation non-pending: %+v", rotated)
	}

	rotateLog := &rotateLogs[0]
	atomicAssertLog(t, rotateLog, admin.ID, "invitation.rotate", resource, http.StatusOK)
	atomicAssertPrivate(
		t,
		rotateLog.ExtraJSON,
		atomicInvitationEmail,
		originalToken,
		token,
		rotatedToken,
	)

	rotateEvent := atomicDecode[atomicInvitationEvent](t, rotateLog.ExtraJSON)
	if rotateEvent.InvitationID != id {
		t.Fatalf("invitation.rotate invitationId = %q, want %q", rotateEvent.InvitationID, id)
	}
	if rotateEvent.ExpiresAt <= 0 {
		t.Fatalf("invitation.rotate expiresAt = %d, want positive timestamp", rotateEvent.ExpiresAt)
	}

	_, revokeLogs := client.request(t, http.MethodDelete, path, "", http.StatusNoContent, 1)

	revokeLog := &revokeLogs[0]
	atomicAssertLog(t, revokeLog, admin.ID, "invitation.revoke", resource, http.StatusNoContent)
	atomicAssertPrivate(
		t,
		revokeLog.ExtraJSON,
		atomicInvitationEmail,
		originalToken,
		token,
		rotatedToken,
	)

	revokeEvent := atomicDecode[atomicInvitationEvent](t, revokeLog.ExtraJSON)
	if revokeEvent.InvitationID != id {
		t.Fatalf("invitation.revoke invitationId = %q, want %q", revokeEvent.InvitationID, id)
	}
	if revoked := atomicReadInvitation(t, svc, id); revoked.Status != InvitationRevoked || !revoked.RevokedAt.Valid {
		t.Fatalf("successful revocation left invitation non-revoked: %+v", revoked)
	}
}

func atomicAssertEmptyAccountState(t *testing.T, svc *Service) {
	t.Helper()

	atomicCountUsers(t, svc, 0)
	atomicCount(t, svc, 0, `SELECT COUNT(*) FROM auth_sessions`)
	atomicCount(t, svc, 0, `SELECT COUNT(*) FROM user_audit_logs`)
}

func atomicAssertSignupOpen(t *testing.T, svc *Service, want bool) {
	t.Helper()

	if got := svc.SignupOpen(t.Context()); got != want {
		t.Fatalf("SignupOpen = %t, want %t", got, want)
	}
}

func TestSignupAndSignupSettingsAtomicAudit(t *testing.T) {
	t.Run("self-service signup", func(t *testing.T) {
		const (
			email = "signup@example.test"
			peer  = "192.0.2.20:4200"
		)

		svc := newSignupService(t, SignupConfig{Open: true}, "")
		atomicRejectAudit(t, svc, "", "")

		challenge := fetchChallenge(t, svc, peer)
		nonce := solveSignupChallenge(t, challenge)
		body := signupBody(email, testSignupPassword, challenge, nonce)

		failed := signupCall(svc, http.MethodPost, atomicSignupPath+"/account", body, peer)

		atomicAssertStatus(t, failed, http.StatusInternalServerError)
		atomicAssertNoSession(t, failed)
		atomicAssertEmptyAccountState(t, svc)
		atomicCount(t, svc, 0, `SELECT COUNT(*) FROM dashboard_signups`)
		atomicCount(t, svc, 0, `SELECT COUNT(*) FROM dashboard_signup_events`)

		atomicAllowAudit(t, svc)

		before := auditActions(t, svc)
		rec := signUp(t, svc, email, peer)

		atomicAssertStatus(t, rec, http.StatusCreated)
		atomicCountUsers(t, svc, 1)

		user := atomicUserByEmail(t, svc, email)
		atomicAssertSignupRows(t, svc, user.ID, 1)
		atomicAssertUser(t, svc, user.ID, RoleViewer, "active")

		logs := atomicNewLogs(t, svc, before, 1)
		entry := &logs[0]

		atomicAssertLog(t, entry, user.ID, "user.signup", atomicSignupPath, http.StatusCreated)
		atomicAssertPrivate(t, entry.ExtraJSON, email, "@", "email", testSignupPassword)

		event := atomicDecode[atomicAccountEvent](t, entry.ExtraJSON)
		if event.TargetUserID != user.ID || event.Role != RoleViewer {
			t.Fatalf(
				"user.signup event has targetUserId %q and role %q, want %q and %q",
				event.TargetUserID, event.Role, user.ID, RoleViewer,
			)
		}
	})

	t.Run("admin signup settings", func(t *testing.T) {
		svc := newSignupService(t, SignupConfig{Open: true}, "")
		admin := newTestUser(t, svc, "admin@example.test", RoleAdmin, "active")
		client := newAtomicAdminClient(svc, admin)

		checkUnchanged := func(t *testing.T) {
			t.Helper()

			atomicAssertSignupOpen(t, svc, true)
			atomicCount(t, svc, 0, `SELECT COUNT(*) FROM dashboard_settings WHERE key = ?`, signupSettingOpen)
		}

		checkUnchanged(t)
		atomicRejectAudit(t, svc, "", "")

		client.request(
			t,
			http.MethodPut,
			atomicSettingsPath,
			atomicSettingsBody,
			http.StatusInternalServerError,
			0,
		)
		checkUnchanged(t)

		atomicAllowAudit(t, svc)

		// Verify both middleware and in-transaction actor session validation
		// reject a revoked admin session without mutating settings or auditing.
		revokedToken, err := svc.issueToken(admin)
		if err != nil {
			t.Fatalf("issueToken: %v", err)
		}
		revokedClaims, err := svc.ParseToken(revokedToken)
		if err != nil {
			t.Fatalf("ParseToken: %v", err)
		}
		if err = svc.store.RevokeSession(t.Context(), revokedClaims.ID); err != nil {
			t.Fatalf("RevokeSession: %v", err)
		}
		req := httptest.NewRequest(http.MethodPut, atomicSettingsPath, strings.NewReader(atomicSettingsBody))
		req.Header.Set("Authorization", "Bearer "+revokedToken)
		req.Header.Set("Content-Type", "application/json")
		client.serve(t, req, http.StatusUnauthorized, 0)
		checkUnchanged(t)

		before := auditActions(t, svc)
		if err = svc.store.SetSignupOpenAuthorized(
			t.Context(),
			AuthContext{UserID: admin.ID, SessionID: revokedClaims.ID},
			false,
			AuditOrigin{},
		); !errors.Is(err, errAdminSessionInvalid) {
			t.Fatalf("SetSignupOpenAuthorized(revoked session) error = %v, want errAdminSessionInvalid", err)
		}
		checkUnchanged(t)
		atomicNewLogs(t, svc, before, 0)

		_, logs := client.request(
			t,
			http.MethodPut,
			atomicSettingsPath,
			atomicSettingsBody,
			http.StatusOK,
			1,
		)

		atomicAssertSignupOpen(t, svc, false)
		atomicCount(t, svc, 1, `SELECT COUNT(*) FROM dashboard_settings WHERE key = ?`, signupSettingOpen)

		entry := &logs[0]
		atomicAssertLog(t, entry, admin.ID, "signup.settings", "signup.open=false", http.StatusOK)

		if !strings.Contains(entry.ExtraJSON, `"open":false`) {
			t.Fatalf(`signup.settings ExtraJSON = %q, want "open":false`, entry.ExtraJSON)
		}

		event := atomicDecode[struct {
			Open *bool `json:"open"`
		}](t, entry.ExtraJSON)
		if event.Open == nil || *event.Open {
			t.Fatalf("signup.settings event = %+v, want open=false", event)
		}
	})
}

func TestBootstrapRegisterAtomicAuditAndRetry(t *testing.T) {
	const email = "first@example.test"

	svc := newBootstrapService(t, true)
	atomicRejectAudit(t, svc, "", "")

	failed := postRegister(svc, email)

	atomicAssertStatus(t, failed, http.StatusInternalServerError)
	atomicAssertNoSession(t, failed)
	atomicAssertEmptyAccountState(t, svc)

	atomicAllowAudit(t, svc)

	before := auditActions(t, svc)
	rec := postRegister(svc, email)

	atomicAssertStatus(t, rec, http.StatusOK)
	atomicCountUsers(t, svc, 1)

	user := atomicUserByEmail(t, svc, email)
	atomicAssertUser(t, svc, user.ID, RoleAdmin, "active")

	logs := atomicNewLogs(t, svc, before, 1)
	entry := &logs[0]

	atomicAssertLog(t, entry, "", "user.bootstrap", atomicBootstrapPath, http.StatusOK)
	atomicAssertPrivate(t, entry.ExtraJSON, email, "@", "email", "password", "secret-password")

	event := atomicDecode[atomicAccountEvent](t, entry.ExtraJSON)
	if event.TargetUserID != user.ID || event.Role != RoleAdmin {
		t.Fatalf(
			"user.bootstrap event has targetUserId %q and role %q, want %q and %q",
			event.TargetUserID, event.Role, user.ID, RoleAdmin,
		)
	}

	// Restrict bootstrap metadata to the two expected keys so that even
	// a credential placed under an unexpected key is detected.
	fields := atomicDecode[map[string]json.RawMessage](t, entry.ExtraJSON)
	if len(fields) != 2 || fields["targetUserId"] == nil || fields["role"] == nil {
		t.Fatalf("bootstrap audit metadata contains unexpected fields: %s", entry.ExtraJSON)
	}
}

func atomicAssertNoOIDCAction(t *testing.T, svc *Service, action string) {
	t.Helper()

	atomicCount(
		t,
		svc,
		0,
		`SELECT COUNT(*) FROM user_audit_logs WHERE action = ?`,
		action,
	)
}

func atomicSetLastLogin(t *testing.T, svc *Service, id string) {
	t.Helper()

	atomicExec(
		t,
		svc,
		`UPDATE users SET last_login_at = ? WHERE id = ?`,
		atomicLastLogin,
		id,
	)
	atomicAssertLastLogin(t, svc, id)
}

func atomicAssertLastLogin(t *testing.T, svc *Service, id string) {
	t.Helper()

	got := atomicValue[int64](
		t,
		svc,
		`SELECT last_login_at FROM users WHERE id = ?`,
		id,
	)
	if got != atomicLastLogin {
		t.Fatalf("last_login_at = %d, want %d", got, atomicLastLogin)
	}
}

func atomicOIDCRollback(
	t *testing.T,
	initialRole, claimRole, outcome string,
) {
	t.Helper()

	const email = "ada@example.com"

	idp := newFakeIdP(t)
	svc := newOIDCService(t, idp, nil)
	user := newTestUser(t, svc, email, initialRole, "active")

	atomicSetLastLogin(t, svc, user.ID)

	action := "auth.oidc." + outcome
	atomicRejectAudit(t, svc, action, "")

	rec := signIn(t, idp, svc, "/", func(claims jwt.MapClaims) {
		claims["app_role"] = claimRole
	})

	refusedWith(t, rec, "error")
	atomicCountUsers(t, svc, 1)
	atomicAssertUser(t, svc, user.ID, initialRole, "active")
	atomicAssertLastLogin(t, svc, user.ID)
	atomicAssertNoOIDCAction(t, svc, action)
	atomicCount(t, svc, 1, `SELECT COUNT(*) FROM user_audit_logs WHERE action = ? AND status_code = ?`, "auth.oidc.error", http.StatusInternalServerError)

	if got := userRole(t, svc, email); got != initialRole {
		t.Fatalf("OIDC rollback left role %q, want %q", got, initialRole)
	}
}

func TestOIDCAccountSyncAtomicAudit(t *testing.T) {
	const email = "ada@example.com"

	t.Run("created rollback", func(t *testing.T) {
		idp := newFakeIdP(t)
		svc := newOIDCService(t, idp, nil)

		atomicRejectAudit(t, svc, "auth.oidc.created", "")

		rec := signIn(t, idp, svc, "/", func(claims jwt.MapClaims) {
			claims["app_role"] = "user"
		})

		refusedWith(t, rec, "error")
		atomicCountUsers(t, svc, 0)
		atomicAssertNoOIDCAction(t, svc, "auth.oidc.created")
		atomicCount(t, svc, 1, `SELECT COUNT(*) FROM user_audit_logs WHERE action = ? AND user_id IS NULL AND status_code = ?`, "auth.oidc.error", http.StatusInternalServerError)
	})

	t.Run("role_synced rollback", func(t *testing.T) {
		atomicOIDCRollback(t, RoleRead, "admin", "role_synced")
	})

	t.Run("linked rollback", func(t *testing.T) {
		atomicOIDCRollback(t, RoleViewer, "user", "linked")
	})

	t.Run("success atomic audit and privacy", func(t *testing.T) {
		idp := newFakeIdP(t)
		svc := newOIDCService(t, idp, nil)

		steps := []struct {
			outcome      string
			claimRole    string
			role         string
			previousRole string
		}{
			{
				outcome:   "created",
				claimRole: "user",
				role:      RoleViewer,
			},
			{
				outcome:      "role_synced",
				claimRole:    "admin",
				role:         RoleAdmin,
				previousRole: RoleViewer,
			},
			{
				outcome:   "linked",
				claimRole: "admin",
				role:      RoleAdmin,
			},
		}

		var userID string

		for _, step := range steps {
			t.Run(step.outcome, func(t *testing.T) {
				before := auditActions(t, svc)

				rec := signIn(t, idp, svc, "/", func(claims jwt.MapClaims) {
					claims["app_role"] = step.claimRole
				})

				cookie := sessionCookie(rec)
				if cookie == nil || cookie.Value == "" {
					t.Fatalf("successful OIDC %s issued no session cookie", step.outcome)
				}

				atomicCountUsers(t, svc, 1)

				user := atomicUserByEmail(t, svc, email)
				if userID == "" {
					userID = user.ID
				}
				if user.ID != userID {
					t.Fatalf("OIDC account ID changed from %q to %q", userID, user.ID)
				}

				if got := userRole(t, svc, email); got != step.role {
					t.Fatalf("OIDC user role = %q, want %q", got, step.role)
				}

				logs := atomicNewLogs(t, svc, before, 1)
				entry := &logs[0]

				atomicAssertLog(
					t,
					entry,
					user.ID,
					"auth.oidc."+step.outcome,
					atomicOIDCPath,
					http.StatusOK,
				)
				atomicAssertPrivate(
					t,
					entry.ExtraJSON+entry.Path+entry.Resource,
					email,
					testClientSecret,
				)

				event := atomicDecode[atomicOIDCEvent](t, entry.ExtraJSON)
				if event.Outcome != step.outcome {
					t.Fatalf("OIDC audit outcome = %q, want %q", event.Outcome, step.outcome)
				}
				if event.Role != step.role {
					t.Fatalf("OIDC audit role = %q, want %q", event.Role, step.role)
				}
				if event.Domain != "example.com" {
					t.Fatalf("OIDC audit domain = %q, want example.com", event.Domain)
				}
				if step.outcome == "role_synced" {
					if event.PreviousRole != step.previousRole {
						t.Fatalf(
							"OIDC audit previousRole = %q, want %q",
							event.PreviousRole, step.previousRole,
						)
					}
				} else if event.PreviousRole != "" {
					t.Fatalf(
						"OIDC audit previousRole = %q for outcome %q, want empty",
						event.PreviousRole, step.outcome,
					)
				}
			})
		}
	})
}

func TestBusinessWriteRaiseIgnoreRollsBackWithoutAudit(t *testing.T) {
	const (
		peer             = "192.0.2.10:12345"
		ignoreUserInsert = `CREATE TRIGGER ignore_user_insert
			BEFORE INSERT ON users
			BEGIN SELECT RAISE(IGNORE); END;`
	)

	newAdminClient := func(t *testing.T, svc *Service) *atomicAdminClient {
		t.Helper()

		actor := newTestUser(t, svc, "admin@example.test", RoleAdmin, "active")
		return newAtomicAdminClient(svc, actor)
	}

	assertAccountRollback := func(t *testing.T, svc *Service, rec *httptest.ResponseRecorder) {
		t.Helper()

		atomicAssertStatus(t, rec, http.StatusInternalServerError)
		atomicAssertNoSession(t, rec)
		atomicAssertEmptyAccountState(t, svc)
	}

	t.Run("signup settings insert ignored", func(t *testing.T) {
		svc := newSignupService(t, SignupConfig{Open: true}, "")
		client := newAdminClient(t, svc)
		atomicAssertSignupOpen(t, svc, true)

		atomicExec(t, svc, `CREATE TRIGGER ignore_settings_insert
			BEFORE INSERT ON dashboard_settings
			BEGIN SELECT RAISE(IGNORE); END;`)

		client.request(t, http.MethodPut, atomicSettingsPath, atomicSettingsBody, http.StatusInternalServerError, 0)

		atomicCount(t, svc, 0, `SELECT COUNT(*) FROM dashboard_settings`)
		atomicAssertSignupOpen(t, svc, true)
	})

	t.Run("signup settings update ignored and idempotent update", func(t *testing.T) {
		svc := newSignupService(t, SignupConfig{Open: true}, "")
		client := newAdminClient(t, svc)

		client.request(t, http.MethodPut, atomicSettingsPath, atomicSettingsBody, http.StatusOK, 1)
		atomicAssertSignupOpen(t, svc, false)

		atomicExec(t, svc, `CREATE TRIGGER ignore_settings_update
			BEFORE UPDATE ON dashboard_settings
			BEGIN SELECT RAISE(IGNORE); END;`)

		client.request(t, http.MethodPut, atomicSettingsPath, `{"open":true}`, http.StatusInternalServerError, 0)

		atomicCount(t, svc, 1, `SELECT COUNT(*) FROM dashboard_settings`)
		atomicAssertSignupOpen(t, svc, false)

		atomicExec(t, svc, `DROP TRIGGER ignore_settings_update`)

		// SQLite must report one affected row even when the value is unchanged.
		client.request(t, http.MethodPut, atomicSettingsPath, atomicSettingsBody, http.StatusOK, 1)

		atomicCount(t, svc, 1, `SELECT COUNT(*) FROM dashboard_settings`)
		atomicAssertSignupOpen(t, svc, false)
	})

	t.Run("bootstrap user insert ignored", func(t *testing.T) {
		svc := newBootstrapService(t, true)
		atomicExec(t, svc, ignoreUserInsert)

		rec := postRegister(svc, "bootstrap@example.test")

		assertAccountRollback(t, svc, rec)
	})

	for _, tc := range []struct {
		name    string
		trigger string
	}{
		{
			name: "self-service signup event insert ignored",
			trigger: `CREATE TRIGGER ignore_signup_event_insert
				BEFORE INSERT ON dashboard_signup_events
				BEGIN SELECT RAISE(IGNORE); END;`,
		},
		{
			name: "self-service signup membership insert ignored",
			trigger: `CREATE TRIGGER ignore_signup_membership_insert
				BEFORE INSERT ON dashboard_signups
				BEGIN SELECT RAISE(IGNORE); END;`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			svc := newSignupService(t, SignupConfig{Open: true}, "")
			challenge := fetchChallenge(t, svc, peer)
			nonce := solveSignupChallenge(t, challenge)
			body := signupBody("signup@example.test", testSignupPassword, challenge, nonce)

			atomicExec(t, svc, tc.trigger)
			rec := signupCall(svc, http.MethodPost, atomicSignupPath+"/account", body, peer)

			assertAccountRollback(t, svc, rec)
			atomicCount(t, svc, 0, `SELECT COUNT(*) FROM dashboard_signups`)
			atomicCount(t, svc, 0, `SELECT COUNT(*) FROM dashboard_signup_events`)
		})
	}

	t.Run("bulk signup membership delete ignored", func(t *testing.T) {
		svc := newSignupService(t, SignupConfig{Open: true}, "")
		client := newAdminClient(t, svc)
		user := atomicCreateSignup(t, svc, "signup@example.test", peer)
		body := atomicSignupDeleteBody(t, user.ID)

		atomicExec(t, svc, `CREATE TRIGGER ignore_signup_membership_delete
			BEFORE DELETE ON dashboard_signups
			BEGIN SELECT RAISE(IGNORE); END;`)

		client.request(t, http.MethodDelete, atomicSignupsPath, body, http.StatusInternalServerError, 0)

		atomicAssertSignupRows(t, svc, user.ID, 1)
	})

	t.Run("invitation insert ignored", func(t *testing.T) {
		svc := newTestAuthService(t)
		client := newAdminClient(t, svc)

		atomicExec(t, svc, `CREATE TRIGGER ignore_invitation_insert
			BEFORE INSERT ON dashboard_invitations
			BEGIN SELECT RAISE(IGNORE); END;`)

		client.request(t, http.MethodPost, atomicInvitationsPath, atomicInvitationBody, http.StatusInternalServerError, 0)

		atomicCount(t, svc, 0, `SELECT COUNT(*) FROM dashboard_invitations`)
	})

	t.Run("personal invitation auto-revoke update ignored", func(t *testing.T) {
		svc := newTestAuthService(t)
		client := newAdminClient(t, svc)
		id, _ := atomicCreateInvitation(t, client)
		original := atomicReadInvitation(t, svc, id)

		atomicExec(t, svc, `CREATE TRIGGER ignore_invitation_revoke
			BEFORE UPDATE ON dashboard_invitations
			BEGIN SELECT RAISE(IGNORE); END;`)

		client.request(t, http.MethodPost, atomicInvitationsPath, atomicInvitationBody, http.StatusInternalServerError, 0)

		atomicCount(t, svc, 1, `SELECT COUNT(*) FROM dashboard_invitations`)
		atomicAssertPendingInvitation(t, svc, id, original)
	})

	t.Run("OIDC new user insert ignored", func(t *testing.T) {
		idp := newFakeIdP(t)
		svc := newOIDCService(t, idp, nil)
		atomicExec(t, svc, ignoreUserInsert)

		rec := signIn(t, idp, svc, "/", func(claims jwt.MapClaims) {
			claims["app_role"] = "user"
		})

		refusedWith(t, rec, "error")
		atomicAssertNoSession(t, rec)
		atomicCountUsers(t, svc, 0)
		atomicAssertNoOIDCAction(t, svc, "auth.oidc.created")
	})

	t.Run("ErrAuditWrite precedence in writeSignupFailure", func(t *testing.T) {
		rec := httptest.NewRecorder()

		writeSignupFailure(rec, errors.Join(ErrAuditWrite, ErrSignupEmailTaken))

		atomicAssertStatus(t, rec, http.StatusInternalServerError)
	})
}
