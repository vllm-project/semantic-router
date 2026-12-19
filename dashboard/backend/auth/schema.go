package auth

import (
	"database/sql"
	"fmt"
	"strings"
)

const (
	RoleAdmin = "admin"
	RoleWrite = "write"
	RoleRead  = "read"
	// RoleViewer only looks: no inference, tools, feedback or request
	// content, though it may preview a route. Every self-service sign-up gets
	// it.
	RoleViewer = "viewer"
)

const (
	legacyRoleSuperAdmin = "super_admin"
	legacyRoleOperator   = "operator"
	legacyRoleUser       = "user"
	legacyRoleReadonly   = "readonly"
)

const (
	PermUsersManage = "users.manage"
	PermUsersView   = "users.view"
	PermSessionRead = "session.read"
	PermConfigRead  = "config.read"
	//nolint:gosec // G101: this is a permission identifier, not a credential.
	PermConfigSecretsRead = "config.secrets.read"
	PermConfigWrite       = "config.write"
	PermConfigDeploy      = "config.deploy"
	PermEvalRead          = "evaluation.read"
	PermEvalWrite         = "evaluation.write"
	PermEvalRun           = "evaluation.run"
	PermTopologyRead      = "topology.read"
	PermLogsRead          = "logs.read"
	PermMcpRead           = "mcp.read"
	PermMcpManage         = "mcp.manage"
	PermToolsUse          = "tools.use"
	PermMlPipeline        = "mlpipeline.manage"
	PermFeedbackSubmit    = "feedback.submit"
	PermReplayRead        = "replay.read"
	PermInferenceRun      = "inference.run"
	// PermPlaygroundProtected lets an admin use server-held client keys for chat.
	PermPlaygroundProtected = "playground.protected.run"
	// PermRequestContentRead lets a principal see what requests carried:
	// prompts, responses, tool arguments and results, and log or trace lines
	// that may quote them. Without it every API answers with that text removed
	// or refuses.
	PermRequestContentRead = "requests.content.read"
	// PermRoutingPreview lets a principal ask the Router which decision,
	// signals and model a prompt would get. A preview evaluates signals but
	// calls no model to answer, so it does not need PermInferenceRun.
	PermRoutingPreview = "routing.preview"
)

var DefaultRolePermissions = map[string][]string{
	RoleAdmin:  {PermUsersManage, PermUsersView, PermSessionRead, PermConfigRead, PermConfigSecretsRead, PermConfigWrite, PermConfigDeploy, PermEvalRead, PermEvalWrite, PermEvalRun, PermTopologyRead, PermLogsRead, PermMcpRead, PermMcpManage, PermToolsUse, PermMlPipeline, PermFeedbackSubmit, PermReplayRead, PermInferenceRun, PermPlaygroundProtected, PermRequestContentRead, PermRoutingPreview},
	RoleWrite:  {PermSessionRead, PermConfigRead, PermConfigWrite, PermConfigDeploy, PermEvalRead, PermEvalWrite, PermEvalRun, PermTopologyRead, PermLogsRead, PermMcpRead, PermMcpManage, PermToolsUse, PermMlPipeline, PermFeedbackSubmit, PermReplayRead, PermInferenceRun, PermRequestContentRead, PermRoutingPreview},
	RoleRead:   {PermSessionRead, PermConfigRead, PermEvalRead, PermTopologyRead, PermMcpRead, PermToolsUse, PermFeedbackSubmit, PermReplayRead, PermInferenceRun, PermRoutingPreview},
	RoleViewer: {PermSessionRead, PermConfigRead, PermTopologyRead, PermReplayRead, PermRoutingPreview},
}

var SupportedRoles = []string{RoleAdmin, RoleWrite, RoleRead, RoleViewer}

var legacyRoleAliases = map[string]string{
	legacyRoleSuperAdmin: RoleAdmin,
	legacyRoleOperator:   RoleWrite,
	legacyRoleUser:       RoleRead,
	legacyRoleReadonly:   RoleRead,
}

var AllPermissions = []string{
	PermUsersManage, PermUsersView, PermSessionRead, PermConfigRead, PermConfigSecretsRead, PermConfigWrite, PermConfigDeploy,
	PermEvalRead, PermEvalWrite, PermEvalRun, PermTopologyRead, PermLogsRead,
	PermMcpRead, PermMcpManage, PermToolsUse, PermMlPipeline,
	PermFeedbackSubmit, PermReplayRead, PermInferenceRun, PermPlaygroundProtected, PermRequestContentRead, PermRoutingPreview,
}

// ErrInvalidRole is returned by normalizeRole when the supplied role string is
// not a recognized role. It is a sentinel so callers can distinguish a
// client-supplied bad role from a store error.
var ErrInvalidRole = fmt.Errorf("role must be one of %s, %s, %s, %s", RoleAdmin, RoleWrite, RoleRead, RoleViewer)

func normalizeRole(raw string) (string, error) {
	role := strings.ToLower(strings.TrimSpace(raw))
	if role == "" {
		return "", nil
	}
	if aliased, ok := legacyRoleAliases[role]; ok {
		role = aliased
	}

	switch role {
	case RoleAdmin, RoleWrite, RoleRead, RoleViewer:
		return role, nil
	default:
		return "", ErrInvalidRole
	}
}

func canonicalRole(raw string) string {
	role, err := normalizeRole(raw)
	if err != nil || role == "" {
		return strings.ToLower(strings.TrimSpace(raw))
	}
	return role
}

type User struct {
	ID          string   `json:"id"`
	Email       string   `json:"email"`
	Name        string   `json:"name"`
	Role        string   `json:"role"`
	Status      string   `json:"status"`
	CreatedAt   int64    `json:"createdAt"`
	UpdatedAt   int64    `json:"updatedAt"`
	LastLoginAt *int64   `json:"lastLoginAt,omitempty"`
	Permissions []string `json:"permissions,omitempty"`
}

func scanUser(row *sql.Row) (*User, error) {
	u := &User{}
	var lastLogin sql.NullInt64
	if err := row.Scan(&u.ID, &u.Email, &u.Name, &u.Role, &u.Status, &u.CreatedAt, &u.UpdatedAt, &lastLogin); err != nil {
		return nil, err
	}
	u.Role = canonicalRole(u.Role)
	if lastLogin.Valid {
		t := lastLogin.Int64
		u.LastLoginAt = &t
	}
	return u, nil
}

func scanUserRows(rows *sql.Rows) (*User, error) {
	u := &User{}
	var lastLogin sql.NullInt64
	if err := rows.Scan(&u.ID, &u.Email, &u.Name, &u.Role, &u.Status, &u.CreatedAt, &u.UpdatedAt, &lastLogin); err != nil {
		return nil, err
	}
	u.Role = canonicalRole(u.Role)
	if lastLogin.Valid {
		t := lastLogin.Int64
		u.LastLoginAt = &t
	}
	return u, nil
}

const createUsersSchema = `
CREATE TABLE IF NOT EXISTS users (
  id TEXT PRIMARY KEY,
  email TEXT NOT NULL UNIQUE,
  name TEXT NOT NULL,
  password_hash TEXT NOT NULL,
  role TEXT NOT NULL DEFAULT 'read',
  status TEXT NOT NULL DEFAULT 'active',
  created_at INTEGER NOT NULL,
  updated_at INTEGER NOT NULL,
  last_login_at INTEGER
);

CREATE TABLE IF NOT EXISTS role_permissions (
  role TEXT NOT NULL,
  permission_key TEXT NOT NULL,
  allowed INTEGER NOT NULL DEFAULT 1,
  PRIMARY KEY (role, permission_key)
);

CREATE TABLE IF NOT EXISTS user_permissions (
  user_id TEXT NOT NULL,
  permission_key TEXT NOT NULL,
  allowed INTEGER NOT NULL DEFAULT 1,
  PRIMARY KEY (user_id, permission_key),
  FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS user_audit_logs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id TEXT,
  action TEXT NOT NULL,
  resource TEXT NOT NULL,
  method TEXT,
  path TEXT,
  ip TEXT,
  user_agent TEXT,
  status_code INTEGER,
  created_at INTEGER NOT NULL,
  extra_json TEXT,
  FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS auth_sessions (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  issued_at INTEGER NOT NULL,
  expires_at INTEGER NOT NULL,
  revoked_at INTEGER,
  FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);

-- One row per committed credential lifecycle request, kept for the retry
-- window. It holds no password, hash, token or request body.
CREATE TABLE IF NOT EXISTS credential_lifecycle_requests (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  idem_key TEXT NOT NULL UNIQUE,
  actor_id TEXT NOT NULL,
  target_id TEXT NOT NULL,
  action TEXT NOT NULL,
  result_status INTEGER NOT NULL,
  created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS playground_feedback_replays (
  replay_id TEXT PRIMARY KEY,
  session_id TEXT NOT NULL,
  target_ref TEXT NOT NULL,
  idempotency_key TEXT NOT NULL,
  state TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  completed_at INTEGER,
  claimed_at INTEGER,
  expires_at INTEGER NOT NULL,
  FOREIGN KEY(session_id) REFERENCES auth_sessions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS dashboard_invitations (
  id TEXT PRIMARY KEY,
  email TEXT NOT NULL,
  name TEXT NOT NULL,
  role TEXT NOT NULL,
  kind TEXT NOT NULL DEFAULT 'personal',
  max_uses INTEGER NOT NULL DEFAULT 1,
  used_count INTEGER NOT NULL DEFAULT 0,
  token_digest TEXT NOT NULL UNIQUE,
  status TEXT NOT NULL DEFAULT 'pending',
  expires_at INTEGER NOT NULL,
  accepted_at INTEGER,
  revoked_at INTEGER,
  created_at INTEGER NOT NULL,
  created_by TEXT NOT NULL,
  FOREIGN KEY(created_by) REFERENCES users(id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS dashboard_signups (
  user_id TEXT PRIMARY KEY,
  network_hash TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS dashboard_signup_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  network_hash TEXT NOT NULL,
  created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS dashboard_settings (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL,
  updated_at INTEGER NOT NULL,
  updated_by TEXT
);

CREATE INDEX IF NOT EXISTS idx_dashboard_signups_created_at ON dashboard_signups(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_dashboard_signup_events_network ON dashboard_signup_events(network_hash, created_at);
CREATE INDEX IF NOT EXISTS idx_dashboard_signup_events_created_at ON dashboard_signup_events(created_at);
CREATE INDEX IF NOT EXISTS idx_auth_sessions_user_id ON auth_sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_auth_sessions_expires_at ON auth_sessions(expires_at);
CREATE INDEX IF NOT EXISTS idx_auth_sessions_revoked_at ON auth_sessions(revoked_at);
CREATE INDEX IF NOT EXISTS idx_credential_lifecycle_requests_created_at ON credential_lifecycle_requests(created_at);
CREATE INDEX IF NOT EXISTS idx_playground_feedback_session_claimed ON playground_feedback_replays(session_id, claimed_at);
CREATE INDEX IF NOT EXISTS idx_playground_feedback_expires_at ON playground_feedback_replays(expires_at);
CREATE INDEX IF NOT EXISTS idx_dashboard_invitations_email ON dashboard_invitations(email);
CREATE INDEX IF NOT EXISTS idx_dashboard_invitations_status_created_at ON dashboard_invitations(status, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_users_status_created_at ON users(status, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_users_role ON users(role);
CREATE INDEX IF NOT EXISTS idx_user_audit_logs_created_at ON user_audit_logs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_user_audit_logs_user_id ON user_audit_logs(user_id);
CREATE INDEX IF NOT EXISTS idx_user_audit_logs_user_created_at ON user_audit_logs(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_user_audit_logs_action_created_at ON user_audit_logs(action, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_user_audit_logs_resource_created_at ON user_audit_logs(resource, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_user_audit_logs_status_created_at ON user_audit_logs(status_code, created_at DESC);
`
