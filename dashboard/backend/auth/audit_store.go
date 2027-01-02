package auth

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
)

type AuditLog struct {
	ID         int64  `json:"id"`
	UserID     string `json:"userId"`
	Action     string `json:"action"`
	Resource   string `json:"resource"`
	Method     string `json:"method"`
	Path       string `json:"path"`
	IP         string `json:"ip"`
	UserAgent  string `json:"userAgent"`
	StatusCode int    `json:"statusCode"`
	CreatedAt  int64  `json:"createdAt"`
	ExtraJSON  string `json:"extraJson,omitempty"`
}

// AuditOrigin carries the HTTP request metadata recorded alongside a mutation.
type AuditOrigin struct {
	Method    string
	Path      string
	IP        string
	UserAgent string
}

type auditExtra struct {
	TargetUserID string `json:"targetUserId,omitempty"`
	Role         string `json:"role,omitempty"`
	Status       string `json:"status,omitempty"`
	InvitationID string `json:"invitationId,omitempty"`
	Open         *bool  `json:"open,omitempty"`
	Outcome      string `json:"outcome,omitempty"`
	Domain       string `json:"domain,omitempty"`
}

type authExecer interface {
	ExecContext(context.Context, string, ...any) (sql.Result, error)
}

func (s *Store) AddAuditLog(ctx context.Context, logRow AuditLog) error {
	return insertAuditLog(ctx, s.db, logRow)
}

func insertAuditLog(ctx context.Context, q authExecer, logRow AuditLog) error {
	createdAt := logRow.CreatedAt
	if createdAt <= 0 {
		createdAt = nowUnix()
	}
	res, err := q.ExecContext(ctx, `
		INSERT INTO user_audit_logs(user_id, action, resource, method, path, ip, user_agent, status_code, created_at, extra_json)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		nilOrString(logRow.UserID), logRow.Action, logRow.Resource, logRow.Method, logRow.Path, logRow.IP, logRow.UserAgent, logRow.StatusCode, createdAt, logRow.ExtraJSON)
	if err != nil {
		return err
	}
	affected, err := res.RowsAffected()
	if err != nil {
		return err
	}
	if affected != 1 {
		return fmt.Errorf("audit insert affected %d rows, want 1", affected)
	}
	return nil
}

func auditTx(ctx context.Context, tx *sql.Tx, origin AuditOrigin, row AuditLog, extra auditExtra) error {
	data, err := json.Marshal(extra)
	if err != nil {
		return err
	}
	row.Method = origin.Method
	row.Path, _, _ = strings.Cut(origin.Path, "?")
	row.IP = origin.IP
	row.UserAgent = origin.UserAgent
	if row.StatusCode == 0 {
		row.StatusCode = http.StatusOK
	}
	row.ExtraJSON = string(data)
	return insertAuditLog(ctx, tx, row)
}

func auditAdminTx(
	ctx context.Context,
	tx *sql.Tx,
	actor *AuthContext,
	origin AuditOrigin,
	action, resource string,
	extra auditExtra,
) error {
	if actor == nil {
		return nil
	}
	return auditTx(ctx, tx, origin, AuditLog{
		UserID:   actor.UserID,
		Action:   action,
		Resource: resource,
	}, extra)
}

func (s *Store) ListAuditLogs(ctx context.Context, userID, action, resource string, limit, offset int) ([]AuditLog, error) {
	if limit <= 0 || limit > 200 {
		limit = defaultPageSize
	}
	logs, _, err := s.QueryAuditLogs(ctx, AuditLogListOptions{
		UserID:   userID,
		Action:   action,
		Resource: resource,
		Sort:     "id",
		Order:    "desc",
		Limit:    limit,
		Offset:   offset,
	})
	return logs, err
}

func nilOrString(v string) interface{} {
	if v == "" {
		return nil
	}
	return v
}
