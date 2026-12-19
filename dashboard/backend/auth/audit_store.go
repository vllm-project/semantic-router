package auth

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"net/http"
)

// ErrAuditWrite indicates that an audit event could not be persisted.
var ErrAuditWrite = errors.New("audit log write failed")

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

// AuditOrigin captures the request metadata associated with a mutation.
type AuditOrigin struct {
	Method    string
	Path      string
	IP        string
	UserAgent string
}

func auditOriginFromRequest(r *http.Request) AuditOrigin {
	if r == nil {
		return AuditOrigin{}
	}

	origin := AuditOrigin{
		Method:    r.Method,
		IP:        r.RemoteAddr,
		UserAgent: r.UserAgent(),
	}
	if r.URL != nil {
		origin.Path = r.URL.Path
	}

	return origin
}

type auditLogExecer interface {
	ExecContext(context.Context, string, ...any) (sql.Result, error)
}

func insertAuditLog(ctx context.Context, exec auditLogExecer, logRow AuditLog) error {
	createdAt := logRow.CreatedAt
	if createdAt <= 0 {
		createdAt = nowUnix()
	}

	res, err := exec.ExecContext(ctx, `
		INSERT INTO user_audit_logs(user_id, action, resource, method, path, ip, user_agent, status_code, created_at, extra_json)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		nilOrString(logRow.UserID),
		logRow.Action,
		logRow.Resource,
		logRow.Method,
		logRow.Path,
		logRow.IP,
		logRow.UserAgent,
		logRow.StatusCode,
		createdAt,
		logRow.ExtraJSON,
	)
	if err != nil {
		return fmt.Errorf("%w: %w", ErrAuditWrite, err)
	}

	// SQLite triggers using RAISE(IGNORE) can suppress an insert without
	// returning an execution error.
	affected, err := res.RowsAffected()
	if err != nil {
		return fmt.Errorf("%w: read affected rows: %w", ErrAuditWrite, err)
	}
	if affected != 1 {
		return fmt.Errorf("%w: expected 1 inserted row, got %d", ErrAuditWrite, affected)
	}

	return nil
}

// AddAuditLog persists an audit event outside a mutation transaction.
func (s *Store) AddAuditLog(ctx context.Context, logRow AuditLog) error {
	return insertAuditLog(ctx, s.db, logRow)
}

func insertAuditLogTx(ctx context.Context, tx *sql.Tx, logRow AuditLog) error {
	return insertAuditLog(ctx, tx, logRow)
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
