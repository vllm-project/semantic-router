package auth

import (
	"context"
	"database/sql"
	"errors"
	"strconv"
	"strings"
	"time"

	"github.com/google/uuid"
)

// signupEventRetention keeps limit events past the longest window, a day.
const signupEventRetention = 48 * time.Hour

// Setting reads one runtime setting an admin changed.
func (s *Store) Setting(ctx context.Context, key string) (string, bool, error) {
	var value string
	err := s.db.QueryRowContext(ctx, `SELECT value FROM dashboard_settings WHERE key = ?`, key).Scan(&value)
	if errors.Is(err, sql.ErrNoRows) {
		return "", false, nil
	}
	return value, err == nil, err
}

// PutSetting records an admin's runtime setting.
func (s *Store) PutSetting(ctx context.Context, key, value, actorID string) error {
	return putSetting(ctx, s.db, nowUnix(), key, value, actorID)
}

func putSetting(ctx context.Context, q authExecer, now int64, key, value, actorID string) error {
	_, err := q.ExecContext(ctx, `INSERT INTO dashboard_settings(key, value, updated_at, updated_by) VALUES(?,?,?,?)
ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at, updated_by = excluded.updated_by`,
		key, value, now, actorID)
	return err
}

// SetSignupOpenAuthorized updates the runtime sign-up toggle and writes its
// audit record in one authorized transaction.
func (s *Store) SetSignupOpenAuthorized(ctx context.Context, actor AuthContext, open bool, origin AuditOrigin) error {
	return s.withAdminMutation(ctx, &actor, func(tx *sql.Tx) error {
		now := nowUnix()
		value := strconv.FormatBool(open)
		if writeErr := putSetting(ctx, tx, now, signupSettingOpen, value, actor.UserID); writeErr != nil {
			return writeErr
		}
		return auditTx(ctx, tx, origin, AuditLog{
			UserID:    actor.UserID,
			Action:    "signup.settings",
			Resource:  "signup.open=" + value,
			CreatedAt: now,
		}, auditExtra{Open: &open})
	})
}

// CheckSignupLimits refuses a sign-up past the network's hourly or daily
// limit or past the day's limit for everyone. Deleting an account does not
// give its sign-up back: the events outlive the accounts.
func (s *Store) CheckSignupLimits(ctx context.Context, network string, now time.Time, config SignupConfig) error {
	if _, err := s.db.ExecContext(ctx, `DELETE FROM dashboard_signup_events WHERE created_at < ?`, now.Add(-signupEventRetention).Unix()); err != nil {
		return err
	}
	count := func(query string, args ...any) (int, error) {
		var n int
		err := s.db.QueryRowContext(ctx, query, args...).Scan(&n)
		return n, err
	}
	for _, limit := range []struct {
		max    int
		window time.Duration
	}{{config.PerNetworkHour, time.Hour}, {config.PerNetworkDay, 24 * time.Hour}} {
		if limit.max <= 0 {
			continue
		}
		n, err := count(`SELECT COUNT(*) FROM dashboard_signup_events WHERE network_hash = ? AND created_at >= ?`, network, now.Add(-limit.window).Unix())
		if err != nil {
			return err
		}
		if n >= limit.max {
			return ErrSignupNetworkLimit
		}
	}
	if config.DailyLimit > 0 {
		n, err := count(`SELECT COUNT(*) FROM dashboard_signup_events WHERE created_at >= ?`, now.Add(-24*time.Hour).Unix())
		if err != nil {
			return err
		}
		if n >= config.DailyLimit {
			return ErrSignupDailyLimit
		}
	}
	return nil
}

// CreateSignupUser creates a viewer with its sign-up record, limit event, and
// audit entry in one transaction.
func (s *Store) CreateSignupUser(ctx context.Context, email, name, hash, network string, now time.Time, origin AuditOrigin) (*User, error) {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return nil, err
	}
	defer func() { _ = tx.Rollback() }()
	var exists int
	if err = tx.QueryRowContext(ctx, `SELECT COUNT(*) FROM users WHERE email = ?`, email).Scan(&exists); err != nil {
		return nil, err
	}
	if exists > 0 {
		return nil, ErrSignupEmailTaken
	}
	id := uuid.NewString()
	createdAt := now.Unix()
	if _, err = tx.ExecContext(ctx, `INSERT INTO users(id, email, name, password_hash, role, status, created_at, updated_at)
		VALUES(?,?,?,?,?,?,?,?)`, id, email, name, hash, RoleViewer, defaultUserStatusActive, createdAt, createdAt); err != nil {
		if strings.Contains(strings.ToLower(err.Error()), "unique") {
			return nil, ErrSignupEmailTaken
		}
		return nil, err
	}
	if _, err = tx.ExecContext(ctx, `INSERT INTO dashboard_signups(user_id, network_hash, created_at) VALUES(?,?,?)`, id, network, createdAt); err != nil {
		return nil, err
	}
	if _, err = tx.ExecContext(ctx, `INSERT INTO dashboard_signup_events(network_hash, created_at) VALUES(?,?)`, network, createdAt); err != nil {
		return nil, err
	}
	if err = auditTx(ctx, tx, origin, AuditLog{
		UserID:    id,
		Action:    "user.signup",
		Resource:  "/api/auth/signup",
		CreatedAt: createdAt,
	}, auditExtra{TargetUserID: id}); err != nil {
		return nil, err
	}
	if err = tx.Commit(); err != nil {
		return nil, err
	}
	return &User{ID: id, Email: email, Name: name, Role: RoleViewer, Status: defaultUserStatusActive, CreatedAt: createdAt, UpdatedAt: createdAt}, nil
}

// Signup is one self-service account as admins see it.
type Signup struct {
	User
	// Network is a short keyed hash of the network it signed up from: equal
	// values mean the same network, and the address is not kept.
	Network       string `json:"network"`
	EmailVerified bool   `json:"emailVerified"`
}

// SignupList is a page of sign-ups, newest first, with the last day's count.
type SignupList struct {
	Signups []Signup `json:"signups"`
	Total   int      `json:"total"`
	LastDay int      `json:"lastDay"`
	Page    int      `json:"page"`
	Limit   int      `json:"limit"`
}

// ListSignups pages through the accounts sign-up created that still exist.
func (s *Store) ListSignups(ctx context.Context, search string, page, limit int) (SignupList, error) {
	if limit <= 0 || limit > 200 {
		limit = 50
	}
	if page <= 0 {
		page = 1
	}
	where := `FROM dashboard_signups s JOIN users u ON u.id = s.user_id`
	args := []any{}
	search = strings.TrimSpace(search)
	if search != "" {
		terms := make([]string, 0, 6)
		for _, folding := range searchFoldings(search) {
			pattern := auditLogLikePattern(folding)
			terms = append(terms, `lower(u.email) LIKE ? ESCAPE '\'`, `lower(u.name) LIKE ? ESCAPE '\'`, `s.network_hash LIKE ? ESCAPE '\'`)
			args = append(args, pattern, pattern, pattern)
		}
		where += " WHERE " + strings.Join(terms, " OR ")
	}
	list := SignupList{Signups: []Signup{}, Page: page, Limit: limit}
	if err := s.db.QueryRowContext(ctx, `SELECT COUNT(*) `+where, args...).Scan(&list.Total); err != nil {
		return list, err
	}
	if err := s.db.QueryRowContext(ctx, `SELECT COUNT(*) FROM dashboard_signups s JOIN users u ON u.id = s.user_id WHERE s.created_at >= ?`,
		time.Now().Add(-24*time.Hour).Unix()).Scan(&list.LastDay); err != nil {
		return list, err
	}
	rows, err := s.db.QueryContext(ctx, `SELECT u.id, u.email, u.name, u.role, u.status, u.created_at, u.updated_at, u.last_login_at, s.network_hash `+
		where+` ORDER BY s.created_at DESC, u.id LIMIT ? OFFSET ?`, append(args, limit, (page-1)*limit)...)
	if err != nil {
		return list, err
	}
	defer func() { _ = rows.Close() }()
	for rows.Next() {
		var item Signup
		var lastLogin sql.NullInt64
		if err := rows.Scan(&item.ID, &item.Email, &item.Name, &item.Role, &item.Status, &item.CreatedAt, &item.UpdatedAt, &lastLogin, &item.Network); err != nil {
			return list, err
		}
		item.Role = canonicalRole(item.Role)
		if lastLogin.Valid {
			at := lastLogin.Int64
			item.LastLoginAt = &at
		}
		list.Signups = append(list.Signups, item)
	}
	return list, rows.Err()
}

// IsSignup reports whether userID is an account sign-up created.
func (s *Store) IsSignup(ctx context.Context, userID string) (bool, error) {
	var n int
	err := s.db.QueryRowContext(ctx, `SELECT COUNT(*) FROM dashboard_signups WHERE user_id = ?`, userID).Scan(&n)
	return n > 0, err
}

// forgetSignupTx removes a deleted account's sign-up record inside tx; its
// limit event stays until it ages out.
func forgetSignupTx(ctx context.Context, tx *sql.Tx, userID string) error {
	_, err := tx.ExecContext(ctx, `DELETE FROM dashboard_signups WHERE user_id = ?`, userID)
	return err
}

// DeleteSignupsAuthorized deletes self-service accounts, their sign-up rows,
// and each audit record in one authorized transaction.
func (s *Store) DeleteSignupsAuthorized(ctx context.Context, actor AuthContext, ids []string, origin AuditOrigin) (int, error) {
	removed := 0
	err := s.withAdminMutation(ctx, &actor, func(tx *sql.Tx) error {
		seen := make(map[string]bool, len(ids))
		for _, id := range ids {
			if id == "" || id == actor.UserID || seen[id] {
				continue
			}
			seen[id] = true

			var signup bool
			if scanErr := tx.QueryRowContext(ctx, `SELECT EXISTS(SELECT 1 FROM dashboard_signups WHERE user_id = ?)`, id).Scan(&signup); scanErr != nil {
				return scanErr
			}
			if !signup {
				continue
			}

			deleteErr := deleteUserTx(ctx, tx, id)
			if errors.Is(deleteErr, sql.ErrNoRows) {
				continue
			}
			if deleteErr != nil {
				return deleteErr
			}
			if forgetErr := forgetSignupTx(ctx, tx, id); forgetErr != nil {
				return forgetErr
			}
			if auditErr := auditAdminTx(ctx, tx, &actor, origin, "user.delete", "signup/"+id, auditExtra{TargetUserID: id}); auditErr != nil {
				return auditErr
			}
			removed++
		}
		return nil
	})
	if err != nil {
		return 0, err
	}
	return removed, nil
}
