package auth

import (
	"context"
	"database/sql"
	"errors"
	"net/http"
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

const putSettingSQL = `INSERT INTO dashboard_settings(key, value, updated_at, updated_by) VALUES(?,?,?,?)
ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at, updated_by = excluded.updated_by`

func putSettingTx(ctx context.Context, tx *sql.Tx, key, value, actorID string, updatedAt int64) error {
	return requireOneAffected(tx.ExecContext(ctx, putSettingSQL, key, value, updatedAt, actorID))
}

// PutSetting records an admin's runtime setting.
func (s *Store) PutSetting(ctx context.Context, key, value, actorID string) error {
	_, err := s.db.ExecContext(ctx, putSettingSQL, key, value, nowUnix(), actorID)
	return err
}

// SetSignupOpenAuthorized updates signup availability and records the audit
// event in the same authorized transaction.
func (s *Store) SetSignupOpenAuthorized(
	ctx context.Context,
	actor AuthContext,
	open bool,
	origin AuditOrigin,
) error {
	return s.withAdminMutation(ctx, &actor, func(tx *sql.Tx) error {
		now := nowUnix()
		value := strconv.FormatBool(open)

		if settingErr := putSettingTx(ctx, tx, signupSettingOpen, value, actor.UserID, now); settingErr != nil {
			return settingErr
		}

		auditRow, auditErr := newMutationAuditLog(
			actor.UserID,
			"signup.settings",
			"signup.open="+value,
			http.StatusOK,
			now,
			origin,
			signupSettingsAuditEvent{Open: open},
		)
		if auditErr != nil {
			return auditErr
		}

		return insertAuditLogTx(ctx, tx, auditRow)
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
// audit record in one transaction.
func (s *Store) CreateSignupUser(ctx context.Context, email, name, hash, network string, now time.Time) (*User, error) {
	return s.CreateSignupUserWithAudit(ctx, email, name, hash, network, now, AuditOrigin{})
}

// CreateSignupUserWithAudit creates a viewer with its sign-up record, limit
// event, and audit event in one transaction.
func (s *Store) CreateSignupUserWithAudit(
	ctx context.Context,
	email, name, hash, network string,
	now time.Time,
	origin AuditOrigin,
) (*User, error) {
	tx, beginErr := s.db.BeginTx(ctx, nil)
	if beginErr != nil {
		return nil, beginErr
	}
	defer func() { _ = tx.Rollback() }()
	var exists int
	if checkErr := tx.QueryRowContext(ctx, `SELECT COUNT(*) FROM users WHERE email = ?`, email).Scan(&exists); checkErr != nil {
		return nil, checkErr
	}
	if exists > 0 {
		return nil, ErrSignupEmailTaken
	}
	id := uuid.NewString()
	createdAt := now.Unix()
	userResult, insertErr := tx.ExecContext(ctx, `INSERT INTO users(id, email, name, password_hash, role, status, created_at, updated_at)
		VALUES(?,?,?,?,?,?,?,?)`, id, email, name, hash, RoleViewer, defaultUserStatusActive, createdAt, createdAt)
	if insertErr != nil && strings.Contains(strings.ToLower(insertErr.Error()), "unique") {
		return nil, ErrSignupEmailTaken
	}
	if userWriteErr := requireOneAffected(userResult, insertErr); userWriteErr != nil {
		return nil, userWriteErr
	}
	if signupErr := requireOneAffected(tx.ExecContext(ctx, `INSERT INTO dashboard_signups(user_id, network_hash, created_at) VALUES(?,?,?)`, id, network, createdAt)); signupErr != nil {
		return nil, signupErr
	}
	if eventErr := requireOneAffected(tx.ExecContext(ctx, `INSERT INTO dashboard_signup_events(network_hash, created_at) VALUES(?,?)`, network, createdAt)); eventErr != nil {
		return nil, eventErr
	}
	auditRow, auditErr := newMutationAuditLog(
		id,
		"user.signup",
		"/api/auth/signup",
		http.StatusCreated,
		createdAt,
		origin,
		userSignupAuditEvent{
			TargetUserID: id,
			Role:         RoleViewer,
		},
	)
	if auditErr != nil {
		return nil, auditErr
	}
	if insertAuditErr := insertAuditLogTx(ctx, tx, auditRow); insertAuditErr != nil {
		return nil, insertAuditErr
	}
	user, lookupErr := getUserByIDTx(ctx, tx, id)
	if lookupErr != nil {
		return nil, lookupErr
	}
	if commitErr := tx.Commit(); commitErr != nil {
		return nil, commitErr
	}
	return user, nil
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

func isSignupTx(ctx context.Context, tx *sql.Tx, userID string) (bool, error) {
	var count int
	err := tx.QueryRowContext(ctx, `SELECT COUNT(*) FROM dashboard_signups WHERE user_id = ?`, userID).Scan(&count)
	if err != nil {
		return false, err
	}
	return count > 0, nil
}

// DeleteSignupsAuthorized deletes self-registered accounts and records each
// deletion in one authorized transaction. Signup rate-limit events are retained.
func (s *Store) DeleteSignupsAuthorized(
	ctx context.Context,
	actor AuthContext,
	ids []string,
	origin AuditOrigin,
) (int, error) {
	uniqueIDs := make([]string, 0, len(ids))
	seen := make(map[string]struct{}, len(ids))
	for _, id := range ids {
		if id == "" {
			continue
		}
		if _, exists := seen[id]; exists {
			continue
		}
		seen[id] = struct{}{}
		uniqueIDs = append(uniqueIDs, id)
	}

	var result int

	mutationErr := s.withAdminMutation(ctx, &actor, func(tx *sql.Tx) error {
		removed := 0
		for _, id := range uniqueIDs {
			isSignup, signupErr := isSignupTx(ctx, tx, id)
			if signupErr != nil {
				return signupErr
			}
			if !isSignup {
				continue
			}

			target, lookupErr := getUserByIDTx(ctx, tx, id)
			if errors.Is(lookupErr, sql.ErrNoRows) {
				continue
			}
			if lookupErr != nil {
				return lookupErr
			}

			if id == actor.UserID {
				return ErrSelfDeleteForbidden
			}

			if managerErr := validateRemainingUserManagersTx(ctx, tx, target, target.Role, "inactive"); managerErr != nil {
				return managerErr
			}

			// Delete membership explicitly regardless of SQLite FK settings.
			// Preserve dashboard_signup_events for rate-limit enforcement.
			if membershipErr := requireOneAffected(tx.ExecContext(ctx, `DELETE FROM dashboard_signups WHERE user_id = ?`, id)); membershipErr != nil {
				return membershipErr
			}

			if deleteErr := deleteUserTx(ctx, tx, id); deleteErr != nil {
				return deleteErr
			}

			auditRow, auditErr := newMutationAuditLog(
				actor.UserID,
				"user.delete",
				"signup/"+id,
				http.StatusOK,
				nowUnix(),
				origin,
				userDeleteAuditEvent{
					TargetUserID:   id,
					PreviousRole:   target.Role,
					PreviousStatus: target.Status,
				},
			)
			if auditErr != nil {
				return auditErr
			}

			if insertErr := insertAuditLogTx(ctx, tx, auditRow); insertErr != nil {
				return insertErr
			}

			removed++
		}

		result = removed
		return nil
	})
	if mutationErr != nil {
		return 0, mutationErr
	}

	return result, nil
}
