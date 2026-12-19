package auth

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"time"
)

// CredentialAction names one credential lifecycle operation. Every action
// shares the transaction in applyCredentialMutation and brings its own
// authorizer, so a later self-service change or recovery flow reuses it.
type CredentialAction string

const (
	// #nosec G101 -- an action name, not credential material.
	CredentialActionAdminPasswordReset CredentialAction = "credential.admin_password_reset"

	passwordResetAuditAction = "user.password"
	// #nosec G101 -- a route path, not credential material.
	passwordResetAuditResource = "/api/admin/users/password"

	// credentialRequestRetention bounds how long a retry with the same
	// Idempotency-Key replays the committed result.
	credentialRequestRetention  = 24 * time.Hour
	credentialRequestPruneBatch = 100
)

var (
	// ErrCredentialRequestConflict means the Idempotency-Key already belongs to
	// a request with a different actor, target or action.
	ErrCredentialRequestConflict = errors.New("idempotency key was already used for a different request")
	// ErrCredentialPasswordMismatch means the key matches, but the current
	// password is not the one this request sets. Either the request carries a
	// different password or the password changed after the first commit.
	ErrCredentialPasswordMismatch = errors.New("the current password does not match the password this idempotency key set")
)

// CredentialAuditOrigin is the request metadata stored with the audit row.
type CredentialAuditOrigin struct {
	Method    string
	Path      string
	IP        string
	UserAgent string
}

// CredentialMutationResult describes a committed mutation or a replay.
type CredentialMutationResult struct {
	Replayed        bool
	RevokedSessions int64
	// replayHash is the target's current hash when a stored request matched
	// on actor, target, action and target state. The caller compares it with
	// the submitted password after the transaction ends.
	replayHash string
}

type credentialMutation struct {
	action    CredentialAction
	authorize txAuthorizer
	actorID   string
	targetID  string
	newHash   string
	idemKey   string
	origin    CredentialAuditOrigin
}

// credentialAuditEvent is the typed payload of the audit row. It carries no
// password, hash, token, cookie, header or request body.
type credentialAuditEvent struct {
	Event           CredentialAction `json:"event"`
	TargetUserID    string           `json:"targetUserId"`
	Outcome         string           `json:"outcome"`
	CorrelationKey  string           `json:"correlationKey"`
	RevokedSessions int64            `json:"revokedSessions"`
}

// ResetPasswordAtomically sets the target's password hash, revokes every
// session of the target and writes the audit row in one transaction that
// first rechecks the actor. A self-reset revokes the actor's own sessions.
func (s *Store) ResetPasswordAtomically(
	ctx context.Context,
	actor AuthContext,
	targetID, newHash, idemKey string,
	origin CredentialAuditOrigin,
) (CredentialMutationResult, error) {
	return s.applyCredentialMutation(ctx, credentialMutation{
		action:    CredentialActionAdminPasswordReset,
		authorize: adminActorAuthorizer(&actor),
		actorID:   actor.UserID,
		targetID:  targetID,
		newHash:   newHash,
		idemKey:   idemKey,
		origin:    origin,
	})
}

func (s *Store) applyCredentialMutation(ctx context.Context, m credentialMutation) (CredentialMutationResult, error) {
	if m.targetID == "" || m.newHash == "" || m.idemKey == "" {
		return CredentialMutationResult{}, errors.New("target, password hash and idempotency key are required")
	}
	var result CredentialMutationResult
	err := s.withAuthorizedMutation(ctx, m.authorize, func(tx *sql.Tx) error {
		var currentHash string
		if err := tx.QueryRowContext(ctx, `SELECT password_hash FROM users WHERE id = ?`, m.targetID).
			Scan(&currentHash); err != nil {
			return err
		}

		replayed, err := matchCredentialRequest(ctx, tx, m)
		if err != nil {
			return err
		}
		if replayed {
			result = CredentialMutationResult{Replayed: true, replayHash: currentHash}
			return nil
		}

		revoked, err := commitCredentialMutation(ctx, tx, m)
		if err != nil {
			return err
		}
		result = CredentialMutationResult{RevokedSessions: revoked}
		return nil
	})
	if err != nil {
		return CredentialMutationResult{}, err
	}
	return result, nil
}

// credentialRequestCutoff is the created_at at or before which a request row
// is outside the retention window.
func credentialRequestCutoff() int64 {
	return nowUnix() - int64(credentialRequestRetention/time.Second)
}

// matchCredentialRequest reports whether idemKey names an earlier request for
// the same actor, target and action within the retention window. A key used
// for anything else is a conflict. A key past the window is forgotten here, so
// a retry with it is a new request whether or not pruning has reached it.
func matchCredentialRequest(ctx context.Context, tx *sql.Tx, m credentialMutation) (bool, error) {
	if _, err := tx.ExecContext(ctx,
		`DELETE FROM credential_lifecycle_requests WHERE idem_key = ? AND created_at <= ?`,
		m.idemKey, credentialRequestCutoff()); err != nil {
		return false, err
	}
	var actorID, targetID, action string
	err := tx.QueryRowContext(ctx,
		`SELECT actor_id, target_id, action FROM credential_lifecycle_requests WHERE idem_key = ?`,
		m.idemKey).Scan(&actorID, &targetID, &action)
	if errors.Is(err, sql.ErrNoRows) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	if actorID != m.actorID || targetID != m.targetID || action != string(m.action) {
		return false, ErrCredentialRequestConflict
	}
	return true, nil
}

func commitCredentialMutation(ctx context.Context, tx *sql.Tx, m credentialMutation) (int64, error) {
	now := nowUnix()
	res, err := tx.ExecContext(ctx, `UPDATE users SET password_hash = ?, updated_at = ? WHERE id = ?`, m.newHash, now, m.targetID)
	if err != nil {
		return 0, err
	}
	if affected, _ := res.RowsAffected(); affected == 0 {
		return 0, sql.ErrNoRows
	}

	res, err = tx.ExecContext(ctx,
		`UPDATE auth_sessions SET revoked_at = ? WHERE user_id = ? AND revoked_at IS NULL`, now, m.targetID)
	if err != nil {
		return 0, err
	}
	revoked, _ := res.RowsAffected()

	extra, err := json.Marshal(credentialAuditEvent{
		Event:           m.action,
		TargetUserID:    m.targetID,
		Outcome:         "success",
		CorrelationKey:  m.idemKey,
		RevokedSessions: revoked,
	})
	if err != nil {
		return 0, err
	}
	if _, err := tx.ExecContext(ctx, `
		INSERT INTO user_audit_logs(user_id, action, resource, method, path, ip, user_agent, status_code, created_at, extra_json)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		nilOrString(m.actorID), passwordResetAuditAction, passwordResetAuditResource, m.origin.Method, m.origin.Path,
		m.origin.IP, m.origin.UserAgent, http.StatusOK, now, string(extra)); err != nil {
		return 0, fmt.Errorf("write credential audit row: %w", err)
	}

	if _, err := tx.ExecContext(ctx, `
		INSERT INTO credential_lifecycle_requests(idem_key, actor_id, target_id, action, result_status, created_at)
		VALUES (?, ?, ?, ?, ?, ?)`,
		m.idemKey, m.actorID, m.targetID, string(m.action), http.StatusOK, now); err != nil {
		return 0, fmt.Errorf("record credential request: %w", err)
	}

	if _, err := tx.ExecContext(ctx, `
		DELETE FROM credential_lifecycle_requests WHERE id IN (
			SELECT id FROM credential_lifecycle_requests WHERE created_at <= ? ORDER BY created_at LIMIT ?)`,
		credentialRequestCutoff(), credentialRequestPruneBatch); err != nil {
		return 0, fmt.Errorf("prune credential requests: %w", err)
	}
	return revoked, nil
}

// ResetPasswordAtomically hashes the new password before the transaction and
// settles a replay after it, so bcrypt never runs while the write lock is held.
// A replay succeeds only when the stored hash matches the submitted password.
func (s *Service) ResetPasswordAtomically(
	ctx context.Context,
	actor AuthContext,
	targetID, newPassword, idemKey string,
	origin CredentialAuditOrigin,
) (CredentialMutationResult, error) {
	hash, err := s.HashPassword(newPassword)
	if err != nil {
		return CredentialMutationResult{}, err
	}
	result, err := s.store.ResetPasswordAtomically(ctx, actor, targetID, hash, idemKey, origin)
	if err != nil {
		return CredentialMutationResult{}, err
	}
	if result.Replayed {
		if !s.VerifyPassword(result.replayHash, newPassword) {
			return CredentialMutationResult{}, ErrCredentialPasswordMismatch
		}
		result.replayHash = ""
	}
	return result, nil
}
