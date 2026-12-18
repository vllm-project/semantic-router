package auth

import (
	"encoding/json"
	"fmt"
)

// Keep audit payloads restricted to explicitly approved metadata.
// Never include credentials, email addresses, tokens, hashes, or digests.
type userUpdateAuditEvent struct {
	TargetUserID   string `json:"targetUserId"`
	PreviousRole   string `json:"previousRole"`
	Role           string `json:"role"`
	PreviousStatus string `json:"previousStatus"`
	Status         string `json:"status"`
}

type userDeleteAuditEvent struct {
	TargetUserID   string `json:"targetUserId"`
	PreviousRole   string `json:"previousRole"`
	PreviousStatus string `json:"previousStatus"`
}

type invitationCreateAuditEvent struct {
	InvitationID string `json:"invitationId"`
	Kind         string `json:"kind"`
	Role         string `json:"role"`
	MaxUses      int    `json:"maxUses"`
	ExpiresAt    int64  `json:"expiresAt"`
}

type invitationRotateAuditEvent struct {
	InvitationID string `json:"invitationId"`
	ExpiresAt    int64  `json:"expiresAt"`
}

type invitationRevokeAuditEvent struct {
	InvitationID string `json:"invitationId"`
}

type userSignupAuditEvent struct {
	TargetUserID string `json:"targetUserId"`
	Role         string `json:"role"`
}

type signupSettingsAuditEvent struct {
	Open bool `json:"open"`
}

type userBootstrapAuditEvent struct {
	TargetUserID string `json:"targetUserId"`
	Role         string `json:"role"`
}

type oidcSyncAuditEvent struct {
	Outcome      string `json:"outcome"`
	PreviousRole string `json:"previousRole,omitempty"`
	Role         string `json:"role"`
	Domain       string `json:"domain"`
}

func marshalAuditExtra(event any) (string, error) {
	data, err := json.Marshal(event)
	if err != nil {
		return "", fmt.Errorf("%w: marshal extra_json: %w", ErrAuditWrite, err)
	}

	return string(data), nil
}

func newMutationAuditLog(
	actorID, action, resource string,
	statusCode int,
	createdAt int64,
	origin AuditOrigin,
	event any,
) (AuditLog, error) {
	extraJSON, err := marshalAuditExtra(event)
	if err != nil {
		return AuditLog{}, err
	}

	return AuditLog{
		UserID:     actorID,
		Action:     action,
		Resource:   resource,
		Method:     origin.Method,
		Path:       origin.Path,
		IP:         origin.IP,
		UserAgent:  origin.UserAgent,
		StatusCode: statusCode,
		CreatedAt:  createdAt,
		ExtraJSON:  extraJSON,
	}, nil
}
