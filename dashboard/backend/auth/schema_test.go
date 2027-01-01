package auth

import (
	"testing"
)

func TestNewPermissionsExistInAllPermissions(t *testing.T) {
	t.Parallel()

	requiredPerms := []string{PermFeedbackSubmit, PermReplayRead, "config.secrets.read"}
	allSet := make(map[string]bool, len(AllPermissions))
	for _, p := range AllPermissions {
		allSet[p] = true
	}

	for _, perm := range requiredPerms {
		if !allSet[perm] {
			t.Fatalf("permission %q missing from AllPermissions", perm)
		}
	}
}

func TestRuntimeLogsRequireWriteOrAdminRoleByDefault(t *testing.T) {
	t.Parallel()

	for _, role := range []string{RoleAdmin, RoleWrite} {
		if !containsPermission(DefaultRolePermissions[role], PermLogsRead) {
			t.Fatalf("role %q should have %q permission", role, PermLogsRead)
		}
	}
	if containsPermission(DefaultRolePermissions[RoleRead], PermLogsRead) {
		t.Fatalf("read role should not have %q permission", PermLogsRead)
	}
}

func containsPermission(permissions []string, target string) bool {
	for _, permission := range permissions {
		if permission == target {
			return true
		}
	}
	return false
}

func TestAllRolesHaveFeedbackSubmitAndReplayRead(t *testing.T) {
	t.Parallel()

	for _, role := range SupportedRoles {
		if role == RoleViewer {
			continue
		}
		perms := DefaultRolePermissions[role]
		hasFeedback := false
		hasReplay := false
		for _, p := range perms {
			if p == PermFeedbackSubmit {
				hasFeedback = true
			}
			if p == PermReplayRead {
				hasReplay = true
			}
		}
		if !hasFeedback {
			t.Fatalf("role %q should have %q permission", role, PermFeedbackSubmit)
		}
		if !hasReplay {
			t.Fatalf("role %q should have %q permission", role, PermReplayRead)
		}
	}
}

func TestDefaultRolePermissionsCoversAllSupportedRoles(t *testing.T) {
	t.Parallel()

	for _, role := range SupportedRoles {
		if _, ok := DefaultRolePermissions[role]; !ok {
			t.Fatalf("role %q missing from DefaultRolePermissions", role)
		}
	}
}

func TestConfigSecretViewIsAdminOnlyByDefault(t *testing.T) {
	t.Parallel()
	for _, role := range SupportedRoles {
		if got, want := containsPermission(DefaultRolePermissions[role], "config.secrets.read"), role == RoleAdmin; got != want {
			t.Errorf("role %s secret view = %v, want %v", role, got, want)
		}
	}
}

// A viewer reads Replay's structure but submits nothing, runs nothing and
// sees no request content.
func TestViewerOnlyLooks(t *testing.T) {
	t.Parallel()

	perms := DefaultRolePermissions[RoleViewer]
	if !containsPermission(perms, PermReplayRead) || !containsPermission(perms, PermConfigRead) {
		t.Fatalf("viewer permissions = %v", perms)
	}
	for _, denied := range []string{PermFeedbackSubmit, PermInferenceRun, PermToolsUse, PermRequestContentRead, PermEvalRead, PermLogsRead, PermMcpRead, PermConfigWrite} {
		if containsPermission(perms, denied) {
			t.Errorf("viewer holds %s", denied)
		}
	}
	for _, role := range SupportedRoles {
		if got, want := containsPermission(DefaultRolePermissions[role], PermRequestContentRead), role == RoleAdmin || role == RoleWrite; got != want {
			t.Errorf("role %s holds %s = %v, want %v", role, PermRequestContentRead, got, want)
		}
	}
}
