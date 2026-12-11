package config

import (
	"strings"
	"testing"
)

// x-vsr-listener is the gateway's: the generated Envoy listener names the
// listener there ahead of ext_proc, and the Router applies that listener's
// apis. That listener removes a client's copy of the delegated credential
// header after it sets x-vsr-listener, so a credential under that name would
// take the apis off every request, enabled or not. An identity header under
// it would read the listener's name as the caller.
func TestSettingsThatNameAHeaderRefuseTheListenerHeader(t *testing.T) {
	document := func(authz string) []byte {
		return []byte(`
version: v0.5
providers:
  models:
    - name: gateway-model
      provider_model_id: gateway-model
      api_format: openai
      backend_refs:
        - name: gateway
          provider: openai-compatible
          endpoint: https://gateway.example/v1
recipes:
  - name: default
global:
  services:
    authz:
` + authz + "\n")
	}
	if _, err := ParseYAMLBytes(document(`
      identity: {user_id_header: x-user-id, user_groups_header: x-user-groups}
      delegated_credential: {enabled: true, header: x-gateway-token}`)); err != nil {
		t.Fatalf("headers of the deployment's own: %v", err)
	}
	for _, tc := range []struct{ name, authz, want string }{
		{
			"delegated_credential", `      delegated_credential: {enabled: true, header: x-vsr-listener}`,
			`global.services.authz.delegated_credential.header "x-vsr-listener" is reserved`,
		},
		{
			"delegated_credential_not_enabled", `      delegated_credential: {header: " X-VSR-Listener "}`,
			`global.services.authz.delegated_credential.header "x-vsr-listener" is reserved`,
		},
		{
			"user_id_header", `      identity: {user_id_header: X-Vsr-Listener}`,
			`global.services.authz.identity.user_id_header "X-Vsr-Listener" is reserved`,
		},
		{
			"user_groups_header", `      identity: {user_groups_header: x-vsr-listener}`,
			`global.services.authz.identity.user_groups_header "x-vsr-listener" is reserved`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseYAMLBytes(document(tc.authz))
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error = %v, want %q", err, tc.want)
			}
		})
	}
}
