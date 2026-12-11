package config

import (
	"strings"
	"testing"
)

func TestValidateResponseAPIEncryption(t *testing.T) {
	redis := func(e *ResponseAPIEncryptionConfig) *RouterConfig {
		return &RouterConfig{ResponseAPI: ResponseAPIConfig{Enabled: true, StoreBackend: "redis", Encryption: e}}
	}
	for _, tc := range []struct {
		name string
		cfg  *RouterConfig
		want string
	}{
		{name: "off", cfg: redis(nil)},
		{name: "one key", cfg: redis(&ResponseAPIEncryptionConfig{KeyEnv: "RESPONSES_KEY"})},
		{name: "rotation", cfg: redis(&ResponseAPIEncryptionConfig{KeyEnv: "RESPONSES_KEY", PreviousKeyEnv: "RESPONSES_KEY_OLD"})},
		{name: "no key", cfg: redis(&ResponseAPIEncryptionConfig{PreviousKeyEnv: "RESPONSES_KEY_OLD"}), want: "key_env is required"},
		{name: "a value, not a name", cfg: redis(&ResponseAPIEncryptionConfig{KeyEnv: "c2VjcmV0"}), want: "key_env must be an environment variable name"},
		{name: "same variable twice", cfg: redis(&ResponseAPIEncryptionConfig{KeyEnv: "K", PreviousKeyEnv: "K"}), want: "another variable"},
		{
			name: "memory store",
			cfg:  &RouterConfig{ResponseAPI: ResponseAPIConfig{Enabled: true, StoreBackend: "memory", Encryption: &ResponseAPIEncryptionConfig{KeyEnv: "K"}}},
			want: "applies to store_backend redis",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := validateResponseAPIEncryption(tc.cfg)
			if tc.want == "" && err != nil {
				t.Fatalf("validateResponseAPIEncryption() = %v", err)
			}
			if tc.want != "" && (err == nil || !strings.Contains(err.Error(), tc.want)) {
				t.Fatalf("validateResponseAPIEncryption() = %v, want %q", err, tc.want)
			}
		})
	}
}

func TestRawResponseAPIEncryptionEnvNamesRejectInterpolation(t *testing.T) {
	raw := func(field string, value interface{}) map[string]interface{} {
		return map[string]interface{}{"global": map[string]interface{}{"services": map[string]interface{}{
			"response_api": map[string]interface{}{"encryption": map[string]interface{}{field: value}},
		}}}
	}
	if err := checkRawResponseAPIEncryptionEnvNames(raw("key_env", "RESPONSES_KEY")); err != nil {
		t.Fatal(err)
	}
	for _, field := range []string{"key_env", "previous_key_env"} {
		for _, value := range []interface{}{"${RESPONSES_KEY}", " RESPONSES_KEY", 7} {
			if err := checkRawResponseAPIEncryptionEnvNames(raw(field, value)); err == nil {
				t.Fatalf("%s: %v accepted", field, value)
			}
		}
	}
	if !IsSecretEnvReferenceField("previous_key_env") {
		t.Fatal("previous_key_env is not treated as a named secret")
	}
}
