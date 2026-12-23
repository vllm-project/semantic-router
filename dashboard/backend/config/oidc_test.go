package config

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
)

func clearOIDCEnv(t *testing.T) {
	t.Helper()
	for _, key := range []string{
		"DASHBOARD_OIDC_CONFIG_FILE", "DASHBOARD_OIDC_ISSUER", "DASHBOARD_OIDC_CLIENT_ID", "DASHBOARD_OIDC_CLIENT_SECRET_FILE",
		"DASHBOARD_OIDC_SCOPES", "DASHBOARD_OIDC_REDIRECT_URL", "DASHBOARD_OIDC_LABEL", "DASHBOARD_OIDC_LOGO_URL",
		"DASHBOARD_OIDC_ROLE_CLAIM", "DASHBOARD_OIDC_ROLE_MAP", "DASHBOARD_OIDC_ALLOWED_DOMAINS", "DASHBOARD_OIDC_DEFAULT_ROLE",
		"DASHBOARD_OIDC_CLOCK_SKEW", "DASHBOARD_PASSWORD_LOGIN", "DASHBOARD_SIGNUP",
	} {
		t.Setenv(key, "")
		_ = os.Unsetenv(key)
	}
}

func writeFile(t *testing.T, name, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestOIDCIsOffUntilIssuerAndClientAreSet(t *testing.T) {
	clearOIDCEnv(t)
	cfg, password, _, err := loadOIDCConfig()
	if err != nil || cfg.Enabled() || !password {
		t.Fatalf("defaults: enabled %v, password %v, err %v", cfg.Enabled(), password, err)
	}
	t.Setenv("DASHBOARD_OIDC_ISSUER", "https://idp.example")
	if _, _, _, err = loadOIDCConfig(); err == nil {
		t.Fatal("an issuer without a client id was accepted")
	}
	t.Setenv("DASHBOARD_OIDC_CLIENT_ID", "dashboard")
	cfg, _, _, err = loadOIDCConfig()
	if err != nil || !cfg.Enabled() {
		t.Fatalf("issuer and client id: enabled %v, err %v", cfg.Enabled(), err)
	}
	if !reflect.DeepEqual(cfg.Scopes, []string{"openid", "email", "profile"}) || cfg.DefaultRole != "viewer" || cfg.ClockSkew != time.Minute {
		t.Fatalf("defaults %+v", cfg)
	}
}

func TestOIDCSettingsFromTheEnvironment(t *testing.T) {
	clearOIDCEnv(t)
	secret := writeFile(t, "secret", "  s3cret\n")
	for key, value := range map[string]string{
		"DASHBOARD_OIDC_ISSUER": "https://idp.example.com/oidc/", "DASHBOARD_OIDC_CLIENT_ID": "vllm-sr-dashboard",
		"DASHBOARD_OIDC_CLIENT_SECRET_FILE": secret, "DASHBOARD_OIDC_SCOPES": "email profile",
		"DASHBOARD_OIDC_REDIRECT_URL": "https://idp.example.com/vllm-sr/api/auth/oidc/callback",
		"DASHBOARD_OIDC_LABEL":        "Example", "DASHBOARD_OIDC_ROLE_CLAIM": "app_role",
		"DASHBOARD_OIDC_ROLE_MAP": "admin=admin, user=viewer", "DASHBOARD_OIDC_ALLOWED_DOMAINS": "@Example.ORG",
		"DASHBOARD_OIDC_DEFAULT_ROLE": "none", "DASHBOARD_PASSWORD_LOGIN": "off",
	} {
		t.Setenv(key, value)
	}
	cfg, password, _, err := loadOIDCConfig()
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]any{
		"issuer": "https://idp.example.com/oidc", "secret": "s3cret", "scopes": []string{"openid", "email", "profile"},
		"roles": map[string]string{"admin": "admin", "user": "viewer"}, "domains": []string{"example.org"}, "default": "", "password": false,
	}
	got := map[string]any{
		"issuer": cfg.Issuer, "secret": cfg.ClientSecret, "scopes": cfg.Scopes, "roles": cfg.RoleMap,
		"domains": cfg.Domains, "default": cfg.DefaultRole, "password": password,
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v\nwant %v", got, want)
	}
}

func TestOIDCSettingsFileAndTheEnvironmentWinning(t *testing.T) {
	clearOIDCEnv(t)
	t.Setenv("DASHBOARD_OIDC_CONFIG_FILE", writeFile(t, "oidc.yaml", `
issuer: https://idp.example
client_id: from-file
label: Example
role_claim: groups
role_map: {ops: admin, staff: read}
default_role: none
password_login: false
signup: false
`))
	t.Setenv("DASHBOARD_OIDC_CLIENT_ID", "from-env")
	cfg, password, signup, err := loadOIDCConfig()
	if err != nil {
		t.Fatal(err)
	}
	if cfg.ClientID != "from-env" || cfg.Label != "Example" || cfg.RoleMap["ops"] != "admin" || cfg.DefaultRole != "" || password || signup != "closed" {
		t.Fatalf("cfg %+v password %v signup %q", cfg, password, signup)
	}
	t.Setenv("DASHBOARD_PASSWORD_LOGIN", "on")
	if _, password, _, _ = loadOIDCConfig(); !password {
		t.Fatal("DASHBOARD_PASSWORD_LOGIN did not win over the file")
	}
	t.Setenv("DASHBOARD_OIDC_CONFIG_FILE", writeFile(t, "typo.yaml", "isuer: https://idp.example\n"))
	if _, _, _, err := loadOIDCConfig(); err == nil || !strings.Contains(err.Error(), "isuer") {
		t.Fatalf("an unknown key was accepted: %v", err)
	}
}

func TestOIDCSettingsThatCannotWork(t *testing.T) {
	for name, env := range map[string]map[string]string{
		"password off without OIDC":    {"DASHBOARD_PASSWORD_LOGIN": "off"},
		"plain http issuer":            {"DASHBOARD_OIDC_ISSUER": "http://idp.example", "DASHBOARD_OIDC_CLIENT_ID": "c"},
		"relative redirect":            {"DASHBOARD_OIDC_ISSUER": "https://idp.example", "DASHBOARD_OIDC_CLIENT_ID": "c", "DASHBOARD_OIDC_REDIRECT_URL": "/api/auth/oidc/callback"},
		"unknown role in the map":      {"DASHBOARD_OIDC_ISSUER": "https://idp.example", "DASHBOARD_OIDC_CLIENT_ID": "c", "DASHBOARD_OIDC_ROLE_CLAIM": "r", "DASHBOARD_OIDC_ROLE_MAP": "a=root"},
		"role map without a claim":     {"DASHBOARD_OIDC_ISSUER": "https://idp.example", "DASHBOARD_OIDC_CLIENT_ID": "c", "DASHBOARD_OIDC_ROLE_MAP": "a=admin"},
		"unknown default role":         {"DASHBOARD_OIDC_ISSUER": "https://idp.example", "DASHBOARD_OIDC_CLIENT_ID": "c", "DASHBOARD_OIDC_DEFAULT_ROLE": "owner"},
		"missing secret file":          {"DASHBOARD_OIDC_ISSUER": "https://idp.example", "DASHBOARD_OIDC_CLIENT_ID": "c", "DASHBOARD_OIDC_CLIENT_SECRET_FILE": "/nonexistent/secret"},
		"clock skew beyond 10 minutes": {"DASHBOARD_OIDC_ISSUER": "https://idp.example", "DASHBOARD_OIDC_CLIENT_ID": "c", "DASHBOARD_OIDC_CLOCK_SKEW": "1h"},
	} {
		t.Run(name, func(t *testing.T) {
			clearOIDCEnv(t)
			for key, value := range env {
				t.Setenv(key, value)
			}
			if _, _, _, err := loadOIDCConfig(); err == nil {
				t.Fatal("accepted")
			}
		})
	}
	t.Run("loopback http issuer for development", func(t *testing.T) {
		clearOIDCEnv(t)
		t.Setenv("DASHBOARD_OIDC_ISSUER", "http://127.0.0.1:9000")
		t.Setenv("DASHBOARD_OIDC_CLIENT_ID", "c")
		if _, _, _, err := loadOIDCConfig(); err != nil {
			t.Fatal(err)
		}
	})
}

func TestSignupNeedsPasswordLogin(t *testing.T) {
	clearOIDCEnv(t)
	t.Setenv("DASHBOARD_SIGNUP", "open")
	cfg := &Config{PasswordLoginDisabled: true}
	if err := applySignupConfig(cfg); err == nil {
		t.Fatal("open sign-up with password sign-in off was accepted")
	}
	cfg = &Config{}
	if err := applySignupConfig(cfg); err != nil || !cfg.Signup.Open {
		t.Fatalf("open sign-up with password sign-in on: %v", err)
	}
}
