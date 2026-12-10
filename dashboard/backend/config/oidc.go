package config

import (
	"errors"
	"fmt"
	"io"
	"net/url"
	"os"
	"sort"
	"strings"
	"time"

	"gopkg.in/yaml.v3"
)

// OIDCConfig is sign-in through an OpenID Connect provider. It is off unless
// both Issuer and ClientID are set.
type OIDCConfig struct {
	Issuer           string
	ClientID         string
	ClientSecretFile string
	// ClientSecret is read from ClientSecretFile at startup; never print it.
	ClientSecret string
	Scopes       []string
	// RedirectURL is the absolute callback URL registered with the provider.
	// Empty derives it from the request and the base path.
	RedirectURL string
	Label       string
	LogoURL     string
	// RoleClaim names the ID token claim whose value RoleMap turns into a
	// dashboard role. A claim holding a list maps to its most privileged role.
	RoleClaim string
	RoleMap   map[string]string
	// Domains limits sign-in to these email domains; empty allows any.
	Domains []string
	// DefaultRole is the role of an account no RoleMap entry matches: a role
	// name, or "" to refuse the sign-in.
	DefaultRole string
	ClockSkew   time.Duration
}

// Enabled reports whether OIDC sign-in is configured.
func (c OIDCConfig) Enabled() bool {
	return c.Issuer != "" && c.ClientID != ""
}

// oidcFile is DASHBOARD_OIDC_CONFIG_FILE: the same settings as the
// DASHBOARD_OIDC_* variables, which win over it.
type oidcFile struct {
	Issuer           string            `yaml:"issuer"`
	ClientID         string            `yaml:"client_id"`
	ClientSecretFile string            `yaml:"client_secret_file"`
	Scopes           []string          `yaml:"scopes"`
	RedirectURL      string            `yaml:"redirect_url"`
	Label            string            `yaml:"label"`
	LogoURL          string            `yaml:"logo_url"`
	RoleClaim        string            `yaml:"role_claim"`
	RoleMap          map[string]string `yaml:"role_map"`
	AllowedDomains   []string          `yaml:"allowed_domains"`
	DefaultRole      *string           `yaml:"default_role"`
	ClockSkew        string            `yaml:"clock_skew"`
	PasswordLogin    *bool             `yaml:"password_login"`
	Signup           *bool             `yaml:"signup"`
}

var dashboardRoles = map[string]bool{"admin": true, "write": true, "read": true, "viewer": true}

func applyOIDCConfig(cfg *Config) error {
	oidc, passwordLogin, signupDefault, err := loadOIDCConfig()
	if err != nil {
		return err
	}
	cfg.OIDC = oidc
	cfg.PasswordLoginDisabled = !passwordLogin
	cfg.signupDefault = signupDefault
	return nil
}

func loadOIDCConfig() (OIDCConfig, bool, string, error) {
	var file oidcFile
	if path := strings.TrimSpace(env("DASHBOARD_OIDC_CONFIG_FILE", "")); path != "" {
		raw, err := os.ReadFile(path)
		if err != nil {
			return OIDCConfig{}, false, "", fmt.Errorf("DASHBOARD_OIDC_CONFIG_FILE: %w", err)
		}
		decoder := yaml.NewDecoder(strings.NewReader(string(raw)))
		decoder.KnownFields(true)
		if err := decoder.Decode(&file); err != nil && !errors.Is(err, io.EOF) {
			return OIDCConfig{}, false, "", fmt.Errorf("DASHBOARD_OIDC_CONFIG_FILE: %w", err)
		}
	}
	pick := func(key, fromFile string) string {
		return strings.TrimSpace(env(key, fromFile))
	}
	cfg := OIDCConfig{
		Issuer:           strings.TrimRight(pick("DASHBOARD_OIDC_ISSUER", file.Issuer), "/"),
		ClientID:         pick("DASHBOARD_OIDC_CLIENT_ID", file.ClientID),
		ClientSecretFile: pick("DASHBOARD_OIDC_CLIENT_SECRET_FILE", file.ClientSecretFile),
		RedirectURL:      pick("DASHBOARD_OIDC_REDIRECT_URL", file.RedirectURL),
		Label:            pick("DASHBOARD_OIDC_LABEL", file.Label),
		LogoURL:          pick("DASHBOARD_OIDC_LOGO_URL", file.LogoURL),
		RoleClaim:        pick("DASHBOARD_OIDC_ROLE_CLAIM", file.RoleClaim),
	}
	cfg.Scopes = splitList(pick("DASHBOARD_OIDC_SCOPES", strings.Join(file.Scopes, " ")), " ,")
	if len(cfg.Scopes) == 0 {
		cfg.Scopes = []string{"openid", "email", "profile"}
	}
	if !contains(cfg.Scopes, "openid") {
		cfg.Scopes = append([]string{"openid"}, cfg.Scopes...)
	}
	for _, domain := range splitList(pick("DASHBOARD_OIDC_ALLOWED_DOMAINS", strings.Join(file.AllowedDomains, ",")), ",") {
		cfg.Domains = append(cfg.Domains, strings.ToLower(strings.TrimPrefix(domain, "@")))
	}
	roleMap, err := parseRoleMap(pick("DASHBOARD_OIDC_ROLE_MAP", formatRoleMap(file.RoleMap)))
	if err != nil {
		return cfg, false, "", err
	}
	cfg.RoleMap = roleMap
	defaultRole := "viewer"
	if file.DefaultRole != nil {
		defaultRole = *file.DefaultRole
	}
	switch role := strings.ToLower(pick("DASHBOARD_OIDC_DEFAULT_ROLE", defaultRole)); {
	case role == "none" || role == "":
		cfg.DefaultRole = ""
	case dashboardRoles[role]:
		cfg.DefaultRole = role
	default:
		return cfg, false, "", fmt.Errorf("DASHBOARD_OIDC_DEFAULT_ROLE must be admin, write, read, viewer or none, got %q", role)
	}
	cfg.ClockSkew = time.Minute
	if raw := pick("DASHBOARD_OIDC_CLOCK_SKEW", file.ClockSkew); raw != "" {
		skew, parseErr := time.ParseDuration(raw)
		if parseErr != nil || skew < 0 || skew > 10*time.Minute {
			return cfg, false, "", fmt.Errorf("DASHBOARD_OIDC_CLOCK_SKEW must be a duration from 0s to 10m, got %q", raw)
		}
		cfg.ClockSkew = skew
	}
	if cfg.Label == "" {
		cfg.Label = "single sign-on"
	}

	passwordDefault := "on"
	if file.PasswordLogin != nil && !*file.PasswordLogin {
		passwordDefault = "off"
	}
	passwordLogin := true
	switch mode := strings.ToLower(pick("DASHBOARD_PASSWORD_LOGIN", passwordDefault)); mode {
	case "on", "true", "":
	case "off", "false":
		passwordLogin = false
	default:
		return cfg, false, "", fmt.Errorf("DASHBOARD_PASSWORD_LOGIN must be on or off, got %q", mode)
	}
	signupDefault := "closed"
	if file.Signup != nil && *file.Signup {
		signupDefault = "open"
	}

	if (cfg.Issuer == "") != (cfg.ClientID == "") {
		return cfg, false, "", errors.New("OIDC sign-in needs both DASHBOARD_OIDC_ISSUER and DASHBOARD_OIDC_CLIENT_ID")
	}
	if !passwordLogin && !cfg.Enabled() {
		return cfg, false, "", errors.New("DASHBOARD_PASSWORD_LOGIN=off needs OIDC sign-in (DASHBOARD_OIDC_ISSUER and DASHBOARD_OIDC_CLIENT_ID); nobody could sign in")
	}
	if cfg.Enabled() {
		if err := validateProviderURL("DASHBOARD_OIDC_ISSUER", cfg.Issuer); err != nil {
			return cfg, false, "", err
		}
		if cfg.RedirectURL != "" {
			if err := validateProviderURL("DASHBOARD_OIDC_REDIRECT_URL", cfg.RedirectURL); err != nil {
				return cfg, false, "", err
			}
		}
		if cfg.ClientSecretFile != "" {
			secret, readErr := os.ReadFile(cfg.ClientSecretFile)
			if readErr != nil {
				return cfg, false, "", fmt.Errorf("DASHBOARD_OIDC_CLIENT_SECRET_FILE: %w", readErr)
			}
			cfg.ClientSecret = strings.TrimSpace(string(secret))
			if cfg.ClientSecret == "" {
				return cfg, false, "", errors.New("DASHBOARD_OIDC_CLIENT_SECRET_FILE is empty")
			}
		}
		if cfg.RoleClaim == "" && len(cfg.RoleMap) > 0 {
			return cfg, false, "", errors.New("DASHBOARD_OIDC_ROLE_MAP needs DASHBOARD_OIDC_ROLE_CLAIM")
		}
	}
	return cfg, passwordLogin, signupDefault, nil
}

// validateProviderURL accepts an absolute https URL, or http to a loopback
// host for local development.
func validateProviderURL(key, raw string) error {
	parsed, err := url.Parse(raw)
	if err != nil || parsed.Host == "" || parsed.RawQuery != "" || parsed.Fragment != "" {
		return fmt.Errorf("%s must be an absolute URL without a query, got %q", key, raw)
	}
	host := parsed.Hostname()
	loopback := host == "localhost" || host == "127.0.0.1" || host == "::1"
	if parsed.Scheme != "https" && (parsed.Scheme != "http" || !loopback) {
		return fmt.Errorf("%s must use https (http only for a loopback host), got %q", key, raw)
	}
	return nil
}

// parseRoleMap reads "claim-value=role,claim-value=role".
func parseRoleMap(raw string) (map[string]string, error) {
	roles := map[string]string{}
	for _, pair := range splitList(raw, ",") {
		value, role, ok := strings.Cut(pair, "=")
		value, role = strings.TrimSpace(value), strings.ToLower(strings.TrimSpace(role))
		if !ok || value == "" || !dashboardRoles[role] {
			return nil, fmt.Errorf("DASHBOARD_OIDC_ROLE_MAP entries must be value=role with role admin, write, read or viewer, got %q", pair)
		}
		roles[value] = role
	}
	return roles, nil
}

func formatRoleMap(roles map[string]string) string {
	pairs := make([]string, 0, len(roles))
	for value, role := range roles {
		pairs = append(pairs, value+"="+role)
	}
	sort.Strings(pairs)
	return strings.Join(pairs, ",")
}

func splitList(raw, separators string) []string {
	var out []string
	for _, item := range strings.FieldsFunc(raw, func(r rune) bool { return strings.ContainsRune(separators, r) }) {
		if item = strings.TrimSpace(item); item != "" {
			out = append(out, item)
		}
	}
	return out
}

func contains(items []string, want string) bool {
	for _, item := range items {
		if item == want {
			return true
		}
	}
	return false
}
