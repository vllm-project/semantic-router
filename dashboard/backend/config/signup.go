package config

import (
	"fmt"
	"strconv"
	"strings"
)

// SignupConfig is self-service sign-up as the operator configured it. Every
// sign-up creates a viewer; an admin raises a role.
type SignupConfig struct {
	Open           bool
	Domains        []string
	PowBits        int
	PerNetworkHour int
	PerNetworkDay  int
	DailyLimit     int
	// TrustedProxies is the raw DASHBOARD_TRUSTED_PROXIES list: the peers
	// whose X-Forwarded-For names the client.
	TrustedProxies string
}

func envInt(key string, def int) (int, error) {
	raw := strings.TrimSpace(env(key, ""))
	if raw == "" {
		return def, nil
	}
	value, err := strconv.Atoi(raw)
	if err != nil || value < 0 {
		return 0, fmt.Errorf("%s must be a whole number of zero or more, got %q", key, raw)
	}
	return value, nil
}

func applySignupConfig(cfg *Config) error {
	signup, err := loadSignupConfig(cfg.signupDefault)
	if err != nil {
		return err
	}
	if signup.Open && cfg.PasswordLoginDisabled {
		return fmt.Errorf("DASHBOARD_SIGNUP=open needs password sign-in: sign-up makes password accounts, and DASHBOARD_PASSWORD_LOGIN is off")
	}
	cfg.Signup = signup
	return nil
}

// loadSignupConfig reads the sign-up settings; def is DASHBOARD_SIGNUP's
// value when it is unset ("closed" unless the OIDC settings file opens it).
func loadSignupConfig(def string) (SignupConfig, error) {
	if def == "" {
		def = "closed"
	}
	cfg := SignupConfig{TrustedProxies: env("DASHBOARD_TRUSTED_PROXIES", "")}
	switch mode := strings.ToLower(strings.TrimSpace(env("DASHBOARD_SIGNUP", def))); mode {
	case "open":
		cfg.Open = true
	case "closed", "":
	default:
		return cfg, fmt.Errorf("DASHBOARD_SIGNUP must be open or closed, got %q", mode)
	}
	for _, domain := range strings.Split(env("DASHBOARD_SIGNUP_DOMAINS", ""), ",") {
		if domain = strings.ToLower(strings.TrimPrefix(strings.TrimSpace(domain), "@")); domain != "" {
			cfg.Domains = append(cfg.Domains, domain)
		}
	}
	var err error
	for _, setting := range []struct {
		key    string
		target *int
		def    int
	}{
		{"DASHBOARD_SIGNUP_POW_BITS", &cfg.PowBits, 20},
		{"DASHBOARD_SIGNUP_PER_NETWORK_HOUR", &cfg.PerNetworkHour, 5},
		{"DASHBOARD_SIGNUP_PER_NETWORK_DAY", &cfg.PerNetworkDay, 20},
		{"DASHBOARD_SIGNUP_DAILY_LIMIT", &cfg.DailyLimit, 500},
	} {
		if *setting.target, err = envInt(setting.key, setting.def); err != nil {
			return cfg, err
		}
	}
	if cfg.PowBits < 8 || cfg.PowBits > 28 {
		return cfg, fmt.Errorf("DASHBOARD_SIGNUP_POW_BITS must be between 8 and 28, got %d", cfg.PowBits)
	}
	return cfg, nil
}
