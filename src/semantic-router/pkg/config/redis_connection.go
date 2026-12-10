package config

import (
	"fmt"
	"strings"
)

// RedisConnectionConfig is global.stores.redis: the Redis connection the
// Router's Redis-backed stores share. A store whose own Redis address is unset
// connects with it: the learning state store, the Response API store and the
// guard verdict store. It names either one server (address) or a Sentinel
// deployment (sentinel), whose clients follow the primary across failovers.
// Secrets are read from the environment at runtime and never appear in the
// configuration.
type RedisConnectionConfig struct {
	// Address is one Redis server, host:port. Set it or sentinel, not both.
	Address  string               `yaml:"address,omitempty" json:"address,omitempty"`
	Sentinel *RedisSentinelConfig `yaml:"sentinel,omitempty" json:"sentinel,omitempty"`
	// Username is the ACL user; empty uses the default user.
	Username string `yaml:"username,omitempty" json:"username,omitempty"`
	// PasswordEnv names the environment variable that holds the password.
	PasswordEnv string `yaml:"password_env,omitempty" json:"password_env,omitempty" jsonschema:"pattern=^([A-Z_][A-Z0-9_]*)?$"`
	Database    int    `yaml:"database,omitempty" json:"database,omitempty" jsonschema:"minimum=0"`
	// TLS, when set, connects to Redis (and to the Sentinels) over TLS.
	TLS *RedisTLSConfig `yaml:"tls,omitempty" json:"tls,omitempty"`
}

// RedisSentinelConfig names the Sentinels that monitor a primary.
type RedisSentinelConfig struct {
	// MasterName is the name the Sentinels monitor the primary under.
	MasterName string `yaml:"master_name" json:"master_name"`
	// Addresses are the Sentinels, host:port each.
	Addresses []string `yaml:"addresses" json:"addresses"`
	// Username and PasswordEnv authenticate to the Sentinels when they
	// require it; they may differ from the data nodes' credentials.
	Username    string `yaml:"username,omitempty" json:"username,omitempty"`
	PasswordEnv string `yaml:"password_env,omitempty" json:"password_env,omitempty" jsonschema:"pattern=^([A-Z_][A-Z0-9_]*)?$"`
}

// RedisTLSConfig verifies the server against a CA bundle.
type RedisTLSConfig struct {
	// CAFile is a PEM bundle the server's certificate must chain to; empty
	// uses the system roots.
	CAFile string `yaml:"ca_file,omitempty" json:"ca_file,omitempty"`
	// ServerName overrides the name checked in the server's certificate.
	ServerName string `yaml:"server_name,omitempty" json:"server_name,omitempty"`
}

// Configured reports whether the connection names a server or Sentinels.
func (c *RedisConnectionConfig) Configured() bool {
	return c != nil && (strings.TrimSpace(c.Address) != "" || c.Sentinel != nil)
}

// Validate checks the connection without reading any secret.
func (c *RedisConnectionConfig) Validate() error {
	if c == nil {
		return nil
	}
	const at = "global.stores.redis"
	address := strings.TrimSpace(c.Address)
	switch {
	case address == "" && c.Sentinel == nil:
		return fmt.Errorf("%s needs address or sentinel", at)
	case address != "" && c.Sentinel != nil:
		return fmt.Errorf("%s sets address or sentinel, not both", at)
	}
	if c.Sentinel != nil {
		if strings.TrimSpace(c.Sentinel.MasterName) == "" {
			return fmt.Errorf("%s.sentinel.master_name is required", at)
		}
		if len(c.Sentinel.Addresses) == 0 {
			return fmt.Errorf("%s.sentinel.addresses needs at least one Sentinel", at)
		}
		for _, sentinel := range c.Sentinel.Addresses {
			if strings.TrimSpace(sentinel) == "" {
				return fmt.Errorf("%s.sentinel.addresses must not hold an empty address", at)
			}
		}
	}
	for field, name := range map[string]string{"password_env": c.PasswordEnv, "sentinel.password_env": c.sentinelPasswordEnv()} {
		if name != "" && !guardVerdictEnvName.MatchString(name) {
			return fmt.Errorf("%s.%s must be an environment variable name matching [A-Z_][A-Z0-9_]*", at, field)
		}
	}
	if c.Database < 0 {
		return fmt.Errorf("%s.database must not be negative", at)
	}
	return nil
}

func (c *RedisConnectionConfig) sentinelPasswordEnv() string {
	if c == nil || c.Sentinel == nil {
		return ""
	}
	return c.Sentinel.PasswordEnv
}

func cloneRedisConnectionConfig(c *RedisConnectionConfig) *RedisConnectionConfig {
	if c == nil {
		return nil
	}
	clone := *c
	if c.Sentinel != nil {
		sentinel := *c.Sentinel
		sentinel.Addresses = append([]string(nil), c.Sentinel.Addresses...)
		clone.Sentinel = &sentinel
	}
	if c.TLS != nil {
		tls := *c.TLS
		clone.TLS = &tls
	}
	return &clone
}

func validateSharedRedis(cfg *RouterConfig) error {
	return cfg.SharedRedis.Validate()
}

// checkRawSharedRedisEnvNames checks the password variable names before
// interpolation could replace a mistaken ${SECRET} with the secret itself.
func checkRawSharedRedisEnvNames(raw map[string]interface{}) error {
	redis := nestedStringMap(nestedStringMap(nestedStringMap(raw["global"])["stores"])["redis"])
	for field, value := range map[string]interface{}{
		"password_env":          redis["password_env"],
		"sentinel.password_env": nestedStringMap(redis["sentinel"])["password_env"],
	} {
		if value == nil {
			continue
		}
		name, ok := value.(string)
		if !ok || (name != "" && !guardVerdictEnvName.MatchString(name)) {
			return fmt.Errorf("global.stores.redis.%s must be an environment variable name without interpolation or whitespace", field)
		}
	}
	return nil
}
