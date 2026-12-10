// Package redisconn builds the Redis clients of the Router's Redis-backed
// stores from global.stores.redis, the connection they share: one server, or a
// Sentinel deployment whose clients follow the primary across failovers.
package redisconn

import (
	"crypto/tls"
	"crypto/x509"
	"errors"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/redis/go-redis/v9"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// Options tune one store's client; the connection itself comes from the
// shared configuration.
type Options struct {
	// Timeout bounds each dial, read, write and pool wait; 0 keeps go-redis's
	// defaults.
	Timeout time.Duration
	// PoolSize bounds the client's connections; 0 keeps go-redis's default.
	PoolSize int
	// MaxRetries retries a command that failed on the network, as during a
	// failover; 0 keeps go-redis's default of 3, -1 disables retries.
	MaxRetries int
}

// NewClient builds a client for cfg: a Sentinel failover client when cfg names
// Sentinels, else a client of one server. Passwords are read from the
// environment variables cfg names.
func NewClient(cfg *config.RedisConnectionConfig, opts Options) (redis.UniversalClient, error) {
	if !cfg.Configured() {
		return nil, errors.New("global.stores.redis names no address or sentinel")
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	password, err := secret("global.stores.redis.password_env", cfg.PasswordEnv)
	if err != nil {
		return nil, err
	}
	tlsConfig, err := clientTLS(cfg.TLS)
	if err != nil {
		return nil, err
	}
	if cfg.Sentinel != nil {
		sentinelPassword, err := secret("global.stores.redis.sentinel.password_env", cfg.Sentinel.PasswordEnv)
		if err != nil {
			return nil, err
		}
		return redis.NewFailoverClient(failoverOptions(cfg, password, sentinelPassword, tlsConfig, opts)), nil
	}
	return redis.NewClient(serverOptions(cfg, password, tlsConfig, opts)), nil
}

func serverOptions(cfg *config.RedisConnectionConfig, password string, tlsConfig *tls.Config, opts Options) *redis.Options {
	return &redis.Options{
		Addr: strings.TrimSpace(cfg.Address), Username: cfg.Username, Password: password, DB: cfg.Database,
		DialTimeout: opts.Timeout, ReadTimeout: opts.Timeout, WriteTimeout: opts.Timeout, PoolTimeout: opts.Timeout,
		ContextTimeoutEnabled: true, PoolSize: opts.PoolSize, MaxRetries: opts.MaxRetries, TLSConfig: tlsConfig,
	}
}

func failoverOptions(cfg *config.RedisConnectionConfig, password, sentinelPassword string, tlsConfig *tls.Config, opts Options) *redis.FailoverOptions {
	return &redis.FailoverOptions{
		MasterName:       strings.TrimSpace(cfg.Sentinel.MasterName),
		SentinelAddrs:    trimmed(cfg.Sentinel.Addresses),
		SentinelUsername: cfg.Sentinel.Username,
		SentinelPassword: sentinelPassword,
		Username:         cfg.Username, Password: password, DB: cfg.Database,
		DialTimeout: opts.Timeout, ReadTimeout: opts.Timeout, WriteTimeout: opts.Timeout, PoolTimeout: opts.Timeout,
		ContextTimeoutEnabled: true, PoolSize: opts.PoolSize, MaxRetries: opts.MaxRetries, TLSConfig: tlsConfig,
	}
}

// secret reads the variable name holds; no name means no password, and a
// named variable that is unset or empty is an error, so a missing Secret fails
// at startup instead of connecting unauthenticated.
func secret(field, name string) (string, error) {
	if name == "" {
		return "", nil
	}
	value := os.Getenv(name)
	if value == "" {
		return "", fmt.Errorf("%s names %s, which is unset or empty", field, name)
	}
	return value, nil
}

func clientTLS(cfg *config.RedisTLSConfig) (*tls.Config, error) {
	if cfg == nil {
		return nil, nil
	}
	tlsConfig := &tls.Config{MinVersion: tls.VersionTLS12, ServerName: cfg.ServerName}
	if cfg.CAFile != "" {
		pem, err := os.ReadFile(cfg.CAFile)
		if err != nil {
			return nil, fmt.Errorf("global.stores.redis.tls.ca_file: %w", err)
		}
		roots := x509.NewCertPool()
		if !roots.AppendCertsFromPEM(pem) {
			return nil, fmt.Errorf("global.stores.redis.tls.ca_file holds no PEM certificate")
		}
		tlsConfig.RootCAs = roots
	}
	return tlsConfig, nil
}

func trimmed(values []string) []string {
	out := make([]string, 0, len(values))
	for _, value := range values {
		out = append(out, strings.TrimSpace(value))
	}
	return out
}
