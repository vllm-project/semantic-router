package responsestore

import (
	"context"
	"fmt"
	"io"
	"net"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/alicebob/miniredis/v2/server"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/internal/testutil/storagetest"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
)

func fastConnectBackoff(t *testing.T) {
	t.Helper()
	minBackoff, maxBackoff := connectBackoffMin, connectBackoffMax
	connectBackoffMin, connectBackoffMax = 10*time.Millisecond, 50*time.Millisecond
	t.Cleanup(func() { connectBackoffMin, connectBackoffMax = minBackoff, maxBackoff })
}

func unusedAddr(t *testing.T) string {
	t.Helper()
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	addr := listener.Addr().String()
	require.NoError(t, listener.Close())
	return addr
}

func TestRedisStoreConnectsWhenRedisAppearsLater(t *testing.T) {
	fastConnectBackoff(t)
	addr := unusedAddr(t)
	store, err := OpenRedisStore(StoreConfig{Redis: RedisStoreConfig{Address: addr, DialTimeout: 1}})
	require.NoError(t, err)
	t.Cleanup(func() { _ = store.Close() })

	store.ConnectInBackground()
	time.Sleep(200 * time.Millisecond)
	require.False(t, store.StartupReady(t.Context()), "no Redis yet")

	redis := miniredis.NewMiniRedis()
	require.NoError(t, redis.StartAddr(addr))
	t.Cleanup(redis.Close)

	require.Eventually(t, func() bool { return store.StartupReady(t.Context()) }, 5*time.Second, 10*time.Millisecond,
		"the store must connect once Redis appears, without a restart")
	response := &responseapi.StoredResponse{ID: "resp_late_redis", Model: "m", Status: "completed", CreatedAt: time.Now().Unix()}
	require.NoError(t, store.StoreResponse(t.Context(), response))
	stored, err := store.GetResponse(t.Context(), response.ID)
	require.NoError(t, err)
	require.Equal(t, response.ID, stored.ID)

	commands := redis.CommandCount()
	time.Sleep(200 * time.Millisecond)
	require.Equal(t, commands, redis.CommandCount(), "a connected store stops probing")
}

// slowProxy forwards to target after stalling each new connection, like a
// dial that first waits out a slow name lookup.
func slowProxy(t *testing.T, target string, stall time.Duration) string {
	t.Helper()
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	t.Cleanup(func() { _ = listener.Close() })
	go func() {
		for {
			client, err := listener.Accept()
			if err != nil {
				return
			}
			go func() {
				defer client.Close()
				time.Sleep(stall)
				upstream, err := net.Dial("tcp", target)
				if err != nil {
					return
				}
				defer upstream.Close()
				go func() { _, _ = io.Copy(upstream, client) }()
				_, _ = io.Copy(client, upstream)
			}()
		}
	}()
	return listener.Addr().String()
}

func TestRedisStoreStartupOutlastsASlowDial(t *testing.T) {
	fastConnectBackoff(t)
	redis := miniredis.RunT(t)
	store, err := OpenRedisStore(StoreConfig{Redis: RedisStoreConfig{Address: slowProxy(t, redis.Addr(), 1500*time.Millisecond), DialTimeout: 2}})
	require.NoError(t, err)
	t.Cleanup(func() { _ = store.Close() })

	store.ConnectInBackground()
	require.Eventually(t, func() bool { return store.StartupReady(t.Context()) }, 5*time.Second, 10*time.Millisecond,
		"a first answer slower than a second must still connect the store")
}

func TestRedisStoreStopsConnectingOnClose(t *testing.T) {
	fastConnectBackoff(t)
	redis := miniredis.RunT(t)
	var pings atomic.Int64
	redis.Server().SetPreHook(func(peer *server.Peer, cmd string, _ ...string) bool {
		if strings.EqualFold(cmd, "ping") {
			pings.Add(1)
			peer.WriteError("LOADING Redis is loading the dataset in memory")
			return true
		}
		return false
	})
	store, err := OpenRedisStore(StoreConfig{Redis: RedisStoreConfig{Address: redis.Addr(), MaxRetries: -1}})
	require.NoError(t, err)

	store.ConnectInBackground()
	require.Eventually(t, func() bool { return pings.Load() >= 2 }, 5*time.Second, 10*time.Millisecond, "a failed start keeps retrying")
	require.NoError(t, store.Close())
	time.Sleep(100 * time.Millisecond)
	settled := pings.Load()
	time.Sleep(200 * time.Millisecond)
	require.Equal(t, settled, pings.Load(), "a closed store stops dialing")
	require.False(t, store.StartupReady(t.Context()))
}

type redisStoreConfigTestCase struct {
	name        string
	config      StoreConfig
	expectError bool
	errorMsg    string
}

func buildRedisStoreConfigTests() []redisStoreConfigTestCase {
	return []redisStoreConfigTestCase{
		{
			name: "valid standalone config",
			config: StoreConfig{
				Enabled:     true,
				TTLSeconds:  3600,
				BackendType: RedisStoreType,
				Redis: RedisStoreConfig{
					Address: "localhost:6379",
					DB:      0,
				},
			},
			expectError: false,
		},
		{
			name: "valid cluster config",
			config: StoreConfig{
				Enabled:     true,
				TTLSeconds:  3600,
				BackendType: RedisStoreType,
				Redis: RedisStoreConfig{
					ClusterMode:      true,
					ClusterAddresses: []string{"node1:6379", "node2:6379"},
					DB:               0,
				},
			},
			expectError: false,
		},
		{
			name: "cluster with non-zero DB",
			config: StoreConfig{
				Enabled:     true,
				TTLSeconds:  3600,
				BackendType: RedisStoreType,
				Redis: RedisStoreConfig{
					ClusterMode:      true,
					ClusterAddresses: []string{"node1:6379"},
					DB:               1,
				},
			},
			expectError: true,
			errorMsg:    "only supports db 0",
		},
		{
			name: "cluster without addresses",
			config: StoreConfig{
				Enabled:     true,
				TTLSeconds:  3600,
				BackendType: RedisStoreType,
				Redis: RedisStoreConfig{
					ClusterMode: true,
					DB:          0,
				},
			},
			expectError: true,
			errorMsg:    "cluster_addresses is empty",
		},
		{
			name: "standalone without address",
			config: StoreConfig{
				Enabled:     true,
				TTLSeconds:  3600,
				BackendType: RedisStoreType,
				Redis: RedisStoreConfig{
					ClusterMode: false,
					DB:          0,
				},
			},
			expectError: true,
			errorMsg:    "address is required",
		},
		{
			name: "invalid DB number",
			config: StoreConfig{
				Enabled:     true,
				TTLSeconds:  3600,
				BackendType: RedisStoreType,
				Redis: RedisStoreConfig{
					Address: "localhost:6379",
					DB:      20,
				},
			},
			expectError: true,
			errorMsg:    "invalid DB number",
		},
	}
}

// TestRedisStoreConfig tests configuration validation and defaults
func TestRedisStoreConfig(t *testing.T) {
	tests := buildRedisStoreConfigTests()

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := validateRedisConfig(tt.config.Redis)
			if tt.expectError {
				require.Error(t, err)
				if tt.errorMsg != "" {
					assert.Contains(t, err.Error(), tt.errorMsg)
				}
			} else {
				require.NoError(t, err)
			}
		})
	}
}

// TestRedisStoreDefaults tests that defaults are applied correctly
func TestRedisStoreDefaults(t *testing.T) {
	cfg := RedisStoreConfig{
		Address: "localhost:6379",
		DB:      0,
	}

	applyRedisConfigDefaults(&cfg)

	assert.Equal(t, "sr:", cfg.KeyPrefix)
	assert.Equal(t, 10, cfg.PoolSize)
	assert.Equal(t, 2, cfg.MinIdleConns)
	assert.Equal(t, 3, cfg.MaxRetries)
	assert.Equal(t, 5, cfg.DialTimeout)
	assert.Equal(t, 3, cfg.ReadTimeout)
	assert.Equal(t, 3, cfg.WriteTimeout)
}

// TestRedisBuildKey tests key construction
func TestRedisBuildKey(t *testing.T) {
	store := &RedisStore{keyPrefix: "sr:"}

	tests := []struct {
		suffix   string
		expected string
	}{
		{
			suffix:   "response:resp_123",
			expected: "sr:response:resp_123",
		},
		{
			suffix:   "conversation:conv_456",
			expected: "sr:conversation:conv_456",
		},
	}

	for _, tt := range tests {
		t.Run(tt.suffix, func(t *testing.T) {
			key := store.buildKey(tt.suffix)
			assert.Equal(t, tt.expected, key)
		})
	}
}

// TestRedisStoreValidation tests input validation
// StorageIntegration: redis
func TestRedisStoreValidation(t *testing.T) {
	storagetest.Require(t, "redis")
	cfg := StoreConfig{
		Enabled:     true,
		TTLSeconds:  3600,
		BackendType: RedisStoreType,
		Redis: RedisStoreConfig{
			Address: storageRedisAddress(),
			DB:      0,
		},
	}

	store, err := NewRedisStore(cfg)
	if err != nil {
		storagetest.Unavailable(t, "redis", fmt.Sprintf("Redis not available: %v", err))
		return
	}
	defer store.Close()

	ctx := context.Background()

	t.Run("store nil response", func(t *testing.T) {
		err := store.StoreResponse(ctx, nil)
		assert.Error(t, err)
		assert.Equal(t, ErrInvalidInput, err)
	})

	t.Run("store response with empty ID", func(t *testing.T) {
		resp := &responseapi.StoredResponse{
			ID: "",
		}
		err := store.StoreResponse(ctx, resp)
		assert.Error(t, err)
		assert.Equal(t, ErrInvalidInput, err)
	})

	t.Run("get response with empty ID", func(t *testing.T) {
		_, err := store.GetResponse(ctx, "")
		assert.Error(t, err)
		assert.Equal(t, ErrInvalidInput, err)
	})

	t.Run("delete response with empty ID", func(t *testing.T) {
		err := store.DeleteResponse(ctx, "")
		assert.Error(t, err)
		assert.Equal(t, ErrInvalidInput, err)
	})

	t.Run("get non-existent response", func(t *testing.T) {
		_, err := store.GetResponse(ctx, "resp_nonexistent")
		assert.Equal(t, ErrNotFound, err)
	})

	t.Run("update non-existent response", func(t *testing.T) {
		resp := &responseapi.StoredResponse{
			ID: "resp_nonexistent",
		}
		err := store.UpdateResponse(ctx, resp)
		assert.Equal(t, ErrNotFound, err)
	})

	t.Run("delete non-existent response", func(t *testing.T) {
		err := store.DeleteResponse(ctx, "resp_nonexistent")
		assert.Equal(t, ErrNotFound, err)
	})
}

// TestRedisKeyPrefix tests custom key prefixes
// StorageIntegration: redis
func TestRedisKeyPrefix(t *testing.T) {
	storagetest.Require(t, "redis")
	tests := []struct {
		name           string
		configPrefix   string
		expectedPrefix string
	}{
		{
			name:           "default prefix",
			configPrefix:   "",
			expectedPrefix: "sr:",
		},
		{
			name:           "custom prefix with colon",
			configPrefix:   "myapp:responses:",
			expectedPrefix: "myapp:responses:",
		},
		{
			name:           "custom prefix without colon",
			configPrefix:   "test",
			expectedPrefix: "test:",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := StoreConfig{
				Enabled:     true,
				TTLSeconds:  3600,
				BackendType: RedisStoreType,
				Redis: RedisStoreConfig{
					Address:   storageRedisAddress(),
					DB:        0,
					KeyPrefix: tt.configPrefix,
				},
			}

			store, err := NewRedisStore(cfg)
			if err != nil {
				storagetest.Unavailable(t, "redis", fmt.Sprintf("Redis not available: %v", err))
				return
			}
			defer store.Close()

			assert.Equal(t, tt.expectedPrefix, store.keyPrefix)
		})
	}
}

// TestRedisStoreIsEnabled tests the IsEnabled method
// StorageIntegration: redis
func TestRedisStoreIsEnabled(t *testing.T) {
	storagetest.Require(t, "redis")
	cfg := StoreConfig{
		Enabled:     true,
		TTLSeconds:  3600,
		BackendType: RedisStoreType,
		Redis: RedisStoreConfig{
			Address: storageRedisAddress(),
			DB:      0,
		},
	}

	store, err := NewRedisStore(cfg)
	if err != nil {
		storagetest.Unavailable(t, "redis", fmt.Sprintf("Redis not available: %v", err))
		return
	}
	defer store.Close()

	assert.True(t, store.IsEnabled())
}

// TestRedisStoreCheckConnection tests connection checking
// StorageIntegration: redis
func TestRedisStoreCheckConnection(t *testing.T) {
	storagetest.Require(t, "redis")
	cfg := StoreConfig{
		Enabled:     true,
		TTLSeconds:  3600,
		BackendType: RedisStoreType,
		Redis: RedisStoreConfig{
			Address: storageRedisAddress(),
			DB:      0,
		},
	}

	store, err := NewRedisStore(cfg)
	if err != nil {
		storagetest.Unavailable(t, "redis", fmt.Sprintf("Redis not available: %v", err))
		return
	}
	defer store.Close()

	ctx := context.Background()
	err = store.CheckConnection(ctx)
	assert.NoError(t, err)
}

// TestConfigPathLoading tests external config file loading
func TestConfigPathLoading(t *testing.T) {
	// Create a temporary directory for config file
	tempDir := t.TempDir()
	configPath := filepath.Join(tempDir, "redis-config.yaml")

	// Create a test config YAML file
	configYAML := `address: redis.example.com:6380
db: 1
pool_size: 20
min_idle_conns: 5
max_retries: 5
dial_timeout: 10
read_timeout: 5
write_timeout: 5
key_prefix: "test:"`

	err := os.WriteFile(configPath, []byte(configYAML), 0o600)
	require.NoError(t, err)

	// Load config from file
	baseCfg := RedisStoreConfig{
		ConfigPath: configPath,
	}
	loadedCfg, err := loadRedisStoreConfig(baseCfg)
	require.NoError(t, err)

	// Verify loaded config values
	assert.Equal(t, "redis.example.com:6380", loadedCfg.Address)
	assert.Equal(t, 1, loadedCfg.DB)
	assert.Equal(t, 20, loadedCfg.PoolSize)
	assert.Equal(t, 5, loadedCfg.MinIdleConns)
	assert.Equal(t, 5, loadedCfg.MaxRetries)
	assert.Equal(t, 10, loadedCfg.DialTimeout)
	assert.Equal(t, 5, loadedCfg.ReadTimeout)
	assert.Equal(t, 5, loadedCfg.WriteTimeout)
	assert.Equal(t, "test:", loadedCfg.KeyPrefix)
}

// TestConfigPathLoadingError tests error handling for invalid config files
func TestConfigPathLoadingError(t *testing.T) {
	t.Run("non-existent file", func(t *testing.T) {
		cfg := RedisStoreConfig{
			ConfigPath: "/nonexistent/config.yaml",
		}
		_, err := loadRedisStoreConfig(cfg)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "failed to read config file")
	})

	t.Run("invalid YAML syntax", func(t *testing.T) {
		tempDir := t.TempDir()
		configPath := filepath.Join(tempDir, "invalid.yaml")

		invalidYAML := `
  address: redis.example.com:6380
  invalid: [unclosed
  db: 1
`
		err := os.WriteFile(configPath, []byte(invalidYAML), 0o600)
		require.NoError(t, err)

		cfg := RedisStoreConfig{
			ConfigPath: configPath,
		}
		_, err = loadRedisStoreConfig(cfg)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "failed to parse config file")
	})
}

// TestTLSConfig tests TLS configuration validation
func TestTLSConfig(t *testing.T) {
	t.Run("TLS enabled without cert paths", func(t *testing.T) {
		cfg := StoreConfig{
			Enabled:     true,
			TTLSeconds:  3600,
			BackendType: RedisStoreType,
			Redis: RedisStoreConfig{
				Address:    "localhost:6379",
				DB:         0,
				TLSEnabled: true,
				// Missing TLSCertPath and TLSKeyPath
			},
		}

		_, err := NewRedisStore(cfg)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "tls_cert_path")
	})

	t.Run("TLS enabled with non-existent cert", func(t *testing.T) {
		cfg := StoreConfig{
			Enabled:     true,
			TTLSeconds:  3600,
			BackendType: RedisStoreType,
			Redis: RedisStoreConfig{
				Address:     "localhost:6379",
				DB:          0,
				TLSEnabled:  true,
				TLSCertPath: "/nonexistent/cert.pem",
				TLSKeyPath:  "/nonexistent/key.pem",
			},
		}

		_, err := NewRedisStore(cfg)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "not found")
	})
}

func storageRedisAddress() string {
	host, port := os.Getenv("REDIS_HOST"), os.Getenv("REDIS_PORT")
	if host == "" {
		host = "localhost"
	}
	if port == "" {
		port = "6379"
	}
	return net.JoinHostPort(host, port)
}
