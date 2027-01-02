package responsestore

import (
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"errors"
	"fmt"
	"math/rand/v2"
	"os"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/redis/go-redis/v9"
	"sigs.k8s.io/yaml"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
)

// RedisStore implements the CombinedStore interface using Redis as the backend.
// It supports both standalone Redis and Redis Cluster deployments.
type RedisStore struct {
	client    redis.UniversalClient // Works with both standalone and cluster
	config    RedisStoreConfig
	keyPrefix string
	ttl       time.Duration
	enabled   bool
	sealer    *RecordSealer // nil: records are stored as JSON

	connected  atomic.Bool // Latched after the first successful ping.
	connecting sync.Once
	stop       chan struct{}
	stopOnce   sync.Once
}

// A failed start keeps dialing with full-jitter exponential backoff.
var (
	connectBackoffMin = 250 * time.Millisecond
	connectBackoffMax = 2 * time.Second
)

const (
	// ResponseKeyPrefix for response keys
	// Combined with key_prefix (default "sr:"): sr:response:resp_xxxxx
	ResponseKeyPrefix = "response:"

	// ConversationKeyPrefix for conversation keys
	// Combined with key_prefix (default "sr:"): sr:conversation:conv_xxxxx
	ConversationKeyPrefix = "conversation:"
)

// NewRedisStore creates a store and requires Redis to be reachable immediately.
func NewRedisStore(config StoreConfig) (*RedisStore, error) {
	store, err := OpenRedisStore(config)
	if err != nil {
		return nil, err
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := store.CheckConnection(ctx); err != nil {
		_ = store.Close()
		return nil, fmt.Errorf("failed to connect to Redis: %w", err)
	}
	return store, nil
}

// OpenRedisStore validates the configuration and creates a reusable client.
// A Router that can start before Redis calls ConnectInBackground, and gates the
// Responses requests that need the store, and its first readiness, on
// StartupReady.
func OpenRedisStore(config StoreConfig) (*RedisStore, error) {
	logging.ComponentEvent("responsestore", "redis_store_init_started", map[string]interface{}{
		"cluster_mode":    config.Redis.ClusterMode,
		"external_config": config.Redis.ConfigPath != "",
		"ttl_seconds":     config.TTLSeconds,
	})

	ttl := DefaultTTL
	if config.TTLSeconds > 0 {
		ttl = time.Duration(config.TTLSeconds) * time.Second
	}

	finalCfg, client, err := openRedisClient(config)
	if err != nil {
		return nil, err
	}

	keyPrefix := finalCfg.KeyPrefix
	if !strings.HasSuffix(keyPrefix, ":") {
		keyPrefix += ":"
	}

	store := &RedisStore{
		client:    client,
		config:    finalCfg,
		keyPrefix: keyPrefix,
		ttl:       ttl,
		enabled:   true,
		sealer:    config.Sealer,
		stop:      make(chan struct{}),
	}

	mode := "standalone"
	if finalCfg.ClusterMode {
		mode = "cluster"
	}
	logging.ComponentEvent("responsestore", "redis_store_initialized", map[string]interface{}{
		"mode":         mode,
		"cluster_mode": finalCfg.ClusterMode,
		"key_prefix":   keyPrefix,
		"ttl_seconds":  ttl.Seconds(),
		"pool_size":    finalCfg.PoolSize,
		"sealed":       config.Sealer != nil,
	})

	return store, nil
}

func loadRedisStoreConfig(cfg RedisStoreConfig) (RedisStoreConfig, error) {
	// If no external config, return inline config as-is
	if cfg.ConfigPath == "" {
		logging.ComponentDebugEvent("responsestore", "redis_store_config_source_selected", map[string]interface{}{
			"source": "inline",
		})
		return cfg, nil
	}

	// Load external configuration
	logging.ComponentDebugEvent("responsestore", "redis_store_config_source_selected", map[string]interface{}{
		"source":      "file",
		"config_path": cfg.ConfigPath,
	})

	data, err := os.ReadFile(cfg.ConfigPath)
	if err != nil {
		return cfg, fmt.Errorf("failed to read config file %s: %w", cfg.ConfigPath, err)
	}

	var fileCfg RedisStoreConfig
	if err := yaml.Unmarshal(data, &fileCfg); err != nil {
		return cfg, fmt.Errorf("failed to parse config file %s: %w", cfg.ConfigPath, err)
	}

	logging.ComponentDebugEvent("responsestore", "redis_store_config_loaded", map[string]interface{}{
		"cluster_mode": fileCfg.ClusterMode,
		"address":      fileCfg.Address,
		"nodes":        len(fileCfg.ClusterAddresses),
	})

	// External file takes precedence
	return fileCfg, nil
}

func validateRedisConfig(cfg RedisStoreConfig) error {
	// Cluster mode validation
	if cfg.ClusterMode {
		// Cluster requires ClusterAddresses
		if len(cfg.ClusterAddresses) == 0 {
			return fmt.Errorf("cluster_mode is true but cluster_addresses is empty")
		}
		// Cluster only supports DB 0
		if cfg.DB != 0 {
			return fmt.Errorf("redis cluster only supports db 0, got db: %d", cfg.DB)
		}
	} else if cfg.Address == "" {
		// Standalone requires Address
		return fmt.Errorf("address is required for standalone Redis")
	}

	// DB range validation (0-15 for standalone)
	if cfg.DB < 0 || cfg.DB > 15 {
		return fmt.Errorf("invalid DB number %d (must be 0-15)", cfg.DB)
	}

	// TLS validation
	if cfg.TLSEnabled {
		if cfg.TLSCertPath == "" || cfg.TLSKeyPath == "" {
			return fmt.Errorf("tls_cert_path and tls_key_path are required when TLS is enabled")
		}
		// Check if cert files exist
		if _, err := os.Stat(cfg.TLSCertPath); os.IsNotExist(err) {
			return fmt.Errorf("TLS cert file not found: %s", cfg.TLSCertPath)
		}
		if _, err := os.Stat(cfg.TLSKeyPath); os.IsNotExist(err) {
			return fmt.Errorf("TLS key file not found: %s", cfg.TLSKeyPath)
		}
	}

	return nil
}

func applyRedisConfigDefaults(cfg *RedisStoreConfig) {
	if cfg.KeyPrefix == "" {
		cfg.KeyPrefix = "sr:" // Base prefix only, types are added by constants
	}
	if cfg.PoolSize == 0 {
		cfg.PoolSize = 10
	}
	if cfg.MinIdleConns == 0 {
		cfg.MinIdleConns = 2
	}
	if cfg.MaxRetries == 0 {
		cfg.MaxRetries = 3
	}
	if cfg.DialTimeout == 0 {
		cfg.DialTimeout = 5
	}
	if cfg.ReadTimeout == 0 {
		cfg.ReadTimeout = 3
	}
	if cfg.WriteTimeout == 0 {
		cfg.WriteTimeout = 3
	}
}

// openRedisClient is the store's settings and client: config's Client with
// Redis's defaults when the caller supplies one, else a client of Redis's own
// address or cluster.
func openRedisClient(config StoreConfig) (RedisStoreConfig, redis.UniversalClient, error) {
	if config.Client != nil {
		finalCfg := config.Redis
		applyRedisConfigDefaults(&finalCfg)
		return finalCfg, config.Client, nil
	}
	finalCfg, err := loadRedisStoreConfig(config.Redis)
	if err != nil {
		return RedisStoreConfig{}, nil, fmt.Errorf("failed to load Redis config: %w", err)
	}
	if validateErr := validateRedisConfig(finalCfg); validateErr != nil {
		return RedisStoreConfig{}, nil, fmt.Errorf("invalid Redis config: %w", validateErr)
	}
	applyRedisConfigDefaults(&finalCfg)
	client, err := createRedisClient(finalCfg)
	if err != nil {
		return RedisStoreConfig{}, nil, fmt.Errorf("failed to create Redis client: %w", err)
	}
	return finalCfg, client, nil
}

// createRedisClient creates a Redis client (standalone or cluster) based on configuration.
func createRedisClient(cfg RedisStoreConfig) (redis.UniversalClient, error) {
	// Build TLS config if enabled
	var tlsConfig *tls.Config
	if cfg.TLSEnabled {
		cert, err := tls.LoadX509KeyPair(cfg.TLSCertPath, cfg.TLSKeyPath)
		if err != nil {
			return nil, fmt.Errorf("failed to load TLS certificate: %w", err)
		}

		tlsConfig = &tls.Config{
			Certificates: []tls.Certificate{cert},
		}

		// Load CA certificate if provided
		if cfg.TLSCAPath != "" {
			caCert, err := os.ReadFile(cfg.TLSCAPath)
			if err != nil {
				return nil, fmt.Errorf("failed to read CA certificate: %w", err)
			}
			caCertPool := x509.NewCertPool()
			if !caCertPool.AppendCertsFromPEM(caCert) {
				return nil, fmt.Errorf("failed to parse CA certificate")
			}
			tlsConfig.RootCAs = caCertPool
		}

		logging.ComponentDebugEvent("responsestore", "redis_store_tls_enabled", map[string]interface{}{
			"ca_configured": cfg.TLSCAPath != "",
		})
	}

	// Create client based on mode
	if cfg.ClusterMode {
		logging.ComponentDebugEvent("responsestore", "redis_client_create_started", map[string]interface{}{
			"mode":      "cluster",
			"nodes":     len(cfg.ClusterAddresses),
			"pool_size": cfg.PoolSize,
		})

		return redis.NewClusterClient(&redis.ClusterOptions{
			ContextTimeoutEnabled: true,
			Addrs:                 cfg.ClusterAddresses,
			Password:              cfg.Password,
			PoolSize:              cfg.PoolSize,
			MinIdleConns:          cfg.MinIdleConns,
			MaxRetries:            cfg.MaxRetries,
			DialTimeout:           time.Duration(cfg.DialTimeout) * time.Second,
			ReadTimeout:           time.Duration(cfg.ReadTimeout) * time.Second,
			WriteTimeout:          time.Duration(cfg.WriteTimeout) * time.Second,
			TLSConfig:             tlsConfig,
		}), nil
	}

	// Standalone mode
	logging.ComponentDebugEvent("responsestore", "redis_client_create_started", map[string]interface{}{
		"mode":      "standalone",
		"address":   cfg.Address,
		"db":        cfg.DB,
		"pool_size": cfg.PoolSize,
	})

	return redis.NewClient(&redis.Options{
		ContextTimeoutEnabled: true,
		Addr:                  cfg.Address,
		Password:              cfg.Password,
		DB:                    cfg.DB,
		PoolSize:              cfg.PoolSize,
		MinIdleConns:          cfg.MinIdleConns,
		MaxRetries:            cfg.MaxRetries,
		DialTimeout:           time.Duration(cfg.DialTimeout) * time.Second,
		ReadTimeout:           time.Duration(cfg.ReadTimeout) * time.Second,
		WriteTimeout:          time.Duration(cfg.WriteTimeout) * time.Second,
		TLSConfig:             tlsConfig,
	}), nil
}

// budget is how long one operation waits out a failover: failover_budget
// when set, else failoverBudget.
func (s *RedisStore) budget() time.Duration {
	if s.config.FailoverBudget > 0 {
		return time.Duration(s.config.FailoverBudget) * time.Second
	}
	return failoverBudget
}

// buildKey constructs a Redis key with the proper prefix.
func (s *RedisStore) buildKey(suffix string) string {
	return s.keyPrefix + suffix
}

func (s *RedisStore) CheckConnection(ctx context.Context) error {
	if !s.enabled {
		return fmt.Errorf("redis store is disabled")
	}

	// Use PING command to test connection
	if err := s.client.Ping(ctx).Err(); err != nil {
		return fmt.Errorf("redis ping failed: %w", err)
	}

	logging.Debugf("RedisStore: connection check passed")
	s.connected.Store(true)
	return nil
}

// StartupReady reports whether Redis has answered since the store opened. It
// never dials, so requests and readiness probes don't wait on Redis.
func (s *RedisStore) StartupReady(context.Context) bool {
	return s.connected.Load()
}

// ConnectInBackground dials Redis until it first answers or the store closes.
// Once connected, failover retries in each operation cover later outages.
func (s *RedisStore) ConnectInBackground() {
	s.connecting.Do(func() { go s.connectUntilReady() })
}

func (s *RedisStore) connectUntilReady() {
	backoff := connectBackoffMin
	for attempt := 1; ; attempt++ {
		ctx, cancel := context.WithTimeout(context.Background(), s.connectTimeout())
		err := s.CheckConnection(ctx)
		cancel()
		if err == nil {
			if attempt > 1 {
				logging.ComponentEvent("responsestore", "redis_store_startup_recovered", map[string]interface{}{"attempts": attempt})
			}
			return
		}
		if attempt == 1 {
			logging.ComponentWarnEvent("responsestore", "redis_store_startup_unavailable", map[string]interface{}{"error": err.Error()})
		} else {
			logging.ComponentDebugEvent("responsestore", "redis_store_startup_retry", map[string]interface{}{"attempt": attempt, "error": err.Error()})
		}
		delay := backoff/2 + rand.N(backoff/2+1)
		backoff = min(2*backoff, connectBackoffMax)
		select {
		case <-s.stop:
			return
		case <-time.After(delay):
		}
	}
}

// connectTimeout covers a Sentinel lookup and a primary dial, each of which
// may wait out a slow name lookup.
func (s *RedisStore) connectTimeout() time.Duration {
	dial := 5 * time.Second
	if s.config.DialTimeout > 0 {
		dial = time.Duration(s.config.DialTimeout) * time.Second
	}
	return 2 * dial
}

func (s *RedisStore) Close() error {
	if s.stop != nil {
		s.stopOnce.Do(func() { close(s.stop) })
	}
	if s.client != nil {
		logging.Infof("RedisStore: closing connection")
		return s.client.Close()
	}
	return nil
}

func (s *RedisStore) IsEnabled() bool {
	return s.enabled
}

// Response Store Methods

func (s *RedisStore) StoreResponse(ctx context.Context, response *responseapi.StoredResponse) error {
	if !s.enabled {
		return ErrStoreDisabled
	}
	if response == nil || response.ID == "" {
		return ErrInvalidInput
	}

	key := s.buildKey(ResponseKeyPrefix + response.ID)

	data, err := s.encode(key, response)
	if err != nil {
		return fmt.Errorf("failed to serialize response: %w", err)
	}

	// A create cut off by a failover is sent again. Response IDs are unique,
	// so finding the key on a later attempt means an earlier attempt landed;
	// a conflict on the first attempt is still ErrAlreadyExists.
	var created bool
	attempts := 0
	err = rideFailover(ctx, s.budget(), true, func(ctx context.Context) (err error) {
		attempts++
		created, err = s.client.SetNX(ctx, key, data, s.ttl).Result()
		return err
	})
	if err == nil && !created && attempts > 1 {
		created = true
	}
	if err != nil {
		return fmt.Errorf("failed to store response in Redis: %w", err)
	}
	if !created {
		return ErrAlreadyExists
	}
	return nil
}

func (s *RedisStore) GetResponse(ctx context.Context, responseID string) (*responseapi.StoredResponse, error) {
	if !s.enabled {
		return nil, ErrStoreDisabled
	}
	if responseID == "" {
		return nil, ErrInvalidInput
	}

	var response *responseapi.StoredResponse
	err := rideFailover(ctx, s.budget(), true, func(ctx context.Context) (err error) {
		response, err = s.readResponse(ctx, s.client, s.buildKey(ResponseKeyPrefix+responseID))
		return err
	})
	return response, err
}

func (s *RedisStore) readResponse(ctx context.Context, reader redis.Cmdable, key string) (*responseapi.StoredResponse, error) {
	data, err := reader.Get(ctx, key).Bytes()
	if err != nil {
		if errors.Is(err, redis.Nil) {
			return nil, ErrNotFound
		}
		return nil, fmt.Errorf("failed to get response from Redis: %w", err)
	}

	var response responseapi.StoredResponse
	if err := s.decode(key, data, &response); err != nil {
		return nil, fmt.Errorf("failed to deserialize response: %w", err)
	}

	return &response, nil
}

func (s *RedisStore) UpdateResponse(ctx context.Context, response *responseapi.StoredResponse) error {
	if !s.enabled {
		return ErrStoreDisabled
	}
	if response == nil || response.ID == "" {
		return ErrInvalidInput
	}

	key := s.buildKey(ResponseKeyPrefix + response.ID)

	return s.changeResponse(ctx, key, func(ctx context.Context, current *responseapi.StoredResponse, pipe redis.Pipeliner) error {
		updated := *response
		updated.Origin = current.Origin
		updated.TTL = current.TTL
		data, err := s.encode(key, &updated)
		if err != nil {
			return fmt.Errorf("failed to serialize response: %w", err)
		}
		pipe.Set(ctx, key, data, redis.KeepTTL)
		return nil
	})
}

// changeResponse watches just the response's own key, including in Cluster
// mode. If the value changes or expires before EXEC, retry against the new
// value so neither an update nor a deletion acts on a different origin.
func (s *RedisStore) changeResponse(ctx context.Context, key string, change func(context.Context, *responseapi.StoredResponse, redis.Pipeliner) error) error {
	ctx, cancel := context.WithTimeout(ctx, s.budget())
	defer cancel()
	for range 3 {
		err := rideFailover(ctx, s.budget(), false, func(ctx context.Context) error {
			return s.client.Watch(ctx, func(tx *redis.Tx) error {
				current, err := s.readResponse(ctx, tx, key)
				if err != nil {
					return err
				}
				_, err = tx.TxPipelined(ctx, func(pipe redis.Pipeliner) error { return change(ctx, current, pipe) })
				return err
			}, key)
		})
		if !errors.Is(err, redis.TxFailedErr) {
			return err
		}
	}
	return redis.TxFailedErr
}

func (s *RedisStore) DeleteResponseIf(ctx context.Context, responseID string, authorize func(responseapi.ResponseOrigin) error) error {
	if !s.enabled {
		return ErrStoreDisabled
	}
	if authorize == nil {
		return ErrInvalidInput
	}
	if responseID == "" {
		return ErrInvalidID
	}
	key := s.buildKey(ResponseKeyPrefix + responseID)
	return s.changeResponse(ctx, key, func(ctx context.Context, current *responseapi.StoredResponse, pipe redis.Pipeliner) error {
		if err := authorize(current.Origin); err != nil {
			return err
		}
		pipe.Del(ctx, key)
		return nil
	})
}

func (s *RedisStore) DeleteResponse(ctx context.Context, responseID string) error {
	if !s.enabled {
		return ErrStoreDisabled
	}
	if responseID == "" {
		return ErrInvalidInput
	}

	key := s.buildKey(ResponseKeyPrefix + responseID)

	var deleted int64
	err := rideFailover(ctx, s.budget(), true, func(ctx context.Context) (err error) {
		deleted, err = s.client.Del(ctx, key).Result()
		return err
	})
	if err != nil {
		return fmt.Errorf("failed to delete response from Redis: %w", err)
	}
	if deleted == 0 {
		return ErrNotFound
	}

	return nil
}

// GetConversationChain retrieves the full conversation chain for a response.
// It follows the previous_response_id links backwards to build the complete history.
func (s *RedisStore) GetConversationChain(ctx context.Context, responseID string) ([]*responseapi.StoredResponse, error) {
	return s.ReadAuthorizedChain(ctx, responseID, func(responseapi.ResponseOrigin) error { return nil })
}

func (s *RedisStore) ReadAuthorizedChain(ctx context.Context, responseID string, authorize func(responseapi.ResponseOrigin) error) ([]*responseapi.StoredResponse, error) {
	if !s.enabled {
		return nil, ErrStoreDisabled
	}
	if authorize == nil {
		return nil, ErrInvalidInput
	}
	if responseID == "" {
		return nil, ErrInvalidInput
	}

	// A single walk both validates the links and reads the objects, so a node
	// that expires between two passes cannot shorten the chain silently.
	ctx, cancel := context.WithTimeout(ctx, s.budget())
	defer cancel()
	return s.collectChainResponses(ctx, responseID, authorize)
}

func (s *RedisStore) ListResponsesByConversation(ctx context.Context, conversationID string, opts ListOptions) ([]*responseapi.StoredResponse, error) {
	if !s.enabled {
		return nil, ErrStoreDisabled
	}
	if conversationID == "" {
		return nil, ErrInvalidInput
	}

	// Use SCAN to find all response keys
	pattern := s.buildKey(ResponseKeyPrefix + "*")
	var responses []*responseapi.StoredResponse

	iter := s.client.Scan(ctx, 0, pattern, 0).Iterator()
	for iter.Next(ctx) {
		key := iter.Val()

		// Get response
		data, err := s.client.Get(ctx, key).Bytes()
		if err != nil {
			continue // Skip errors (key might have expired)
		}

		var response responseapi.StoredResponse
		if err := s.decode(key, data, &response); err != nil {
			continue
		}

		if response.ConversationID == conversationID {
			responses = append(responses, &response)
		}
	}

	if err := iter.Err(); err != nil {
		return nil, fmt.Errorf("failed to scan responses: %w", err)
	}

	responses = ApplyListOptions(responses, opts)

	return responses, nil
}

// Conversation Store Methods

func (s *RedisStore) CreateConversation(ctx context.Context, conversation *responseapi.StoredConversation) error {
	if !s.enabled {
		return ErrStoreDisabled
	}
	if conversation == nil || conversation.ID == "" {
		return ErrInvalidInput
	}

	key := s.buildKey(ConversationKeyPrefix + conversation.ID)

	ctx, cancel := context.WithTimeout(ctx, s.budget())
	defer cancel()
	var exists int64
	err := rideFailover(ctx, s.budget(), true, func(ctx context.Context) (err error) {
		exists, err = s.client.Exists(ctx, key).Result()
		return err
	})
	if err != nil {
		return fmt.Errorf("failed to check conversation existence: %w", err)
	}
	if exists > 0 {
		return ErrAlreadyExists
	}

	data, err := s.encode(key, conversation)
	if err != nil {
		return fmt.Errorf("failed to serialize conversation: %w", err)
	}

	if err := rideFailover(ctx, s.budget(), true, func(ctx context.Context) error { return s.client.Set(ctx, key, data, s.ttl).Err() }); err != nil {
		return fmt.Errorf("failed to store conversation in Redis: %w", err)
	}

	return nil
}

func (s *RedisStore) GetConversation(ctx context.Context, conversationID string) (*responseapi.StoredConversation, error) {
	if !s.enabled {
		return nil, ErrStoreDisabled
	}
	if conversationID == "" {
		return nil, ErrInvalidInput
	}

	key := s.buildKey(ConversationKeyPrefix + conversationID)

	var data []byte
	err := rideFailover(ctx, s.budget(), true, func(ctx context.Context) (err error) {
		data, err = s.client.Get(ctx, key).Bytes()
		return err
	})
	if err != nil {
		if errors.Is(err, redis.Nil) {
			return nil, ErrNotFound
		}
		return nil, fmt.Errorf("failed to get conversation from Redis: %w", err)
	}

	var conversation responseapi.StoredConversation
	if err := s.decode(key, data, &conversation); err != nil {
		return nil, fmt.Errorf("failed to deserialize conversation: %w", err)
	}

	return &conversation, nil
}

func (s *RedisStore) UpdateConversation(ctx context.Context, conversation *responseapi.StoredConversation) error {
	if !s.enabled {
		return ErrStoreDisabled
	}
	if conversation == nil || conversation.ID == "" {
		return ErrInvalidInput
	}

	key := s.buildKey(ConversationKeyPrefix + conversation.ID)

	ctx, cancel := context.WithTimeout(ctx, s.budget())
	defer cancel()
	var exists int64
	err := rideFailover(ctx, s.budget(), true, func(ctx context.Context) (err error) {
		exists, err = s.client.Exists(ctx, key).Result()
		return err
	})
	if err != nil {
		return fmt.Errorf("failed to check conversation existence: %w", err)
	}
	if exists == 0 {
		return ErrNotFound
	}

	data, err := s.encode(key, conversation)
	if err != nil {
		return fmt.Errorf("failed to serialize conversation: %w", err)
	}

	if err := rideFailover(ctx, s.budget(), true, func(ctx context.Context) error { return s.client.Set(ctx, key, data, s.ttl).Err() }); err != nil {
		return fmt.Errorf("failed to update conversation in Redis: %w", err)
	}

	return nil
}

func (s *RedisStore) DeleteConversation(ctx context.Context, conversationID string, deleteResponses bool) error {
	if !s.enabled {
		return ErrStoreDisabled
	}
	if conversationID == "" {
		return ErrInvalidInput
	}

	convKey := s.buildKey(ConversationKeyPrefix + conversationID)
	deleted, err := s.client.Del(ctx, convKey).Result()
	if err != nil {
		return fmt.Errorf("failed to delete conversation from Redis: %w", err)
	}
	if deleted == 0 {
		return ErrNotFound
	}

	// Optionally delete all responses in the conversation
	if deleteResponses {
		responses, err := s.ListResponsesByConversation(ctx, conversationID, ListOptions{})
		if err != nil {
			return fmt.Errorf("failed to list responses for deletion: %w", err)
		}

		for _, resp := range responses {
			if err := s.DeleteResponse(ctx, resp.ID); err != nil && !errors.Is(err, ErrNotFound) {
				logging.Warnf("RedisStore: failed to delete response %s: %v", resp.ID, err)
			}
		}
	}

	return nil
}

func (s *RedisStore) ListConversations(ctx context.Context, opts ListOptions) ([]*responseapi.StoredConversation, error) {
	if !s.enabled {
		return nil, ErrStoreDisabled
	}

	pattern := s.buildKey(ConversationKeyPrefix + "*")
	var conversations []*responseapi.StoredConversation

	iter := s.client.Scan(ctx, 0, pattern, 0).Iterator()
	for iter.Next(ctx) {
		key := iter.Val()

		data, err := s.client.Get(ctx, key).Bytes()
		if err != nil {
			continue
		}

		var conversation responseapi.StoredConversation
		if err := s.decode(key, data, &conversation); err != nil {
			continue
		}

		conversations = append(conversations, &conversation)
	}

	if err := iter.Err(); err != nil {
		return nil, fmt.Errorf("failed to scan conversations: %w", err)
	}

	// Apply list options (limit, pagination)
	conversations = ApplyConvListOptions(conversations, opts)

	return conversations, nil
}

// AddResponseToConversation adds a response ID to a conversation.
func (s *RedisStore) AddResponseToConversation(ctx context.Context, conversationID, responseID string) error {
	if !s.enabled {
		return ErrStoreDisabled
	}
	if conversationID == "" || responseID == "" {
		return ErrInvalidInput
	}

	// This is automatically handled by the conversation chain via previous_response_id
	// This method can be used to update conversation metadata if needed
	return nil
}

// Helper methods

// encode serializes a record as it is stored under key: sealed when the store
// has a key.
func (s *RedisStore) encode(key string, record any) ([]byte, error) {
	data, err := json.Marshal(record)
	if err != nil {
		return nil, err
	}
	return s.sealer.seal(key, data)
}

// decode reads a record stored under key, sealed or written before sealing.
func (s *RedisStore) decode(key string, stored []byte, record any) error {
	data, err := s.sealer.open(key, stored)
	if err != nil {
		return err
	}
	return json.Unmarshal(data, record)
}

// collectChainResponses follows the previous_response_id links backwards and
// returns the responses in chronological order.
func (s *RedisStore) collectChainResponses(ctx context.Context, startID string, authorize func(responseapi.ResponseOrigin) error) ([]*responseapi.StoredResponse, error) {
	var chain []*responseapi.StoredResponse
	currentID := startID
	visited := make(map[string]bool)

	// Maximum chain length to prevent infinite loops
	const maxChainLength = 1000

	for currentID != "" && len(chain) < maxChainLength {
		// Prevent circular references. A cycle is corrupt data: the conversation
		// it describes cannot be reconstructed, so it fails instead of serving a
		// prefix of it.
		if visited[currentID] {
			logging.Warnf("RedisStore: circular reference detected at %s", currentID)
			return nil, fmt.Errorf("response chain loops back to %s", currentID)
		}
		visited[currentID] = true

		response, err := s.GetResponse(ctx, currentID)
		if err != nil {
			if errors.Is(err, ErrNotFound) {
				// A gap anywhere in the chain leaves the history incomplete. The
				// caller answers previous_response_not_found instead of continuing
				// with the remainder as if it were the whole conversation.
				logging.Warnf("RedisStore: response %s not found in chain", currentID)
				return nil, ErrNotFound
			}
			return nil, fmt.Errorf("failed to fetch response %s: %w", currentID, err)
		}

		if err := authorize(response.Origin); err != nil {
			return nil, err
		}
		chain = append(chain, response)
		currentID = response.PreviousResponseID
	}

	if currentID != "" {
		// The walk stopped at the cap with history still ahead of it.
		return nil, fmt.Errorf("response chain is longer than %d entries", maxChainLength)
	}
	// The links are followed from the leaf to the root, so reverse once.
	slices.Reverse(chain)
	return chain, nil
}
