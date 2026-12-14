package extproc

import (
	"context"
	"fmt"
	"os"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/redisconn"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responsestore"
)

// A policy reload preserves local Responses, including writes by requests
// still leased to the previous generation. Only the unpublished filter changes.
func (r *OpenAIRouter) inheritResponseMemory(previous *OpenAIRouter) {
	if r == nil || previous == nil || r.ResponseAPIFilter == nil || previous.ResponseAPIFilter == nil {
		return
	}
	next, ok := r.ResponseAPIFilter.store.(*responsestore.MemoryStore)
	old, wasMemory := previous.ResponseAPIFilter.store.(*responsestore.MemoryStore)
	if !ok || !wasMemory || old == next {
		return
	}
	if shared, compatible := old.ShareIfCompatible(next); compatible {
		_ = next.Close()
		r.ResponseAPIFilter.store = shared
	}
}

// createResponseStore creates a response store based on configuration.
func createResponseStore(cfg *config.RouterConfig) (responsestore.ResponseStore, error) {
	storeConfig := responsestore.StoreConfig{
		Enabled:     true,
		TTLSeconds:  cfg.ResponseAPI.TTLSeconds,
		BackendType: responsestore.StoreBackendType(cfg.ResponseAPI.StoreBackend),
		Memory: responsestore.MemoryStoreConfig{
			MaxResponses: cfg.ResponseAPI.MaxResponses,
		},
		Redis: responsestore.RedisStoreConfig{
			Address:          cfg.ResponseAPI.Redis.Address,
			Password:         cfg.ResponseAPI.Redis.Password,
			DB:               cfg.ResponseAPI.Redis.DB,
			KeyPrefix:        cfg.ResponseAPI.Redis.KeyPrefix,
			ClusterMode:      cfg.ResponseAPI.Redis.ClusterMode,
			ClusterAddresses: cfg.ResponseAPI.Redis.ClusterAddresses,
			PoolSize:         cfg.ResponseAPI.Redis.PoolSize,
			MinIdleConns:     cfg.ResponseAPI.Redis.MinIdleConns,
			MaxRetries:       cfg.ResponseAPI.Redis.MaxRetries,
			DialTimeout:      cfg.ResponseAPI.Redis.DialTimeout,
			ReadTimeout:      cfg.ResponseAPI.Redis.ReadTimeout,
			WriteTimeout:     cfg.ResponseAPI.Redis.WriteTimeout,
			FailoverBudget:   cfg.ResponseAPI.Redis.FailoverBudget,
			TLSEnabled:       cfg.ResponseAPI.Redis.TLSEnabled,
			TLSCertPath:      cfg.ResponseAPI.Redis.TLSCertPath,
			TLSKeyPath:       cfg.ResponseAPI.Redis.TLSKeyPath,
			TLSCAPath:        cfg.ResponseAPI.Redis.TLSCAPath,
			ConfigPath:       cfg.ResponseAPI.Redis.ConfigPath,
		},
	}

	if storeConfig.BackendType == responsestore.RedisStoreType {
		sealer, err := responseRecordSealer(cfg.ResponseAPI.Encryption)
		if err != nil {
			return nil, err
		}
		storeConfig.Sealer = sealer
		// A Redis store without an address or cluster of its own uses
		// global.stores.redis.
		if usesSharedRedis(cfg) {
			client, err := redisconn.NewClient(cfg.SharedRedis, responseStoreRedisOptions(cfg.ResponseAPI.Redis))
			if err != nil {
				return nil, err
			}
			storeConfig.Client = client
		}
		store, err := responsestore.OpenRedisStore(storeConfig)
		if err != nil {
			return nil, err
		}
		// Warm the startup check before admitting concurrent requests. A
		// failed ping leaves the client available for a later Responses call.
		store.StartupReady(context.Background())
		return store, nil
	}
	return responsestore.NewStore(storeConfig)
}

// responseStoreRedisOptions carries the Response API's Redis settings that
// still apply on the shared connection: its pool, retries and timeouts
// (seconds).
func responseStoreRedisOptions(redis config.ResponseAPIRedisConfig) redisconn.Options {
	seconds := func(n int) time.Duration { return time.Duration(n) * time.Second }
	return redisconn.Options{
		PoolSize: redis.PoolSize, MaxRetries: redis.MaxRetries,
		DialTimeout: seconds(redis.DialTimeout), ReadTimeout: seconds(redis.ReadTimeout), WriteTimeout: seconds(redis.WriteTimeout),
	}
}

// responseRecordSealer reads response_api.encryption's keys from the
// environment; nil when encryption is off. A named key that is unset or not 32
// bytes fails the store, so Responses never fall back to plain records.
func responseRecordSealer(e *config.ResponseAPIEncryptionConfig) (*responsestore.RecordSealer, error) {
	if !e.Configured() {
		return nil, nil
	}
	key, err := responseRecordKey(e.KeyEnv)
	if err != nil {
		return nil, err
	}
	var previous []byte
	if e.PreviousKeyEnv != "" {
		if previous, err = responseRecordKey(e.PreviousKeyEnv); err != nil {
			return nil, err
		}
	}
	return responsestore.NewRecordSealer(key, previous)
}

func responseRecordKey(name string) ([]byte, error) {
	value, ok := os.LookupEnv(name)
	if !ok || value == "" {
		return nil, fmt.Errorf("response_api.encryption: environment variable %s is not set", name)
	}
	key, err := responsestore.ParseRecordKey(value)
	if err != nil {
		return nil, fmt.Errorf("response_api.encryption: %s: %w", name, err)
	}
	return key, nil
}

// usesSharedRedis reports whether the Response API's Redis store names no
// connection of its own (address, cluster or external config file) and
// global.stores.redis is configured.
func usesSharedRedis(cfg *config.RouterConfig) bool {
	redis := cfg.ResponseAPI.Redis
	return cfg.SharedRedis.Configured() && redis.Address == "" && !redis.ClusterMode && redis.ConfigPath == ""
}
