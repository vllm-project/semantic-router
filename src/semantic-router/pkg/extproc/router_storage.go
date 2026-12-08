package extproc

import (
	"context"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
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
			TLSEnabled:       cfg.ResponseAPI.Redis.TLSEnabled,
			TLSCertPath:      cfg.ResponseAPI.Redis.TLSCertPath,
			TLSKeyPath:       cfg.ResponseAPI.Redis.TLSKeyPath,
			TLSCAPath:        cfg.ResponseAPI.Redis.TLSCAPath,
			ConfigPath:       cfg.ResponseAPI.Redis.ConfigPath,
		},
	}

	if storeConfig.BackendType == responsestore.RedisStoreType {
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
