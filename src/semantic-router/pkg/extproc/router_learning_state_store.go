package extproc

import (
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/redisconn"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

var newRouterSessionStateStore = sessiontelemetry.NewRedisRouterSessionStateStore

// newSharedRouterSessionStateStore builds the state store on global.stores.redis.
var newSharedRouterSessionStateStore = func(shared *config.RedisConnectionConfig, store sessiontelemetry.RedisRouterSessionStoreConfig) (sessiontelemetry.RouterSessionStateStore, error) {
	client, err := redisconn.NewClient(shared, redisconn.Options{Timeout: store.Timeout})
	if err != nil {
		return nil, err
	}
	return sessiontelemetry.NewRedisRouterSessionStateStoreWithClient(client, store)
}

func buildRouterLearningStateStore(cfg *config.RouterConfig) *sessiontelemetry.RouterSessionStateStoreSlot {
	if cfg == nil {
		return nil
	}
	stateConfig := cfg.RouterLearning.StateStore
	switch strings.TrimSpace(stateConfig.Backend) {
	case "", "local":
		return nil
	case "redis":
		timeout := time.Duration(stateConfig.TimeoutMS) * time.Millisecond
		ttl := time.Duration(stateConfig.TTLSeconds) * time.Second
		storeConfig := sessiontelemetry.RedisRouterSessionStoreConfig{
			Address:   stateConfig.Redis.Address,
			Password:  stateConfig.Redis.Password,
			Database:  stateConfig.Redis.Database,
			Timeout:   timeout,
			TTL:       ttl,
			KeyPrefix: stateConfig.Redis.KeyPrefix,
		}
		var store sessiontelemetry.RouterSessionStateStore
		var err error
		// A state store without an address of its own uses global.stores.redis.
		if strings.TrimSpace(stateConfig.Redis.Address) == "" && cfg.SharedRedis.Configured() {
			store, err = newSharedRouterSessionStateStore(cfg.SharedRedis, storeConfig)
		} else {
			store, err = newRouterSessionStateStore(storeConfig)
		}
		if err != nil {
			logging.ComponentWarnEvent("extproc", "router_learning_state_store_fail_open", map[string]interface{}{
				"backend": "redis",
				"error":   err.Error(),
			})
			return nil
		}
		return sessiontelemetry.NewRouterSessionStateStoreSlot(store)
	}
	return nil
}

func publishRouterLearningStateStore(router *OpenAIRouter) {
	if router == nil {
		return
	}
	sessiontelemetry.PublishRouterSessionStateStore(router.routerSessionStateStore)
	if router.routerSessionStateStore != nil {
		logging.ComponentEvent("extproc", "router_learning_state_store_initialized", map[string]interface{}{
			"backend": "redis",
		})
	}
}
