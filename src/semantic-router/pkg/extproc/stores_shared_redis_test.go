package extproc

import (
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responsestore"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

func sharedRedisConfig(t *testing.T) (*config.RouterConfig, *miniredis.Miniredis) {
	t.Helper()
	server := miniredis.RunT(t)
	server.RequireUserAuth("router", "s3cret")
	t.Setenv("ROUTER_REDIS_PASSWORD", "s3cret")
	cfg := newDefaultRouteConfig()
	cfg.SharedRedis = &config.RedisConnectionConfig{Address: server.Addr(), Username: "router", PasswordEnv: "ROUTER_REDIS_PASSWORD"}
	return cfg, server
}

// A learning state store with backend redis and no address of its own keeps
// a session's protection state in global.stores.redis, where another Router
// reads it.
func TestTheLearningStateStoreUsesTheSharedConnection(t *testing.T) {
	cfg, server := sharedRedisConfig(t)
	cfg.RouterLearning.StateStore = config.RouterLearningStateStoreConfig{Backend: "redis", TimeoutMS: 1000, Redis: config.RouterLearningRedisStateStoreConfig{KeyPrefix: "stg:session:"}}
	slot := buildRouterLearningStateStore(cfg)
	require.NotNil(t, slot)
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	sessiontelemetry.PublishRouterSessionStateStore(slot)
	t.Cleanup(func() {
		sessiontelemetry.SetRouterSessionStateStore(nil)
		sessiontelemetry.ResetRouterSessionMemoryForTesting()
	})

	sessiontelemetry.RecordSessionDecision(sessiontelemetry.SessionDecisionParams{
		SessionID: "s1", SelectedModel: "model-a", Timestamp: time.Now(),
	})
	require.NotEmpty(t, server.Keys())
	for _, key := range server.Keys() {
		require.Contains(t, key, "stg:session:")
	}
	// Another Router, with nothing of the session in its memory, reads it.
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	snapshot, ok := sessiontelemetry.GetRouterSessionSnapshot("s1", time.Now())
	require.True(t, ok)
	require.Equal(t, "model-a", snapshot.CurrentModel)
}

// The Response API's Redis store without an address of its own stores
// responses through global.stores.redis, so a continuation on another Router
// finds them.
func TestTheResponseStoreUsesTheSharedConnection(t *testing.T) {
	cfg, server := sharedRedisConfig(t)
	cfg.ResponseAPI = config.ResponseAPIConfig{Enabled: true, StoreBackend: "redis", TTLSeconds: 600, Redis: config.ResponseAPIRedisConfig{KeyPrefix: "stg:resp"}}
	store, err := createResponseStore(cfg)
	require.NoError(t, err)
	t.Cleanup(func() { _ = store.Close() })
	require.IsType(t, &responsestore.RedisStore{}, store)
	require.NoError(t, store.StoreResponse(t.Context(), &responseapi.StoredResponse{ID: "resp_shared", Model: "model-a"}))
	require.True(t, server.Exists("stg:resp:response:resp_shared"))

	other, err := createResponseStore(cfg)
	require.NoError(t, err)
	t.Cleanup(func() { _ = other.Close() })
	read, err := other.GetResponse(t.Context(), "resp_shared")
	require.NoError(t, err)
	require.Equal(t, "model-a", read.Model)
}

// A store that names its own address keeps using it.
func TestAStoreWithItsOwnAddressIgnoresTheSharedConnection(t *testing.T) {
	cfg, shared := sharedRedisConfig(t)
	own := miniredis.RunT(t)
	cfg.ResponseAPI = config.ResponseAPIConfig{Enabled: true, StoreBackend: "redis", Redis: config.ResponseAPIRedisConfig{Address: own.Addr()}}
	store, err := createResponseStore(cfg)
	require.NoError(t, err)
	t.Cleanup(func() { _ = store.Close() })
	require.NoError(t, store.StoreResponse(t.Context(), &responseapi.StoredResponse{ID: "resp_own"}))
	require.Empty(t, shared.Keys())
	require.NotEmpty(t, own.Keys())
}

// On the shared connection the Responses store keeps its own pool, retries and
// timeouts, so a short dial_timeout bounds each Sentinel lookup in a failover.
func TestTheResponseStoreKeepsItsTimeoutsOnTheSharedConnection(t *testing.T) {
	opts := responseStoreRedisOptions(config.ResponseAPIRedisConfig{
		PoolSize: 4, MaxRetries: 2, DialTimeout: 1, ReadTimeout: 2, WriteTimeout: 3,
	})
	require.Equal(t, 4, opts.PoolSize)
	require.Equal(t, 2, opts.MaxRetries)
	require.Equal(t, [3]time.Duration{time.Second, 2 * time.Second, 3 * time.Second}, [3]time.Duration{opts.DialTimeout, opts.ReadTimeout, opts.WriteTimeout})
	require.Zero(t, responseStoreRedisOptions(config.ResponseAPIRedisConfig{}).DialTimeout)
}
