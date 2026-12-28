package config

import (
	"strings"
	"testing"
)

func TestSharedRedisNamesOneServerOrSentinels(t *testing.T) {
	sentinel := &RedisSentinelConfig{MasterName: "primary", Addresses: []string{"s1:26379", "s2:26379", "s3:26379"}}
	for name, test := range map[string]struct {
		cfg  RedisConnectionConfig
		want string
	}{
		"server":                  {RedisConnectionConfig{Address: "valkey:6379", PasswordEnv: "VALKEY_PASSWORD"}, ""},
		"sentinel":                {RedisConnectionConfig{Sentinel: sentinel, Username: "router", PasswordEnv: "VALKEY_PASSWORD"}, ""},
		"neither":                 {RedisConnectionConfig{PasswordEnv: "VALKEY_PASSWORD"}, "needs address or sentinel"},
		"both":                    {RedisConnectionConfig{Address: "valkey:6379", Sentinel: sentinel}, "not both"},
		"no master name":          {RedisConnectionConfig{Sentinel: &RedisSentinelConfig{Addresses: []string{"s1:26379"}}}, "master_name"},
		"no sentinels":            {RedisConnectionConfig{Sentinel: &RedisSentinelConfig{MasterName: "primary"}}, "at least one Sentinel"},
		"empty sentinel":          {RedisConnectionConfig{Sentinel: &RedisSentinelConfig{MasterName: "primary", Addresses: []string{" "}}}, "empty address"},
		"interpolated password":   {RedisConnectionConfig{Address: "valkey:6379", PasswordEnv: "${VALKEY_PASSWORD}"}, "password_env"},
		"sentinel password value": {RedisConnectionConfig{Sentinel: &RedisSentinelConfig{MasterName: "p", Addresses: []string{"s1:1"}, PasswordEnv: "hunter 2"}}, "sentinel.password_env"},
		"negative database":       {RedisConnectionConfig{Address: "valkey:6379", Database: -1}, "database"},
	} {
		t.Run(name, func(t *testing.T) {
			err := test.cfg.Validate()
			if test.want == "" {
				if err != nil {
					t.Fatalf("Validate() = %v", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), test.want) {
				t.Fatalf("Validate() = %v, want %q", err, test.want)
			}
		})
	}
}

// A redis learning state store may leave its address to global.stores.redis.
func TestALearningStateStoreWithoutAnAddressNeedsTheSharedConnection(t *testing.T) {
	store := RouterLearningStateStoreConfig{Backend: "redis"}
	if err := validateRouterLearningStateStoreConfig(store, false); err == nil || !strings.Contains(err.Error(), "global.stores.redis") {
		t.Fatalf("without global.stores.redis: %v", err)
	}
	if err := validateRouterLearningStateStoreConfig(store, true); err != nil {
		t.Fatalf("with global.stores.redis: %v", err)
	}
}

// A password variable name is checked before interpolation could put the
// secret itself in its place.
func TestSharedRedisPasswordNamesAreCheckedBeforeInterpolation(t *testing.T) {
	raw := func(redis map[string]interface{}) map[string]interface{} {
		return map[string]interface{}{"global": map[string]interface{}{"stores": map[string]interface{}{"redis": redis}}}
	}
	if err := checkRawSharedRedisEnvNames(raw(map[string]interface{}{"password_env": "VALKEY_PASSWORD"})); err != nil {
		t.Fatal(err)
	}
	if err := checkRawSharedRedisEnvNames(raw(map[string]interface{}{"password_env": "${VALKEY_PASSWORD}"})); err == nil {
		t.Fatal("an interpolated password_env was accepted")
	}
	if err := checkRawSharedRedisEnvNames(raw(map[string]interface{}{"sentinel": map[string]interface{}{"password_env": "${S}"}})); err == nil {
		t.Fatal("an interpolated sentinel.password_env was accepted")
	}
}

func TestSharedRedisRoundTripsThroughTheCanonicalConfig(t *testing.T) {
	shared := &RedisConnectionConfig{
		Sentinel: &RedisSentinelConfig{MasterName: "primary", Addresses: []string{"s1:26379"}},
		Username: "router", PasswordEnv: "VALKEY_PASSWORD", TLS: &RedisTLSConfig{CAFile: "/etc/ssl/ca.pem"},
	}
	cfg := &RouterConfig{}
	applyCanonicalStoreGlobal(cfg, CanonicalStoreGlobal{Redis: shared})
	if cfg.SharedRedis != shared {
		t.Fatal("global.stores.redis did not reach the runtime config")
	}
	exported := cloneRedisConnectionConfig(cfg.SharedRedis)
	exported.Sentinel.Addresses[0] = "changed"
	if shared.Sentinel.Addresses[0] != "s1:26379" {
		t.Fatal("the exported copy shares the Sentinel addresses")
	}
}
