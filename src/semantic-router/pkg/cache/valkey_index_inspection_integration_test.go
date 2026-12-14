//go:build !windows

package cache

import (
	"context"
	"fmt"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	glide "github.com/valkey-io/valkey-glide/go/v2"
	glideconfig "github.com/valkey-io/valkey-glide/go/v2/config"
)

// StorageIntegration: valkey
func TestValkeyIndexInspectionPreservesPermissionError(t *testing.T) {
	cache := setupValkeyCacheIntegration(t)
	t.Cleanup(func() { _ = cache.Close() })
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	username := fmt.Sprintf("index_inspection_%d", time.Now().UnixNano())
	const password = "index-inspection-test"
	_, err := cache.client.CustomCommand(ctx, []string{"ACL", "SETUSER", username, "on", ">" + password, "~*", "+@all", "-ft.info", "-ft.create"})
	require.NoError(t, err)
	t.Cleanup(func() {
		_, cleanupErr := cache.client.CustomCommand(context.Background(), []string{"ACL", "DELUSER", username})
		assert.NoError(t, cleanupErr)
	})
	host, port := valkeyIntegrationAddr()
	restricted, err := glide.NewClient(glideconfig.NewClientConfiguration().
		WithAddress(&glideconfig.NodeAddress{Host: host, Port: port}).
		WithCredentials(glideconfig.NewServerCredentials(username, password)))
	require.NoError(t, err)
	t.Cleanup(restricted.Close)
	for _, auto := range []bool{false, true} {
		t.Run(fmt.Sprintf("auto_create_%t", auto), func(t *testing.T) {
			cfg := *cache.config
			cfg.Development.AutoCreateIndex = auto
			cfg.Development.DropIndexOnStartup = false
			subject := &ValkeyCache{client: restricted, config: &cfg, indexName: cache.indexName}
			inspectErr := subject.initializeIndex()
			require.Error(t, inspectErr)
			assert.Contains(t, inspectErr.Error(), "FT.INFO")
			assert.Contains(t, inspectErr.Error(), "has no permissions")
		})
	}
	entries, err := cache.client.CustomCommand(ctx, []string{"ACL", "LOG"})
	require.NoError(t, err)
	log, ok := entries.([]any)
	require.True(t, ok, "unexpected ACL LOG response: %T", entries)
	for _, entry := range log {
		row, ok := entry.(map[string]any)
		require.True(t, ok, "unexpected ACL LOG entry: %T", entry)
		if row["username"] == username {
			assert.NotEqual(t, "FT.CREATE", row["object"], "index inspection errors must not trigger creation")
		}
	}
}
