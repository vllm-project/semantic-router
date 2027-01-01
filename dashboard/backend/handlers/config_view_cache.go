package handlers

import (
	"context"
	"crypto/sha256"
	"log"
	"sync"
	"time"
)

// configViewCache keeps the encoded views of the latest configurations, so a
// large configuration is parsed, redacted, decompiled and encoded once per
// revision instead of on every request. One build runs at a time, and the
// oldest view goes first when it is full.
type configViewCache struct {
	mu      sync.Mutex
	build   sync.Mutex
	entries map[string][]byte
	order   []string
}

// configViewCacheEntries bounds the views kept: two revisions of each kind
// and credential view.
const configViewCacheEntries = 24

var configViews = &configViewCache{entries: make(map[string][]byte)}

func (c *configViewCache) lookup(key string) ([]byte, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	body, ok := c.entries[key]
	return body, ok
}

func (c *configViewCache) get(key string, build func() ([]byte, error)) ([]byte, error) {
	if body, ok := c.lookup(key); ok {
		return body, nil
	}
	c.build.Lock()
	defer c.build.Unlock()
	if body, ok := c.lookup(key); ok {
		return body, nil
	}
	body, err := build()
	if err != nil {
		return nil, err
	}
	c.mu.Lock()
	for len(c.order) >= configViewCacheEntries {
		delete(c.entries, c.order[0])
		c.order = c.order[1:]
	}
	c.entries[key] = body
	c.order = append(c.order, key)
	c.mu.Unlock()
	return body, nil
}

// WarmConfigViews builds the views every page load asks for whenever the
// config file changes, so the first request after a change is served from
// memory too. It checks the file every interval until ctx ends.
func WarmConfigViews(ctx context.Context, configPath string, interval time.Duration, editorReadonly bool) {
	var last [sha256.Size]byte
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	for {
		if data, err := readPersistedDashboardConfig(configPath); err == nil {
			if sum := sha256.Sum256(data); sum != last {
				last = sum
				started := time.Now()
				warmConfigViews(configPath, data, editorReadonly)
				log.Printf("Config views ready for revision %x in %v", sum[:6], time.Since(started).Round(time.Millisecond))
			}
		}
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
		}
	}
}

func warmConfigViews(configPath string, data []byte, editorReadonly bool) {
	_, _ = setupConfigFactsOf(configPath)
	_, _ = configSummaryView(data)
	_, _ = catalogPricesView(data)
	for _, withCredentials := range []bool{true, false} {
		_, _ = configAllView(data, withCredentials)
		_, _ = globalDefaultsView(data, withCredentials)
		_, _ = effectiveGlobalYAMLView(data, withCredentials)
	}
	// The config editor's first view of a large revision takes seconds to
	// decompile and parse; build it for both kinds of viewer before anyone
	// opens the editor.
	_, _ = activeDSLBody(data, "view", activeDSLViewBuilder(editorReadonly))
	if redacted, err := redactedConfigView(data); err == nil {
		_, _ = activeDSLBody(redacted, "view", activeDSLViewBuilder(editorReadonly))
	}
}
