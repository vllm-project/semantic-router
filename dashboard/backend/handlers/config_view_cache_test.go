package handlers

import (
	"context"
	"crypto/sha256"
	"fmt"
	"os"
	"testing"
	"time"
)

// The views every page load asks for are built when the config file
// changes, before any request: here, for the first revision and again for
// the next one.
func TestConfigViewsAreReadyBeforeTheFirstRequest(t *testing.T) {
	path := writeConfigFile(t, syntheticRecipeConfig(5, 2))
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go WarmConfigViews(ctx, path, 10*time.Millisecond, true)

	ready := func(content string) bool {
		sum := sha256.Sum256([]byte(content))
		for _, key := range []string{fmt.Sprintf("summary:%x", sum), fmt.Sprintf("all:%x:true", sum), fmt.Sprintf("all:%x:false", sum), fmt.Sprintf("global:%x:true", sum), fmt.Sprintf("globalraw:%x:false", sum), fmt.Sprintf("view:%x", sum)} {
			if _, ok := configViews.lookup(key); !ok {
				return false
			}
		}
		return true
	}
	waitFor := func(content string) {
		t.Helper()
		deadline := time.Now().Add(10 * time.Second)
		for !ready(content) {
			if time.Now().After(deadline) {
				t.Fatal("the views of the revision were not built")
			}
			time.Sleep(10 * time.Millisecond)
		}
	}
	waitFor(syntheticRecipeConfig(5, 2))
	if err := os.WriteFile(path, []byte(syntheticRecipeConfig(6, 2)), 0o600); err != nil {
		t.Fatal(err)
	}
	waitFor(syntheticRecipeConfig(6, 2))
}

// A full cache lets its oldest view go, not every view.
func TestTheConfigViewCacheEvictsItsOldestView(t *testing.T) {
	cache := &configViewCache{entries: map[string][]byte{}}
	for index := range configViewCacheEntries + 2 {
		key := fmt.Sprintf("view-%d", index)
		if _, err := cache.get(key, func() ([]byte, error) { return []byte(key), nil }); err != nil {
			t.Fatal(err)
		}
	}
	for index, want := range map[int]bool{0: false, 1: false, 2: true, configViewCacheEntries + 1: true} {
		if _, ok := cache.lookup(fmt.Sprintf("view-%d", index)); ok != want {
			t.Errorf("view-%d kept = %v, want %v", index, ok, want)
		}
	}
}
