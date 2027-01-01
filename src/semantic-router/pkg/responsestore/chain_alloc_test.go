package responsestore

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
)

// storeResponseChain stores length linked responses, named resp_<name>_0000,
// resp_<name>_0001, ... (the zero-based index in decimal), and returns the ID
// of the newest response.
func storeResponseChain(t *testing.T, store ResponseStore, name string, length int) string {
	t.Helper()

	ctx := context.Background()
	previous := ""
	for index := range length {
		id := fmt.Sprintf("resp_%s_%04d", name, index)
		response := &responseapi.StoredResponse{ID: id}
		if previous != "" {
			response.PreviousResponseID = previous
		}
		if err := store.StoreResponse(ctx, response); err != nil {
			t.Fatalf("StoreResponse(%s) error = %v", id, err)
		}
		previous = id
	}
	return previous
}

// bytesAllocatedPerLinkPerRead returns the least number of bytes one
// GetConversationChain read allocated for each link of the chain it returned.
// The least of several reads is taken, so garbage the runtime makes in the
// meantime cannot inflate the figure.
func bytesAllocatedPerLinkPerRead(t *testing.T, store ResponseStore, leaf string, length, reads int) float64 {
	t.Helper()

	ctx := context.Background()
	if chain, err := store.GetConversationChain(ctx, leaf); err != nil || len(chain) != length {
		t.Fatalf("warm-up read of %d links returned %d entries, err = %v", length, len(chain), err)
	}
	least := float64(-1)
	for range reads {
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		chain, err := store.GetConversationChain(ctx, leaf)
		runtime.ReadMemStats(&after)
		if err != nil || len(chain) != length {
			t.Fatalf("read of %d links returned %d entries, err = %v", length, len(chain), err)
		}
		allocated := float64(after.TotalAlloc - before.TotalAlloc)
		if least < 0 || allocated < least {
			least = allocated
		}
	}
	return least / float64(length)
}

// Loading a conversation chain copies each link once. A long chain therefore
// costs about as many bytes for each link as a short one. Prepending each link
// rebuilt the whole slice on every step, so the bytes for each link grew with
// the length of the chain.
func TestConversationChainAllocationsPerLinkDoNotGrowWithChainLength(t *testing.T) {
	const (
		shortChain = 100
		longChain  = 1000
		most       = 2.0
	)
	for _, tc := range []struct {
		backend  string
		newStore func(t *testing.T) ResponseStore
	}{
		{"memory", func(t *testing.T) ResponseStore { return newChainTestStore(t) }},
		{"redis", func(t *testing.T) ResponseStore { return newMiniredisStore(t) }},
	} {
		t.Run(tc.backend, func(t *testing.T) {
			store := tc.newStore(t)
			shortLeaf := storeResponseChain(t, store, "short", shortChain)
			longLeaf := storeResponseChain(t, store, "long", longChain)

			short := bytesAllocatedPerLinkPerRead(t, store, shortLeaf, shortChain, 20)
			long := bytesAllocatedPerLinkPerRead(t, store, longLeaf, longChain, 5)
			t.Logf("%s: %.0f bytes for each link of %d, %.0f bytes for each link of %d", tc.backend, short, shortChain, long, longChain)
			if long > short*most {
				t.Fatalf("a read of %d links allocates %.0f bytes for each link, more than %.1fx the %.0f bytes for each link of %d",
					longChain, long, most, short, shortChain)
			}
		})
	}
}

// A chain of exactly the cap is returned in full, oldest first.
func TestConversationChainReturnsTheOldestFirstAtTheCap(t *testing.T) {
	const length = 1000
	for _, tc := range []struct {
		backend  string
		newStore func(t *testing.T) ResponseStore
	}{
		{"memory", func(t *testing.T) ResponseStore { return newChainTestStore(t) }},
		{"redis", func(t *testing.T) ResponseStore { return newMiniredisStore(t) }},
	} {
		t.Run(tc.backend, func(t *testing.T) {
			store := tc.newStore(t)
			leaf := storeResponseChain(t, store, "order", length)

			chain, err := store.GetConversationChain(context.Background(), leaf)
			if err != nil || len(chain) != length {
				t.Fatalf("a chain of exactly the cap returned %d entries, err = %v; want %d and no error", len(chain), err, length)
			}
			for index, response := range chain {
				if want := fmt.Sprintf("resp_order_%04d", index); response.ID != want {
					t.Fatalf("chain[%d].ID = %q, want %q", index, response.ID, want)
				}
			}
		})
	}
}

// An authorization error on any link stops the walk and returns no history,
// and every link up to it was checked in the order it was read, newest first.
func TestConversationChainDeniedAncestorReturnsNoHistory(t *testing.T) {
	denied := errors.New("origin denied")
	for _, tc := range []struct {
		backend  string
		newStore func(t *testing.T) ResponseStore
	}{
		{"memory", func(t *testing.T) ResponseStore { return newChainTestStore(t) }},
		{"redis", func(t *testing.T) ResponseStore { return newMiniredisStore(t) }},
	} {
		t.Run(tc.backend, func(t *testing.T) {
			store := tc.newStore(t)
			ctx := context.Background()
			entrypoints := []string{"team/old", "team/mid", "team/new"}
			for index, entrypoint := range entrypoints {
				response := &responseapi.StoredResponse{
					ID:     fmt.Sprintf("resp_auth_%04d", index),
					Origin: responseapi.ResponseOrigin{Entrypoint: entrypoint},
				}
				if index > 0 {
					response.PreviousResponseID = fmt.Sprintf("resp_auth_%04d", index-1)
				}
				if err := store.StoreResponse(ctx, response); err != nil {
					t.Fatalf("StoreResponse(%s) error = %v", response.ID, err)
				}
			}

			var checked []string
			chain, err := store.ReadAuthorizedChain(ctx, "resp_auth_0002", func(origin responseapi.ResponseOrigin) error {
				checked = append(checked, origin.Entrypoint)
				if origin.Entrypoint == entrypoints[0] {
					return denied
				}
				return nil
			})
			if !errors.Is(err, denied) {
				t.Fatalf("ReadAuthorizedChain error = %v, want %v", err, denied)
			}
			if chain != nil {
				t.Fatalf("ReadAuthorizedChain returned %d entries on a denied link, want none", len(chain))
			}
			if len(checked) != len(entrypoints) {
				t.Fatalf("authorize was called for %v, want %v", checked, entrypoints)
			}
			for index, entrypoint := range checked {
				if want := entrypoints[len(entrypoints)-1-index]; entrypoint != want {
					t.Fatalf("authorize call %d saw %q, want %q", index, entrypoint, want)
				}
			}

			authorized, err := store.ReadAuthorizedChain(ctx, "resp_auth_0002", func(responseapi.ResponseOrigin) error { return nil })
			if err != nil {
				t.Fatalf("ReadAuthorizedChain with an authorized caller error = %v", err)
			}
			for index, response := range authorized {
				if want := fmt.Sprintf("resp_auth_%04d", index); response.ID != want {
					t.Fatalf("authorized chain[%d].ID = %q, want %q", index, response.ID, want)
				}
			}
		})
	}
}
