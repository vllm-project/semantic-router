package responsestore

import (
	"encoding/json"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
)

func TestResponseOriginAndExpiryBelongToTheCreatedRecord(t *testing.T) {
	for _, backend := range []string{"memory", "redis"} {
		t.Run(backend, func(t *testing.T) {
			var store ResponseStore
			if backend == "memory" {
				store = newChainTestStore(t)
			} else {
				store = newMiniredisStore(t)
			}
			ctx := t.Context()
			origin := responseapi.ResponseOrigin{Entrypoint: "company/first"}
			id := "resp_fixed"
			expires := time.Now().UTC().Add(time.Minute)
			require.NoError(t, store.StoreResponse(ctx, &responseapi.StoredResponse{ID: id, Origin: origin, TTL: expires}))
			require.ErrorIs(t, store.StoreResponse(ctx, &responseapi.StoredResponse{ID: id}), ErrAlreadyExists)
			// Payload updates made without the private fields cannot change them.
			require.NoError(t, store.UpdateResponse(ctx, &responseapi.StoredResponse{ID: id, OutputText: "updated"}))
			got, err := store.GetResponse(ctx, id)
			require.NoError(t, err)
			require.Equal(t, origin, got.Origin)
			require.Equal(t, expires, got.TTL)
			require.Equal(t, "updated", got.OutputText)
			if redisStore, ok := store.(*RedisStore); ok {
				ttl, ttlErr := redisStore.client.TTL(ctx, redisStore.buildKey(ResponseKeyPrefix+id)).Result()
				require.NoError(t, ttlErr)
				require.Positive(t, ttl)
			}

			denied := errors.New("origin denied")
			require.ErrorIs(t, store.DeleteResponseIf(ctx, id, func(o responseapi.ResponseOrigin) error {
				require.Equal(t, origin, o)
				return denied
			}), denied)
			_, err = store.GetResponse(ctx, id)
			require.NoError(t, err)
		})
	}
}

func TestRedisResponseDeleteRechecksAReplacedRecord(t *testing.T) {
	store := newMiniredisStore(t)
	ctx := t.Context()
	record := &responseapi.StoredResponse{ID: "resp_replaced", Origin: responseapi.ResponseOrigin{Model: "first"}}
	require.NoError(t, store.StoreResponse(ctx, record))
	denied := errors.New("different origin")
	err := store.DeleteResponseIf(ctx, record.ID, func(origin responseapi.ResponseOrigin) error {
		if origin != record.Origin {
			return denied
		}
		require.NoError(t, store.DeleteResponse(ctx, record.ID))
		return store.StoreResponse(ctx, &responseapi.StoredResponse{ID: record.ID, Origin: responseapi.ResponseOrigin{Entrypoint: "second"}})
	})
	require.ErrorIs(t, err, denied)
	current, err := store.GetResponse(ctx, record.ID)
	require.NoError(t, err)
	require.Equal(t, "second", current.Origin.Entrypoint)
}

func TestRedisResponseCreationHasOneWinner(t *testing.T) {
	store := newMiniredisStore(t)
	ctx := t.Context()
	var workers sync.WaitGroup
	start := make(chan struct{})
	results := make(chan error, 12)
	for range cap(results) {
		workers.Go(func() {
			<-start
			results <- store.StoreResponse(ctx, &responseapi.StoredResponse{ID: "resp_one"})
		})
	}
	close(start)
	workers.Wait()
	close(results)
	created := 0
	for err := range results {
		if err == nil {
			created++
		} else {
			require.ErrorIs(t, err, ErrAlreadyExists)
		}
	}
	require.Equal(t, 1, created)
}

func TestRedisResponseOriginWireCompatibility(t *testing.T) {
	store := newMiniredisStore(t)
	ctx := t.Context()
	key := store.buildKey(ResponseKeyPrefix + "resp_old")
	require.NoError(t, store.client.Set(ctx, key, `{"id":"resp_old","model":"provider"}`, time.Minute).Err())
	old, err := store.GetResponse(ctx, "resp_old")
	require.NoError(t, err)
	require.Zero(t, old.Origin)
	for _, broken := range []string{"null", "{}", `{"entrypoint":""}`, `{"entrypoint":"a","model":"b"}`, `{"unknown":"a"}`} {
		require.NoError(t, store.client.Set(ctx, key, `{"id":"resp_old","router_origin":`+broken+`}`, time.Minute).Err())
		_, err = store.GetResponse(ctx, "resp_old")
		require.Error(t, err, "invalid origin %s", broken)
		require.NotErrorIs(t, err, ErrNotFound)
	}
	require.NoError(t, store.StoreResponse(ctx, &responseapi.StoredResponse{
		ID: "resp_new", Model: "provider", Origin: responseapi.ResponseOrigin{Entrypoint: "alias"},
	}))
	raw, err := store.client.Get(ctx, store.buildKey(ResponseKeyPrefix+"resp_new")).Bytes()
	require.NoError(t, err)
	var oldReader struct{ ID, Model string }
	require.NoError(t, json.Unmarshal(raw, &oldReader))
	require.Equal(t, "resp_new", oldReader.ID)
	require.Equal(t, "provider", oldReader.Model)
}
