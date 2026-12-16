package responsestore

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/hex"
	"errors"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
)

func testRecordKey(fill byte) []byte { return bytes.Repeat([]byte{fill}, 32) }

func mustSealer(t *testing.T, key, previous []byte) *RecordSealer {
	t.Helper()
	sealer, err := NewRecordSealer(key, previous)
	if err != nil {
		t.Fatalf("NewRecordSealer() error = %v", err)
	}
	return sealer
}

func TestRecordSealerBindsEachRecordToItsKey(t *testing.T) {
	sealer := mustSealer(t, testRecordKey(1), nil)
	record := []byte(`{"id":"resp_1","output":"a private answer"}`)
	sealed, err := sealer.seal("sr:response:resp_1", record)
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(sealed, []byte("private")) || !bytes.HasPrefix(sealed, sealedRecordMagic) {
		t.Fatalf("sealed record leaks its content or lacks the marker: %q", sealed)
	}
	if opened, err := sealer.open("sr:response:resp_1", sealed); err != nil || !bytes.Equal(opened, record) {
		t.Fatalf("open() = %q, %v", opened, err)
	}
	if _, err := sealer.open("sr:response:resp_2", sealed); !errors.Is(err, ErrUnsealable) {
		t.Fatalf("a record moved to another key opened: %v", err)
	}
	if _, err := mustSealer(t, testRecordKey(2), nil).open("sr:response:resp_1", sealed); !errors.Is(err, ErrUnsealable) {
		t.Fatalf("another key opened the record: %v", err)
	}
	var none *RecordSealer
	if _, err := none.open("sr:response:resp_1", sealed); !errors.Is(err, ErrUnsealable) {
		t.Fatalf("a store without keys read a sealed record: %v", err)
	}
	if plain, err := sealer.open("sr:response:legacy", []byte(`{"id":"legacy"}`)); err != nil || string(plain) != `{"id":"legacy"}` {
		t.Fatalf("a record written before sealing = %q, %v", plain, err)
	}
}

func TestRecordSealerRotation(t *testing.T) {
	old := mustSealer(t, testRecordKey(1), nil)
	sealed, err := old.seal("k", []byte(`{"id":"r"}`))
	if err != nil {
		t.Fatal(err)
	}
	rotated := mustSealer(t, testRecordKey(2), testRecordKey(1))
	if opened, openErr := rotated.open("k", sealed); openErr != nil || string(opened) != `{"id":"r"}` {
		t.Fatalf("the previous key no longer opens its records: %q, %v", opened, openErr)
	}
	resealed, err := rotated.seal("k", []byte(`{"id":"r"}`))
	if err != nil {
		t.Fatal(err)
	}
	if _, openErr := mustSealer(t, testRecordKey(2), nil).open("k", resealed); openErr != nil {
		t.Fatalf("a write after rotation is not sealed with the new key: %v", openErr)
	}
}

func TestParseRecordKey(t *testing.T) {
	key := testRecordKey(7)
	for _, value := range []string{
		base64.StdEncoding.EncodeToString(key), base64.RawURLEncoding.EncodeToString(key), hex.EncodeToString(key),
		" " + base64.StdEncoding.EncodeToString(key) + "\n",
	} {
		if got, err := ParseRecordKey(value); err != nil || !bytes.Equal(got, key) {
			t.Fatalf("ParseRecordKey(%q) = %x, %v", value, got, err)
		}
	}
	for _, value := range []string{"", "short", base64.StdEncoding.EncodeToString(key[:16]), hex.EncodeToString(key[:31])} {
		if _, err := ParseRecordKey(value); err == nil {
			t.Fatalf("ParseRecordKey(%q) accepted a key that is not 32 bytes", value)
		}
	}
	if _, err := NewRecordSealer(key[:16], nil); err == nil {
		t.Fatal("NewRecordSealer accepted a 16-byte key")
	}
}

func TestRedisStoreKeepsNoPlainResponseText(t *testing.T) {
	ctx := context.Background()
	store := newMiniredisStore(t)
	plain := &RedisStore{client: store.client, keyPrefix: store.keyPrefix, ttl: store.ttl, enabled: true}
	store.sealer = mustSealer(t, testRecordKey(3), nil)

	// A record written before sealing was turned on stays readable.
	if err := plain.StoreResponse(ctx, &responseapi.StoredResponse{ID: "resp_legacy", Model: "m"}); err != nil {
		t.Fatal(err)
	}
	if got, err := store.GetResponse(ctx, "resp_legacy"); err != nil || got.ID != "resp_legacy" {
		t.Fatalf("legacy record = %v, %v", got, err)
	}

	response := &responseapi.StoredResponse{ID: "resp_sealed", Model: "m", Instructions: "the user's private instruction"}
	if err := store.StoreResponse(ctx, response); err != nil {
		t.Fatal(err)
	}
	raw, err := store.client.Get(ctx, store.buildKey(ResponseKeyPrefix+"resp_sealed")).Bytes()
	if err != nil {
		t.Fatal(err)
	}
	var got *responseapi.StoredResponse
	if bytes.Contains(raw, []byte("private instruction")) || bytes.Contains(raw, []byte(`"model"`)) {
		t.Fatalf("Redis holds the response in the clear: %q", raw)
	}
	if got, err = store.GetResponse(ctx, "resp_sealed"); err != nil || got.Instructions != response.Instructions {
		t.Fatalf("sealed record = %v, %v", got, err)
	}
	updated := *response
	updated.Status = "completed"
	if err = store.UpdateResponse(ctx, &updated); err != nil {
		t.Fatal(err)
	}
	if got, err = store.GetResponse(ctx, "resp_sealed"); err != nil || got.Status != "completed" {
		t.Fatalf("updated sealed record = %v, %v", got, err)
	}
	if _, err = plain.GetResponse(ctx, "resp_sealed"); !errors.Is(err, ErrUnsealable) {
		t.Fatalf("a store without the key read a sealed record: %v", err)
	}

	conversation := &responseapi.StoredConversation{ID: "conv_sealed", Metadata: map[string]string{"topic": "private topic"}}
	if err = store.CreateConversation(ctx, conversation); err != nil {
		t.Fatal(err)
	}
	raw, err = store.client.Get(ctx, store.buildKey(ConversationKeyPrefix+"conv_sealed")).Bytes()
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(raw, []byte("private topic")) {
		t.Fatalf("Redis holds the conversation in the clear: %q", raw)
	}
	conv, err := store.GetConversation(ctx, "conv_sealed")
	if err != nil || conv.Metadata["topic"] != "private topic" {
		t.Fatalf("sealed conversation = %v, %v", conv, err)
	}
}
