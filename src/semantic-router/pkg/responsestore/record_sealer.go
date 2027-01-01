package responsestore

import (
	"bytes"
	"crypto/aes"
	"crypto/cipher"
	"crypto/rand"
	"encoding/base64"
	"encoding/hex"
	"errors"
	"fmt"
	"strings"
)

// sealedRecordMagic starts every sealed record. A JSON record starts with '{',
// so a store can hold records written before sealing was turned on.
var sealedRecordMagic = []byte("\x00vsr-sealed-v1\x00")

// ErrUnsealable is a sealed record that no configured key opens, or a sealed
// record in a store without keys.
var ErrUnsealable = errors.New("stored record is sealed with a key this store does not hold")

// RecordSealer seals records with AES-256-GCM, binding each one to its Redis
// key, so a record copied to another key no longer opens.
type RecordSealer struct {
	current  cipher.AEAD
	previous cipher.AEAD
}

// NewRecordSealer seals with key and opens with key or, after a rotation,
// previous (nil when there is none). Each key is 32 bytes.
func NewRecordSealer(key, previous []byte) (*RecordSealer, error) {
	current, err := recordAEAD(key)
	if err != nil {
		return nil, err
	}
	s := &RecordSealer{current: current}
	if previous != nil {
		if s.previous, err = recordAEAD(previous); err != nil {
			return nil, fmt.Errorf("previous key: %w", err)
		}
	}
	return s, nil
}

func recordAEAD(key []byte) (cipher.AEAD, error) {
	if len(key) != 32 {
		return nil, fmt.Errorf("an encryption key must be 32 bytes, got %d", len(key))
	}
	block, err := aes.NewCipher(key)
	if err != nil {
		return nil, err
	}
	return cipher.NewGCM(block)
}

// ParseRecordKey decodes a 32-byte key written as base64 (standard or URL,
// padded or not) or hex.
func ParseRecordKey(value string) ([]byte, error) {
	value = strings.TrimSpace(value)
	if len(value) == 64 {
		if key, err := hex.DecodeString(value); err == nil {
			return key, nil
		}
	}
	for _, encoding := range []*base64.Encoding{base64.StdEncoding, base64.RawStdEncoding, base64.URLEncoding, base64.RawURLEncoding} {
		if key, err := encoding.DecodeString(value); err == nil && len(key) == 32 {
			return key, nil
		}
	}
	return nil, errors.New("an encryption key must be 32 bytes, written as base64 or hex")
}

// seal returns the record as stored under redisKey. A nil sealer stores it as is.
func (s *RecordSealer) seal(redisKey string, record []byte) ([]byte, error) {
	if s == nil {
		return record, nil
	}
	nonce := make([]byte, s.current.NonceSize())
	if _, err := rand.Read(nonce); err != nil {
		return nil, fmt.Errorf("failed to seal a record: %w", err)
	}
	out := make([]byte, 0, len(sealedRecordMagic)+len(nonce)+len(record)+s.current.Overhead())
	out = append(out, sealedRecordMagic...)
	out = append(out, nonce...)
	return s.current.Seal(out, nonce, record, []byte(redisKey)), nil
}

// open returns the record stored under redisKey: a sealed record through
// either key, a record written before sealing as it is.
func (s *RecordSealer) open(redisKey string, stored []byte) ([]byte, error) {
	if !bytes.HasPrefix(stored, sealedRecordMagic) {
		return stored, nil
	}
	if s == nil {
		return nil, ErrUnsealable
	}
	body := stored[len(sealedRecordMagic):]
	for _, aead := range []cipher.AEAD{s.current, s.previous} {
		if aead == nil || len(body) < aead.NonceSize() {
			continue
		}
		nonce, sealed := body[:aead.NonceSize()], body[aead.NonceSize():]
		if record, err := aead.Open(nil, nonce, sealed, []byte(redisKey)); err == nil {
			return record, nil
		}
	}
	return nil, ErrUnsealable
}
