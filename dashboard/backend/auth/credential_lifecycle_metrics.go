package auth

import (
	"context"
	"errors"
	"log"
	"sync"
	"sync/atomic"

	"github.com/mattn/go-sqlite3"
)

// Terminal-failure reasons for a credential lifecycle request. A reason names
// the failure class only; logs and counters never carry request content.
const (
	credentialFailureCanceled      = "canceled"
	credentialFailureBusy          = "busy"
	credentialFailureFull          = "full"
	credentialFailureStore         = "store"
	credentialFailureResponseWrite = "response_write"
)

// The Dashboard backend has no metrics registry, so these counters live in
// process. Each failure is also logged once with its action and reason.
var credentialTerminalFailures sync.Map

func recordCredentialTerminalFailure(action CredentialAction, reason string) {
	counter, _ := credentialTerminalFailures.LoadOrStore(string(action)+"/"+reason, new(atomic.Int64))
	counter.(*atomic.Int64).Add(1)
	log.Printf("credential lifecycle terminal failure: action=%s reason=%s", action, reason)
}

func credentialTerminalFailureCount(action CredentialAction, reason string) int64 {
	counter, ok := credentialTerminalFailures.Load(string(action) + "/" + reason)
	if !ok {
		return 0
	}
	return counter.(*atomic.Int64).Load()
}

func classifyCredentialFailure(err error) string {
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return credentialFailureCanceled
	}
	var sqliteErr sqlite3.Error
	if errors.As(err, &sqliteErr) {
		switch sqliteErr.Code {
		case sqlite3.ErrBusy, sqlite3.ErrLocked:
			return credentialFailureBusy
		case sqlite3.ErrFull:
			return credentialFailureFull
		}
	}
	return credentialFailureStore
}
