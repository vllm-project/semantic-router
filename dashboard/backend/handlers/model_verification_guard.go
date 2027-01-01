package handlers

import (
	"strings"
	"sync"
	"time"
)

const (
	modelVerificationRateLimitWindow = time.Minute
	modelVerificationRateLimitCount  = 10
	modelVerificationMaxRateUsers    = 4096
)

type rateWindow struct {
	startedAt time.Time
	count     int
}

// windowRateLimiter allows each key a fixed number of calls per window, and
// refuses new keys once it tracks maxKeys of them.
type windowRateLimiter struct {
	mu      sync.Mutex
	windows map[string]rateWindow
	now     func() time.Time
	window  time.Duration
	limit   int
	maxKeys int
}

func newWindowRateLimiter(now func() time.Time, window time.Duration, limit, maxKeys int) *windowRateLimiter {
	if now == nil {
		now = time.Now
	}
	return &windowRateLimiter{
		windows: make(map[string]rateWindow),
		now:     now,
		window:  window,
		limit:   limit,
		maxKeys: maxKeys,
	}
}

func newModelVerificationRateLimiter(now func() time.Time) *windowRateLimiter {
	return newWindowRateLimiter(now, modelVerificationRateLimitWindow, modelVerificationRateLimitCount, modelVerificationMaxRateUsers)
}

func (limiter *windowRateLimiter) Allow(identity string) (bool, time.Duration) {
	identity = strings.TrimSpace(identity)
	if identity == "" {
		identity = "unauthenticated"
	}
	now := limiter.now()
	limiter.mu.Lock()
	defer limiter.mu.Unlock()

	for key, window := range limiter.windows {
		if now.Sub(window.startedAt) >= limiter.window {
			delete(limiter.windows, key)
		}
	}
	window, found := limiter.windows[identity]
	if !found {
		if len(limiter.windows) >= limiter.maxKeys {
			return false, limiter.window
		}
		limiter.windows[identity] = rateWindow{startedAt: now, count: 1}
		return true, 0
	}
	if window.count >= limiter.limit {
		retryAfter := limiter.window - now.Sub(window.startedAt)
		if retryAfter < time.Second {
			retryAfter = time.Second
		}
		return false, retryAfter
	}
	window.count++
	limiter.windows[identity] = window
	return true, 0
}
