package auth

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// countingBody counts how much of a request body a handler reads.
type countingBody struct {
	reader io.Reader
	read   int
}

func (b *countingBody) Read(p []byte) (int, error) {
	n, err := b.reader.Read(p)
	b.read += n
	return n, err
}

// A request without a session cannot make the dashboard buffer an arbitrarily
// large body: login stops at the small public limit, like signup does.
func TestLoginReadsABoundedBody(t *testing.T) {
	body := &countingBody{reader: strings.NewReader(`{"email":"` + strings.Repeat("a", 32<<20) + `"}`)}
	request := httptest.NewRequest(http.MethodPost, "/api/auth/login", body)
	recorder := httptest.NewRecorder()

	loginHandler(&Service{})(recorder, request)

	if recorder.Code != http.StatusBadRequest {
		t.Fatalf("login status = %d, want %d", recorder.Code, http.StatusBadRequest)
	}
	const limit = 8 << 10
	if body.read > limit+1 {
		t.Fatalf("login read %d body bytes, want at most %d", body.read, limit+1)
	}
}

// A public bootstrap request must stop reading before attempting to create an
// administrator, even when its registration fields would otherwise be valid.
func TestBootstrapRegisterReadsABoundedBody(t *testing.T) {
	svc := newBootstrapService(t, true)
	hashCalls := trackHashCalls(t)
	body := &countingBody{reader: strings.NewReader(`{"email":"admin@example.com","password":"secret-password","name":"` + strings.Repeat("a", 2*maxPublicAuthBodyBytes) + `"}`)}
	request := httptest.NewRequest(http.MethodPost, "/api/auth/bootstrap/register", body)
	recorder := httptest.NewRecorder()

	bootstrapRegisterHandler(svc)(recorder, request)

	if recorder.Code != http.StatusBadRequest {
		t.Errorf("bootstrap status = %d, want %d", recorder.Code, http.StatusBadRequest)
	}
	if body.read > maxPublicAuthBodyBytes+1 {
		t.Errorf("bootstrap read %d body bytes, want at most %d", body.read, maxPublicAuthBodyBytes+1)
	}
	if *hashCalls != 0 {
		t.Errorf("bootstrap hashed %d passwords, want 0", *hashCalls)
	}
	if n, err := svc.store.CountUsers(context.Background()); err != nil || n != 0 {
		t.Errorf("bootstrap user count = %d, err = %v; want 0 users", n, err)
	}
}
