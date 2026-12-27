package auth

import (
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
