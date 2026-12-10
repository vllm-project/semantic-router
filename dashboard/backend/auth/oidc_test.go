package auth

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/rsa"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"log"
	"math/big"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/golang-jwt/jwt/v5"

	"github.com/vllm-project/semantic-router/dashboard/backend/basepath"
)

const (
	testClientID     = "dashboard-test"
	testClientSecret = "test-client-secret"
	testRedirect     = "https://dashboard.example.test/vllm-sr/api/auth/oidc/callback"
)

// fakeIdP is an OpenID Connect provider for tests: discovery, a key set that
// can rotate, and a token endpoint that checks the client's secret, the exact
// redirect URI and the PKCE verifier against the challenge of its code.
type fakeIdP struct {
	t       *testing.T
	server  *httptest.Server
	issuer  string
	mu      sync.Mutex
	keys    map[string]*rsa.PrivateKey
	signKid string
	codes   map[string]fakeCode
	// discoveryIssuer, when set, is what discovery claims the issuer is.
	discoveryIssuer string
	jwksFetches     int
	tokenRequests   int
}

type fakeCode struct {
	challenge string
	redirect  string
	token     string
}

func newFakeIdP(t *testing.T) *fakeIdP {
	t.Helper()
	idp := &fakeIdP{t: t, keys: map[string]*rsa.PrivateKey{}, codes: map[string]fakeCode{}}
	idp.addKey("key-1")
	mux := http.NewServeMux()
	mux.HandleFunc("/.well-known/openid-configuration", func(w http.ResponseWriter, r *http.Request) {
		issuer := idp.issuer
		if idp.discoveryIssuer != "" {
			issuer = idp.discoveryIssuer
		}
		_ = json.NewEncoder(w).Encode(map[string]string{
			"issuer": issuer, "authorization_endpoint": idp.issuer + "/authorize",
			"token_endpoint": idp.issuer + "/token", "jwks_uri": idp.issuer + "/jwks",
		})
	})
	mux.HandleFunc("/jwks", func(w http.ResponseWriter, r *http.Request) {
		idp.mu.Lock()
		defer idp.mu.Unlock()
		idp.jwksFetches++
		var keys []map[string]string
		for kid, key := range idp.keys {
			keys = append(keys, map[string]string{
				"kty": "RSA", "kid": kid, "use": "sig", "alg": "RS256",
				"n": base64.RawURLEncoding.EncodeToString(key.N.Bytes()),
				"e": base64.RawURLEncoding.EncodeToString(big.NewInt(int64(key.E)).Bytes()),
			})
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"keys": keys})
	})
	mux.HandleFunc("/token", func(w http.ResponseWriter, r *http.Request) {
		idp.mu.Lock()
		defer idp.mu.Unlock()
		idp.tokenRequests++
		id, secret, ok := r.BasicAuth()
		if !ok || id != testClientID || secret != testClientSecret {
			w.WriteHeader(http.StatusUnauthorized)
			_ = json.NewEncoder(w).Encode(map[string]string{"error": "invalid_client"})
			return
		}
		_ = r.ParseForm()
		code, found := idp.codes[r.PostForm.Get("code")]
		delete(idp.codes, r.PostForm.Get("code"))
		sum := sha256.Sum256([]byte(r.PostForm.Get("code_verifier")))
		if !found || r.PostForm.Get("grant_type") != "authorization_code" || r.PostForm.Get("redirect_uri") != code.redirect ||
			base64.RawURLEncoding.EncodeToString(sum[:]) != code.challenge {
			w.WriteHeader(http.StatusBadRequest)
			_ = json.NewEncoder(w).Encode(map[string]string{"error": "invalid_grant"})
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]string{"id_token": code.token, "token_type": "Bearer", "access_token": "opaque"})
	})
	idp.server = httptest.NewServer(mux)
	idp.issuer = idp.server.URL
	t.Cleanup(idp.server.Close)
	return idp
}

func (idp *fakeIdP) addKey(kid string) {
	key, err := rsa.GenerateKey(rand.Reader, 2048)
	if err != nil {
		idp.t.Fatal(err)
	}
	idp.mu.Lock()
	idp.keys[kid] = key
	idp.signKid = kid
	idp.mu.Unlock()
}

// claims are a valid ID token's claims for nonce; mutate changes them.
func (idp *fakeIdP) claims(nonce string) jwt.MapClaims {
	now := time.Now()
	return jwt.MapClaims{
		"iss": idp.issuer, "aud": testClientID, "sub": "user-123", "email": "ada@example.com",
		"email_verified": true, "name": "Ada Lovelace", "app_role": "user", "nonce": nonce,
		"iat": now.Unix(), "exp": now.Add(5 * time.Minute).Unix(), "auth_time": now.Unix(),
	}
}

func (idp *fakeIdP) sign(claims jwt.MapClaims) string {
	idp.mu.Lock()
	key, kid := idp.keys[idp.signKid], idp.signKid
	idp.mu.Unlock()
	token := jwt.NewWithClaims(jwt.SigningMethodRS256, claims)
	token.Header["kid"] = kid
	signed, err := token.SignedString(key)
	if err != nil {
		idp.t.Fatal(err)
	}
	return signed
}

func (idp *fakeIdP) issueCode(challenge, redirect, token string) string {
	code, _ := randomToken()
	idp.mu.Lock()
	idp.codes[code] = fakeCode{challenge: challenge, redirect: redirect, token: token}
	idp.mu.Unlock()
	return code
}

func newOIDCService(t *testing.T, idp *fakeIdP, change func(*OIDCConfig)) *Service {
	t.Helper()
	svc := newSignupService(t, SignupConfig{}, "127.0.0.1/8")
	cfg := OIDCConfig{
		Issuer: idp.issuer, ClientID: testClientID, ClientSecret: testClientSecret,
		Scopes: []string{"openid", "email", "profile"}, RedirectURL: testRedirect, Label: "Example",
		RoleClaim: "app_role", RoleMap: map[string]string{"admin": RoleAdmin, "user": RoleViewer},
		DefaultRole: RoleViewer, ClockSkew: time.Minute,
	}
	if change != nil {
		change(&cfg)
	}
	svc.ConfigureOIDC(cfg, true)
	if svc.oidc != nil {
		svc.oidc.client = idp.server.Client()
	}
	return svc
}

// oidcRoutes serves the auth routes under /vllm-sr, as behind a reverse proxy.
func oidcRoutes(svc *Service) http.Handler {
	return basepath.Mount("/vllm-sr", AuthRoutes(svc))
}

type startedSignIn struct {
	cookie    *http.Cookie
	state     string
	nonce     string
	challenge string
	redirect  string
	authorize *url.URL
}

func startSignIn(t *testing.T, svc *Service, next string) startedSignIn {
	t.Helper()
	target := "/vllm-sr/api/auth/oidc/start"
	if next != "" {
		target += "?next=" + url.QueryEscape(next)
	}
	rec := httptest.NewRecorder()
	oidcRoutes(svc).ServeHTTP(rec, httptest.NewRequest(http.MethodGet, target, nil))
	if rec.Code != http.StatusFound {
		t.Fatalf("start answered %d: %s", rec.Code, rec.Body.String())
	}
	location, err := url.Parse(rec.Header().Get("Location"))
	if err != nil {
		t.Fatal(err)
	}
	var cookie *http.Cookie
	for _, c := range rec.Result().Cookies() {
		if c.Name == oidcFlowCookie {
			cookie = c
		}
	}
	if cookie == nil {
		t.Fatalf("start set no flow cookie (Location %s)", location)
	}
	query := location.Query()
	return startedSignIn{
		cookie: cookie, state: query.Get("state"), nonce: query.Get("nonce"),
		challenge: query.Get("code_challenge"), redirect: query.Get("redirect_uri"), authorize: location,
	}
}

func finishSignIn(svc *Service, started startedSignIn, query url.Values) *httptest.ResponseRecorder {
	req := httptest.NewRequest(http.MethodGet, "/vllm-sr/api/auth/oidc/callback?"+query.Encode(), nil)
	if started.cookie != nil {
		req.AddCookie(&http.Cookie{Name: started.cookie.Name, Value: started.cookie.Value})
	}
	rec := httptest.NewRecorder()
	oidcRoutes(svc).ServeHTTP(rec, req)
	return rec
}

// signIn runs a whole sign-in with an ID token mutate may change.
func signIn(t *testing.T, idp *fakeIdP, svc *Service, next string, mutate func(jwt.MapClaims)) *httptest.ResponseRecorder {
	t.Helper()
	started := startSignIn(t, svc, next)
	claims := idp.claims(started.nonce)
	if mutate != nil {
		mutate(claims)
	}
	code := idp.issueCode(started.challenge, started.redirect, idp.sign(claims))
	return finishSignIn(svc, started, url.Values{"state": {started.state}, "code": {code}})
}

func sessionCookie(rec *httptest.ResponseRecorder) *http.Cookie {
	for _, c := range rec.Result().Cookies() {
		if c.Name == authSessionCookieName && c.Value != "" {
			return c
		}
	}
	return nil
}

func refusedWith(t *testing.T, rec *httptest.ResponseRecorder, outcome string) {
	t.Helper()
	want := "/vllm-sr/login?sso_error=" + outcome
	if rec.Code != http.StatusFound || rec.Header().Get("Location") != want {
		t.Fatalf("answered %d to %q, want a redirect to %q", rec.Code, rec.Header().Get("Location"), want)
	}
	if sessionCookie(rec) != nil {
		t.Fatal("a refused sign-in set a session cookie")
	}
}

func auditActions(t *testing.T, svc *Service) []AuditLog {
	t.Helper()
	logs, err := svc.store.ListAuditLogs(context.Background(), "", "", "", 100, 0)
	if err != nil {
		t.Fatal(err)
	}
	return logs
}

func hasAudit(t *testing.T, svc *Service, action string) bool {
	t.Helper()
	for _, entry := range auditActions(t, svc) {
		if entry.Action == action {
			return true
		}
	}
	return false
}

func userRole(t *testing.T, svc *Service, email string) string {
	t.Helper()
	_, _, _, role, _, _, _, _, _, err := svc.store.GetUserByEmail(context.Background(), email)
	if err != nil {
		t.Fatal(err)
	}
	return role
}

func TestOIDCSignInCreatesAViewerAndOpensASession(t *testing.T) {
	idp := newFakeIdP(t)
	svc := newOIDCService(t, idp, nil)
	rec := signIn(t, idp, svc, "/routing/topology?scope=a", nil)
	if rec.Code != http.StatusFound || rec.Header().Get("Location") != "/vllm-sr/routing/topology?scope=a" {
		t.Fatalf("answered %d to %q", rec.Code, rec.Header().Get("Location"))
	}
	if sessionCookie(rec) == nil {
		t.Fatal("no session cookie after sign-in")
	}
	if role := userRole(t, svc, "ada@example.com"); role != RoleViewer {
		t.Fatalf("new account is %q, want viewer", role)
	}
	if !hasAudit(t, svc, "auth.oidc.created") {
		t.Fatal("no auth.oidc.created audit entry")
	}
}

func TestOIDCRoleFollowsTheClaimAtEverySignIn(t *testing.T) {
	idp := newFakeIdP(t)
	svc := newOIDCService(t, idp, nil)
	signIn(t, idp, svc, "", func(c jwt.MapClaims) { c["app_role"] = "admin" })
	if role := userRole(t, svc, "ada@example.com"); role != RoleAdmin {
		t.Fatalf("admin claim gave %q", role)
	}
	signIn(t, idp, svc, "", func(c jwt.MapClaims) { c["app_role"] = "user" })
	if role := userRole(t, svc, "ada@example.com"); role != RoleViewer {
		t.Fatalf("after a demotion the account is %q, want viewer", role)
	}
	if !hasAudit(t, svc, "auth.oidc.role_synced") {
		t.Fatal("no auth.oidc.role_synced audit entry")
	}
	// A list claim maps to its most privileged role.
	signIn(t, idp, svc, "", func(c jwt.MapClaims) { c["app_role"] = []any{"user", "admin"} })
	if role := userRole(t, svc, "ada@example.com"); role != RoleAdmin {
		t.Fatalf("a list holding admin gave %q", role)
	}
}

func TestOIDCLinksAnExistingAccountByEmail(t *testing.T) {
	idp := newFakeIdP(t)
	svc := newOIDCService(t, idp, nil)
	existing := newTestUser(t, svc, "Ada@Example.com", RoleRead, "active")
	rec := signIn(t, idp, svc, "", nil)
	if sessionCookie(rec) == nil {
		t.Fatalf("no session for the existing account (%d %s)", rec.Code, rec.Header().Get("Location"))
	}
	count, _ := svc.store.CountUsers(context.Background())
	if count != 1 {
		t.Fatalf("%d accounts, want the existing one only", count)
	}
	if user, _ := svc.store.GetUserByID(context.Background(), existing.ID); user.Role != RoleViewer {
		t.Fatalf("linked account is %q, want viewer from the claim", user.Role)
	}
}

func TestOIDCRefusesWithoutARoleOrForADisabledAccount(t *testing.T) {
	idp := newFakeIdP(t)
	svc := newOIDCService(t, idp, func(c *OIDCConfig) { c.DefaultRole = "" })
	refusedWith(t, signIn(t, idp, svc, "", func(c jwt.MapClaims) { c["app_role"] = "guest" }), "role")
	if count, _ := svc.store.CountUsers(context.Background()); count != 0 {
		t.Fatal("a refused sign-in created an account")
	}
	newTestUser(t, svc, "ada@example.com", RoleRead, "inactive")
	refusedWith(t, signIn(t, idp, svc, "", func(c jwt.MapClaims) { c["app_role"] = "admin" }), "disabled")
	if role := userRole(t, svc, "ada@example.com"); role != RoleRead {
		t.Fatalf("a disabled account's role changed to %q", role)
	}
}

func TestOIDCUsesPKCEWithS256(t *testing.T) {
	idp := newFakeIdP(t)
	svc := newOIDCService(t, idp, nil)
	started := startSignIn(t, svc, "")
	query := started.authorize.Query()
	if query.Get("code_challenge_method") != "S256" || len(started.challenge) != 43 {
		t.Fatalf("challenge %q method %q", started.challenge, query.Get("code_challenge_method"))
	}
	for key, want := range map[string]string{"response_type": "code", "client_id": testClientID, "redirect_uri": testRedirect, "scope": "openid email profile"} {
		if got := query.Get(key); got != want {
			t.Fatalf("%s = %q, want %q", key, got, want)
		}
	}
	if started.state == "" || started.nonce == "" || started.state == started.nonce {
		t.Fatal("state and nonce must be present and distinct")
	}
	// The provider checks the verifier against this challenge; a code bound to
	// another challenge is refused.
	code := idp.issueCode("not-the-challenge", started.redirect, idp.sign(idp.claims(started.nonce)))
	refusedWith(t, finishSignIn(svc, started, url.Values{"state": {started.state}, "code": {code}}), "exchange")
}

func TestOIDCFlowCookieIsSealedShortLivedAndScoped(t *testing.T) {
	idp := newFakeIdP(t)
	svc := newOIDCService(t, idp, nil)
	started := startSignIn(t, svc, "")
	c := started.cookie
	if !c.HttpOnly || c.Path != "/vllm-sr/api/auth/oidc/callback" || c.SameSite != http.SameSiteLaxMode || c.MaxAge <= 0 || c.MaxAge > 600 {
		t.Fatalf("flow cookie %+v", c)
	}
	for _, secret := range []string{started.state, started.nonce} {
		if strings.Contains(c.Value, secret) {
			t.Fatal("the flow cookie shows its contents")
		}
	}
	good := url.Values{"state": {started.state}, "code": {idp.issueCode(started.challenge, started.redirect, idp.sign(idp.claims(started.nonce)))}}

	wrongState := started
	refusedWith(t, finishSignIn(svc, wrongState, url.Values{"state": {"other"}, "code": good["code"]}), "state")

	noCookie := started
	noCookie.cookie = nil
	refusedWith(t, finishSignIn(svc, noCookie, good), "state")

	tampered := started
	raw, _ := base64.RawURLEncoding.DecodeString(c.Value)
	raw[len(raw)-1] ^= 1
	tampered.cookie = &http.Cookie{Name: c.Name, Value: base64.RawURLEncoding.EncodeToString(raw)}
	refusedWith(t, finishSignIn(svc, tampered, good), "state")

	expired := started
	sealed, err := svc.sealFlow(oidcFlow{State: started.state, Nonce: started.nonce, Verifier: "v", Redirect: testRedirect, Next: "/", Expires: time.Now().Add(-time.Second).Unix()})
	if err != nil {
		t.Fatal(err)
	}
	expired.cookie = &http.Cookie{Name: c.Name, Value: sealed}
	refusedWith(t, finishSignIn(svc, expired, good), "state")

	if rec := finishSignIn(svc, started, good); sessionCookie(rec) == nil {
		t.Fatalf("the genuine callback was refused: %s", rec.Header().Get("Location"))
	}
}

func TestOIDCIDTokenChecks(t *testing.T) {
	cases := []struct {
		name    string
		mutate  func(jwt.MapClaims)
		outcome string
	}{
		{"another issuer", func(c jwt.MapClaims) { c["iss"] = "https://evil.example" }, "token"},
		{"another audience", func(c jwt.MapClaims) { c["aud"] = "other-client" }, "token"},
		{"several audiences without azp", func(c jwt.MapClaims) { c["aud"] = []any{testClientID, "other"} }, "token"},
		{"azp of another client", func(c jwt.MapClaims) { c["azp"] = "other" }, "token"},
		{"expired", func(c jwt.MapClaims) { c["exp"] = time.Now().Add(-2 * time.Minute).Unix() }, "token"},
		{"no exp", func(c jwt.MapClaims) { delete(c, "exp") }, "token"},
		{"issued in the future", func(c jwt.MapClaims) { c["iat"] = time.Now().Add(5 * time.Minute).Unix() }, "token"},
		{"no iat", func(c jwt.MapClaims) { delete(c, "iat") }, "token"},
		{"not yet valid", func(c jwt.MapClaims) { c["nbf"] = time.Now().Add(5 * time.Minute).Unix() }, "token"},
		{"another nonce", func(c jwt.MapClaims) { c["nonce"] = "replayed" }, "token"},
		{"email not verified", func(c jwt.MapClaims) { c["email_verified"] = false }, "email"},
		{"email_verified missing", func(c jwt.MapClaims) { delete(c, "email_verified") }, "email"},
		{"no email", func(c jwt.MapClaims) { delete(c, "email") }, "email"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			idp := newFakeIdP(t)
			svc := newOIDCService(t, idp, nil)
			refusedWith(t, signIn(t, idp, svc, "", tc.mutate), tc.outcome)
			if !hasAudit(t, svc, "auth.oidc."+tc.outcome) {
				t.Fatalf("no auth.oidc.%s audit entry", tc.outcome)
			}
		})
	}
	t.Run("within the clock skew", func(t *testing.T) {
		idp := newFakeIdP(t)
		svc := newOIDCService(t, idp, nil)
		rec := signIn(t, idp, svc, "", func(c jwt.MapClaims) {
			c["exp"] = time.Now().Add(-30 * time.Second).Unix()
			c["iat"] = time.Now().Add(30 * time.Second).Unix()
			c["nbf"] = time.Now().Add(30 * time.Second).Unix()
		})
		if sessionCookie(rec) == nil {
			t.Fatalf("a token within a minute of skew was refused: %s", rec.Header().Get("Location"))
		}
	})
	t.Run("azp of this client with several audiences", func(t *testing.T) {
		idp := newFakeIdP(t)
		svc := newOIDCService(t, idp, nil)
		rec := signIn(t, idp, svc, "", func(c jwt.MapClaims) { c["aud"] = []any{testClientID, "other"}; c["azp"] = testClientID })
		if sessionCookie(rec) == nil {
			t.Fatal("a token for this client and another was refused")
		}
	})
}

func TestOIDCRefusesTokensNotSignedByTheProvider(t *testing.T) {
	idp := newFakeIdP(t)
	svc := newOIDCService(t, idp, nil)
	stranger, _ := rsa.GenerateKey(rand.Reader, 2048)
	forge := map[string]func(jwt.MapClaims) string{
		"another key": func(c jwt.MapClaims) string {
			token := jwt.NewWithClaims(jwt.SigningMethodRS256, c)
			token.Header["kid"] = "key-1"
			signed, _ := token.SignedString(stranger)
			return signed
		},
		"HS256 with the client secret": func(c jwt.MapClaims) string {
			signed, _ := jwt.NewWithClaims(jwt.SigningMethodHS256, c).SignedString([]byte(testClientSecret))
			return signed
		},
		"alg none": func(c jwt.MapClaims) string {
			signed, _ := jwt.NewWithClaims(jwt.SigningMethodNone, c).SignedString(jwt.UnsafeAllowNoneSignatureType)
			return signed
		},
	}
	for name, sign := range forge {
		started := startSignIn(t, svc, "")
		code := idp.issueCode(started.challenge, started.redirect, sign(idp.claims(started.nonce)))
		if rec := finishSignIn(svc, started, url.Values{"state": {started.state}, "code": {code}}); sessionCookie(rec) != nil {
			t.Fatalf("%s: accepted", name)
		}
	}
}

func TestOIDCPicksUpARotatedKey(t *testing.T) {
	idp := newFakeIdP(t)
	svc := newOIDCService(t, idp, nil)
	clock := time.Now()
	svc.oidc.now = func() time.Time { return clock }
	if sessionCookie(signIn(t, idp, svc, "", nil)) == nil {
		t.Fatal("first sign-in failed")
	}
	idp.addKey("key-2")
	clock = clock.Add(time.Minute)
	if rec := signIn(t, idp, svc, "", nil); sessionCookie(rec) == nil {
		t.Fatalf("a token signed with the rotated key was refused: %s", rec.Header().Get("Location"))
	}
	if idp.jwksFetches != 2 {
		t.Fatalf("the key set was fetched %d times, want 2", idp.jwksFetches)
	}
	// An unknown kid right after a fetch does not fetch again.
	idp.addKey("key-3")
	refusedWith(t, signIn(t, idp, svc, "", nil), "token")
	if idp.jwksFetches != 2 {
		t.Fatalf("an unknown kid fetched the key set within 30 s (%d fetches)", idp.jwksFetches)
	}
}

func TestOIDCRefusesADiscoveryDocumentOfAnotherIssuer(t *testing.T) {
	idp := newFakeIdP(t)
	idp.discoveryIssuer = "https://evil.example"
	svc := newOIDCService(t, idp, nil)
	rec := httptest.NewRecorder()
	oidcRoutes(svc).ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/vllm-sr/api/auth/oidc/start", nil))
	refusedWith(t, rec, "unavailable")
}

func TestOIDCEmailDomainAllowlist(t *testing.T) {
	idp := newFakeIdP(t)
	svc := newOIDCService(t, idp, func(c *OIDCConfig) { c.Domains = []string{"example.org"} })
	refusedWith(t, signIn(t, idp, svc, "", nil), "domain")
	if rec := signIn(t, idp, svc, "", func(c jwt.MapClaims) { c["email"] = "ada@example.org" }); sessionCookie(rec) == nil {
		t.Fatal("an allowed domain was refused")
	}
}

func TestSafeNextPathStaysInTheDashboard(t *testing.T) {
	for raw, want := range map[string]string{
		"":                           "/",
		"/routing/topology?scope=a":  "/routing/topology?scope=a",
		"//evil.example/x":           "/",
		"https://evil.example/":      "/",
		"/\\evil.example":            "/",
		"javascript:alert(1)":        "/",
		"routing":                    "/",
		"/ok\r\nSet-Cookie: x=y":     "/",
		"/api/auth/oidc/start":       "/",
		"/%2F%2Fevil.example":        "/%2F%2Fevil.example",
		"/observe/requests#fragment": "/observe/requests",
	} {
		if got := safeNextPath(raw); got != want {
			t.Errorf("safeNextPath(%q) = %q, want %q", raw, got, want)
		}
	}
}

func TestOIDCCallbackURLBehindAProxyUnderTheBasePath(t *testing.T) {
	idp := newFakeIdP(t)
	svc := newOIDCService(t, idp, func(c *OIDCConfig) { c.RedirectURL = "" })
	request := func(peer string) string {
		req := httptest.NewRequest(http.MethodGet, "/vllm-sr/api/auth/oidc/start", nil)
		req.RemoteAddr = peer
		req.Host = "127.0.0.1:8711"
		req.Header.Set("X-Forwarded-Proto", "https")
		req.Header.Set("X-Forwarded-Host", "proxy.example.com")
		rec := httptest.NewRecorder()
		oidcRoutes(svc).ServeHTTP(rec, req)
		location, _ := url.Parse(rec.Header().Get("Location"))
		return location.Query().Get("redirect_uri")
	}
	if got := request("127.0.0.1:50000"); got != "https://proxy.example.com/vllm-sr/api/auth/oidc/callback" {
		t.Fatalf("behind a trusted proxy the callback is %q", got)
	}
	if got := request("198.51.100.7:50000"); got != "http://127.0.0.1:8711/vllm-sr/api/auth/oidc/callback" {
		t.Fatalf("an untrusted peer's forwarded headers were used: %q", got)
	}
	configured := newOIDCService(t, idp, nil)
	if got := startSignIn(t, configured, "").redirect; got != testRedirect {
		t.Fatalf("the configured callback URL was not used: %q", got)
	}
}

func TestPasswordEndpointsRefuseWhenPasswordLoginIsOff(t *testing.T) {
	idp := newFakeIdP(t)
	svc := newOIDCService(t, idp, nil)
	svc.ConfigureSignup(SignupConfig{Open: true, PowBits: 8}, TrustedProxies{})
	svc.SetAllowOpenBootstrap(true)
	svc.SetSetupMode(true)
	newTestUser(t, svc, "admin@example.com", RoleAdmin, "active")
	svc.passwordLoginOff = true
	for _, route := range []struct{ path, body string }{
		{"/api/auth/login", `{"email":"admin@example.com","password":"secret-password"}`},
		{"/api/auth/bootstrap/register", `{"email":"b@example.com","password":"long-enough-password","name":"B"}`},
		{"/api/auth/signup/challenge", `{}`},
		{"/api/auth/signup/account", `{}`},
		{"/api/auth/invitations/some-token/accept", `{"password":"long-enough-password"}`},
	} {
		req := httptest.NewRequest(http.MethodPost, route.path, strings.NewReader(route.body))
		req.RemoteAddr = "198.51.100.7:1"
		rec := httptest.NewRecorder()
		AuthRoutes(svc).ServeHTTP(rec, req)
		if rec.Code != http.StatusForbidden || !strings.Contains(rec.Body.String(), "password_login_disabled") {
			t.Errorf("%s answered %d %s", route.path, rec.Code, rec.Body.String())
		}
	}
	rec := httptest.NewRecorder()
	AuthRoutes(svc).ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/auth/oidc/config", nil))
	var info OIDCPublicConfig
	_ = json.Unmarshal(rec.Body.Bytes(), &info)
	if !info.Enabled || info.PasswordLogin || info.Label != "Example" {
		t.Fatalf("config %+v", info)
	}
	if sessionCookie(signIn(t, idp, svc, "", nil)) == nil {
		t.Fatal("OIDC sign-in stopped working with password sign-in off")
	}
}

func TestOIDCIsOffWithoutIssuerAndClient(t *testing.T) {
	svc := newTestAuthService(t)
	svc.ConfigureOIDC(OIDCConfig{Issuer: "https://idp.example"}, true)
	rec := httptest.NewRecorder()
	AuthRoutes(svc).ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/auth/oidc/start", nil))
	if rec.Code != http.StatusNotFound {
		t.Fatalf("start answered %d without a client id", rec.Code)
	}
	rec = httptest.NewRecorder()
	AuthRoutes(svc).ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/auth/oidc/config", nil))
	if !strings.Contains(rec.Body.String(), `"enabled":false`) || !strings.Contains(rec.Body.String(), `"passwordLogin":true`) {
		t.Fatalf("config %s", rec.Body.String())
	}
}

func TestOIDCNeverLogsOrAuditsTokens(t *testing.T) {
	idp := newFakeIdP(t)
	svc := newOIDCService(t, idp, nil)
	var logged bytes.Buffer
	previous := log.Writer()
	log.SetOutput(&logged)
	t.Cleanup(func() { log.SetOutput(previous) })

	started := startSignIn(t, svc, "")
	token := idp.sign(idp.claims("wrong-nonce"))
	code := idp.issueCode(started.challenge, started.redirect, token)
	refusedWith(t, finishSignIn(svc, started, url.Values{"state": {started.state}, "code": {code}}), "token")
	rec := signIn(t, idp, svc, "", nil)
	if sessionCookie(rec) == nil {
		t.Fatal("sign-in failed")
	}
	var audited strings.Builder
	for _, entry := range auditActions(t, svc) {
		audited.WriteString(entry.ExtraJSON + entry.Path + entry.Resource)
	}
	for _, secret := range []string{token, code, testClientSecret, strings.Split(token, ".")[2], "ada@example.com"} {
		if strings.Contains(logged.String(), secret) || strings.Contains(audited.String(), secret) {
			t.Fatalf("a token, code, secret or email reached the log or the audit trail")
		}
	}
}
