package auth

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"strconv"
	"strings"
	"testing"
	"time"
)

const testSignupPassword = "a-long-unusual-passphrase"

func newSignupService(t *testing.T, config SignupConfig, proxies string) *Service {
	t.Helper()
	svc := newTestAuthService(t)
	trusted, err := ParseTrustedProxies(proxies)
	if err != nil {
		t.Fatal(err)
	}
	if config.PowBits == 0 {
		config.PowBits = 8
	}
	svc.ConfigureSignup(config, trusted)
	return svc
}

func signupCall(svc *Service, method, path, body, peer string, headers ...string) *httptest.ResponseRecorder {
	request := httptest.NewRequest(method, path, strings.NewReader(body))
	request.RemoteAddr = peer
	for index := 0; index+1 < len(headers); index += 2 {
		request.Header.Set(headers[index], headers[index+1])
	}
	recorder := httptest.NewRecorder()
	AuthRoutes(svc).ServeHTTP(recorder, request)
	return recorder
}

func solveSignupChallenge(t *testing.T, challenge SignupChallenge) string {
	t.Helper()
	for nonce := 0; nonce < 1<<24; nonce++ {
		candidate := strconv.Itoa(nonce)
		sum := sha256.Sum256([]byte(challenge.Challenge + ":" + candidate))
		if leadingZeroBits(sum[:]) >= challenge.Difficulty {
			return candidate
		}
	}
	t.Fatal("no nonce meets the difficulty")
	return ""
}

func fetchChallenge(t *testing.T, svc *Service, peer string, headers ...string) SignupChallenge {
	t.Helper()
	got := signupCall(svc, http.MethodPost, "/api/auth/signup/challenge", "", peer, headers...)
	if got.Code != http.StatusOK {
		t.Fatalf("challenge answered %d: %s", got.Code, got.Body.String())
	}
	var challenge SignupChallenge
	if err := json.Unmarshal(got.Body.Bytes(), &challenge); err != nil {
		t.Fatal(err)
	}
	return challenge
}

func signupBody(email, password string, challenge SignupChallenge, nonce string) string {
	//nolint:gosec // G117: a test fixture's password, not a credential.
	body, _ := json.Marshal(SignupRequest{Email: email, Name: "New Person", Password: password, Challenge: challenge.Challenge, Nonce: nonce})
	return string(body)
}

func signUp(t *testing.T, svc *Service, email, peer string, headers ...string) *httptest.ResponseRecorder {
	t.Helper()
	challenge := fetchChallenge(t, svc, peer, headers...)
	return signupCall(svc, http.MethodPost, "/api/auth/signup/account", signupBody(email, testSignupPassword, challenge, solveSignupChallenge(t, challenge)), peer, headers...)
}

// A sign-up pays its proof of work and gets a signed-in viewer account,
// which holds no request content, inference, tools or feedback.
func TestSignupCreatesASignedInViewer(t *testing.T) {
	svc := newSignupService(t, SignupConfig{Open: true}, "")
	info := signupCall(svc, http.MethodGet, "/api/auth/signup/", "", "198.51.100.7:4000")
	if info.Code != http.StatusOK || !strings.Contains(info.Body.String(), `"open":true`) || !strings.Contains(info.Body.String(), `"role":"viewer"`) {
		t.Fatalf("sign-up info: %d %s", info.Code, info.Body.String())
	}
	got := signUp(t, svc, "New.Person@Example.test", "198.51.100.7:4000")
	if got.Code != http.StatusCreated {
		t.Fatalf("sign-up answered %d: %s", got.Code, got.Body.String())
	}
	var session LoginResponse
	if err := json.Unmarshal(got.Body.Bytes(), &session); err != nil {
		t.Fatal(err)
	}
	if session.User.Role != RoleViewer || session.User.Email != "new.person@example.test" || session.Token == "" {
		t.Fatalf("sign-up user = %+v", session.User)
	}
	for _, denied := range []string{PermRequestContentRead, PermInferenceRun, PermToolsUse, PermFeedbackSubmit, PermConfigWrite, PermLogsRead, PermUsersView} {
		for _, held := range session.User.Permissions {
			if held == denied {
				t.Errorf("a sign-up holds %s", denied)
			}
		}
	}
	if cookies := got.Result().Cookies(); len(cookies) == 0 {
		t.Error("sign-up set no session cookie")
	}
	if again := signUp(t, svc, "new.person@example.test", "198.51.100.8:4000"); again.Code != http.StatusConflict {
		t.Errorf("a second sign-up with the same email answered %d", again.Code)
	}
}

func TestSignupClosedByDefaultAndAtRuntime(t *testing.T) {
	closed := newSignupService(t, SignupConfig{}, "")
	if got := signupCall(closed, http.MethodPost, "/api/auth/signup/challenge", "", "198.51.100.7:1"); got.Code != http.StatusForbidden {
		t.Fatalf("closed sign-up issued a challenge: %d", got.Code)
	}
	open := newSignupService(t, SignupConfig{Open: true}, "")
	challenge := fetchChallenge(t, open, "198.51.100.7:1")
	if err := open.SetSignupOpen(context.Background(), false, "admin"); err != nil {
		t.Fatal(err)
	}
	got := signupCall(open, http.MethodPost, "/api/auth/signup/account", signupBody("late@example.test", testSignupPassword, challenge, solveSignupChallenge(t, challenge)), "198.51.100.7:1")
	if got.Code != http.StatusForbidden {
		t.Fatalf("sign-up after an admin closed it answered %d", got.Code)
	}
}

// A challenge is spent once, only by the network it was issued to, and only
// with its work done.
func TestSignupProofOfWork(t *testing.T) {
	svc := newSignupService(t, SignupConfig{Open: true, PowBits: 12}, "")
	challenge := fetchChallenge(t, svc, "198.51.100.7:1")
	nonce := solveSignupChallenge(t, challenge)
	wrong := "x"
	for candidate := 0; ; candidate++ {
		sum := sha256.Sum256([]byte(challenge.Challenge + ":" + strconv.Itoa(candidate)))
		if leadingZeroBits(sum[:]) < challenge.Difficulty {
			wrong = strconv.Itoa(candidate)
			break
		}
	}
	for _, attempt := range []struct {
		name, peer, challenge, nonce string
	}{
		{"no work", "198.51.100.7:1", challenge.Challenge, wrong},
		{"another network", "203.0.113.9:1", challenge.Challenge, nonce},
		{"a forged challenge", "198.51.100.7:1", strings.Replace(challenge.Challenge, ".12.", ".1.", 1), nonce},
	} {
		body := signupBody("proof@example.test", testSignupPassword, SignupChallenge{Challenge: attempt.challenge}, attempt.nonce)
		if got := signupCall(svc, http.MethodPost, "/api/auth/signup/account", body, attempt.peer); got.Code != http.StatusBadRequest {
			t.Errorf("%s answered %d: %s", attempt.name, got.Code, got.Body.String())
		}
	}
	body := signupBody("proof@example.test", testSignupPassword, challenge, nonce)
	if got := signupCall(svc, http.MethodPost, "/api/auth/signup/account", body, "198.51.100.7:1"); got.Code != http.StatusCreated {
		t.Fatalf("the solved challenge answered %d: %s", got.Code, got.Body.String())
	}
	body = signupBody("proof2@example.test", testSignupPassword, challenge, nonce)
	if got := signupCall(svc, http.MethodPost, "/api/auth/signup/account", body, "198.51.100.7:1"); got.Code != http.StatusBadRequest {
		t.Errorf("a spent challenge answered %d", got.Code)
	}
	svc.signup.now = func() time.Time { return time.Now().Add(10 * time.Minute) }
	late := signupBody("proof3@example.test", testSignupPassword, challenge, nonce)
	if got := signupCall(svc, http.MethodPost, "/api/auth/signup/account", late, "198.51.100.7:1"); got.Code != http.StatusBadRequest {
		t.Errorf("an expired challenge answered %d", got.Code)
	}
}

// One network gets PerNetworkHour sign-ups; a neighbour in the same /24
// shares them; deleting an account does not hand its sign-up back; the
// daily limit covers everyone.
func TestSignupLimits(t *testing.T) {
	svc := newSignupService(t, SignupConfig{Open: true, PerNetworkHour: 2, PerNetworkDay: 10, DailyLimit: 3}, "")
	for index, peer := range []string{"198.51.100.7:1", "198.51.100.200:1"} {
		if got := signUp(t, svc, "limit"+strconv.Itoa(index)+"@example.test", peer); got.Code != http.StatusCreated {
			t.Fatalf("sign-up %d answered %d: %s", index, got.Code, got.Body.String())
		}
	}
	list, err := svc.store.ListSignups(context.Background(), "", 1, 10)
	if err != nil || list.Total != 2 || list.Signups[0].Network != list.Signups[1].Network || list.Signups[0].EmailVerified {
		t.Fatalf("sign-ups = %+v, %v", list, err)
	}
	if err := svc.store.DeleteUser(context.Background(), list.Signups[0].ID); err != nil {
		t.Fatal(err)
	}
	if got := signUp(t, svc, "limit2@example.test", "198.51.100.9:1"); got.Code != http.StatusTooManyRequests || got.Header().Get("Retry-After") == "" {
		t.Fatalf("the network's third sign-up answered %d", got.Code)
	}
	if got := signUp(t, svc, "limit3@example.test", "203.0.113.1:1"); got.Code != http.StatusCreated {
		t.Fatalf("another network's sign-up answered %d: %s", got.Code, got.Body.String())
	}
	if got := signUp(t, svc, "limit4@example.test", "192.0.2.1:1"); got.Code != http.StatusTooManyRequests {
		t.Fatalf("a sign-up past the daily limit answered %d", got.Code)
	}
}

func TestSignupChallengeRate(t *testing.T) {
	svc := newSignupService(t, SignupConfig{Open: true, ChallengesPerMinute: 2}, "")
	for index := 0; index < 2; index++ {
		fetchChallenge(t, svc, "198.51.100.7:1")
	}
	if got := signupCall(svc, http.MethodPost, "/api/auth/signup/challenge", "", "198.51.100.8:1"); got.Code != http.StatusTooManyRequests {
		t.Fatalf("a third challenge in a minute answered %d", got.Code)
	}
}

func TestSignupIdentityAndPasswordRules(t *testing.T) {
	svc := newSignupService(t, SignupConfig{Open: true, Domains: []string{"example.test"}}, "")
	for _, attempt := range []struct{ email, password, code string }{
		{"someone@elsewhere.test", testSignupPassword, "invalid_identity"},
		{"not-an-email", testSignupPassword, "invalid_identity"},
		{"short@example.test", "Short-1!", "weak_password"},
		{"rosalind@example.test", "rosalind-2026", "weak_password"},
		{"common@example.test", "password123", "weak_password"},
		{"repeat@example.test", "zzzzzzzzzzzz", "weak_password"},
		{"long@example.test", strings.Repeat("ab", 40), "weak_password"},
	} {
		challenge := fetchChallenge(t, svc, "198.51.100.7:1")
		body := signupBody(attempt.email, attempt.password, challenge, solveSignupChallenge(t, challenge))
		got := signupCall(svc, http.MethodPost, "/api/auth/signup/account", body, "198.51.100.7:1")
		if got.Code != http.StatusBadRequest || !strings.Contains(got.Body.String(), attempt.code) {
			t.Errorf("%s / %q answered %d %s, want 400 %s", attempt.email, attempt.password, got.Code, got.Body.String(), attempt.code)
		}
	}
	if got := signUp(t, svc, "team@sub.example.test", "198.51.100.7:1"); got.Code != http.StatusCreated {
		t.Errorf("a subdomain of an allowed domain answered %d: %s", got.Code, got.Body.String())
	}
}

// Behind a trusted proxy the client is the nearest untrusted
// X-Forwarded-For hop; from anyone else the header is ignored.
func TestTrustedProxiesNameTheClient(t *testing.T) {
	proxies, err := ParseTrustedProxies("private, 203.0.113.5")
	if err != nil {
		t.Fatal(err)
	}
	for _, check := range []struct{ peer, forwarded, want string }{
		{"10.1.2.3:80", "198.51.100.7", "198.51.100.7"},
		{"10.1.2.3:80", "192.0.2.1, 198.51.100.7, 10.9.9.9", "198.51.100.7"},
		{"203.0.113.5:80", "198.51.100.7", "198.51.100.7"},
		{"198.51.100.9:80", "192.0.2.1", "198.51.100.9"},
		{"10.1.2.3:80", "", "10.1.2.3"},
		{"[::1]:80", "2001:db8::1", "2001:db8::1"},
	} {
		request := httptest.NewRequest(http.MethodGet, "/", nil)
		request.RemoteAddr = check.peer
		if check.forwarded != "" {
			request.Header.Set("X-Forwarded-For", check.forwarded)
		}
		got, ok := proxies.ClientAddr(request)
		if !ok || got != netip.MustParseAddr(check.want) {
			t.Errorf("peer %s forwarded %q: client %v, want %s", check.peer, check.forwarded, got, check.want)
		}
	}
	if _, err := ParseTrustedProxies("not-a-network"); err == nil {
		t.Error("a bad trusted proxy parsed")
	}
	svc := newSignupService(t, SignupConfig{Open: true, PerNetworkHour: 1}, "private")
	if got := signUp(t, svc, "a@example.test", "10.0.0.1:1", "X-Forwarded-For", "198.51.100.7"); got.Code != http.StatusCreated {
		t.Fatalf("first sign-up behind the proxy answered %d", got.Code)
	}
	if got := signUp(t, svc, "b@example.test", "10.0.0.1:1", "X-Forwarded-For", "203.0.113.7"); got.Code != http.StatusCreated {
		t.Fatalf("another client behind the same proxy answered %d: %s", got.Code, got.Body.String())
	}
}

// Failed sign-ins are throttled per email and per network, also for a
// correct password, so guessing stops.
func TestLoginThrottle(t *testing.T) {
	svc := newSignupService(t, SignupConfig{}, "")
	newTestUser(t, svc, "member@example.test", RoleRead, "active")
	login := func(password, peer string) int {
		request := httptest.NewRequest(http.MethodPost, "/api/auth/login", strings.NewReader(`{"email":"member@example.test","password":"`+password+`"}`))
		request.RemoteAddr = peer
		recorder := httptest.NewRecorder()
		AuthRoutes(svc).ServeHTTP(recorder, request)
		return recorder.Code
	}
	for attempt := 0; attempt < loginFailsPerEmail; attempt++ {
		if code := login("wrong-password", "198.51.100."+strconv.Itoa(attempt)+":1"); code != http.StatusUnauthorized {
			t.Fatalf("failed sign-in %d answered %d", attempt, code)
		}
	}
	if code := login("secret-password", "203.0.113.1:1"); code != http.StatusTooManyRequests {
		t.Fatalf("a sign-in after %d failures answered %d", loginFailsPerEmail, code)
	}
	svc.signup.now = func() time.Time { return time.Now().Add(loginFailWindow + time.Minute) }
	if code := login("secret-password", "203.0.113.1:1"); code != http.StatusOK {
		t.Fatalf("a sign-in after the window answered %d", code)
	}
}

// With "all", only the last X-Forwarded-For entry, the one the peer added,
// names the client: a client cannot pick a fresh network by writing entries
// of its own in front of it.
func TestTrustAllTakesOnlyTheEntryThePeerAdded(t *testing.T) {
	proxies, err := ParseTrustedProxies("all")
	if err != nil {
		t.Fatal(err)
	}
	for _, check := range []struct{ peer, forwarded, want string }{
		{"198.51.100.9:80", "192.0.2.77, 203.0.113.8", "203.0.113.8"},
		{"198.51.100.9:80", "203.0.113.8", "203.0.113.8"},
		{"198.51.100.9:80", "not-an-address", "198.51.100.9"},
		{"198.51.100.9:80", "", "198.51.100.9"},
	} {
		request := httptest.NewRequest(http.MethodGet, "/", nil)
		request.RemoteAddr = check.peer
		if check.forwarded != "" {
			request.Header.Set("X-Forwarded-For", check.forwarded)
		}
		got, ok := proxies.ClientAddr(request)
		if !ok || got != netip.MustParseAddr(check.want) {
			t.Errorf("forwarded %q: client %v, want %s", check.forwarded, got, check.want)
		}
	}
	svc := newSignupService(t, SignupConfig{Open: true, PerNetworkHour: 1}, "all")
	if got := signUp(t, svc, "a@example.test", "198.51.100.9:1", "X-Forwarded-For", "192.0.2.1, 203.0.113.8"); got.Code != http.StatusCreated {
		t.Fatalf("first sign-up answered %d", got.Code)
	}
	if got := signUp(t, svc, "b@example.test", "198.51.100.9:1", "X-Forwarded-For", "192.0.2.200, 203.0.113.8"); got.Code != http.StatusTooManyRequests {
		t.Fatalf("a sign-up that only changed its own X-Forwarded-For entry answered %d", got.Code)
	}
}

// The per-network sign-in throttle counts only behind trusted proxies:
// without them every client of a Dashboard behind an ingress shares the
// ingress's address, and one guesser must not lock everyone out. The
// per-email throttle holds either way.
func TestSignInNetworkThrottleNeedsTrustedProxies(t *testing.T) {
	for _, test := range []struct {
		proxies, forwarded string
		throttled          bool
	}{
		{proxies: "", throttled: false},
		{proxies: "private", forwarded: "198.51.100.7", throttled: true},
	} {
		svc := newSignupService(t, SignupConfig{}, test.proxies)
		newTestUser(t, svc, "admin@example.test", RoleAdmin, "active")
		login := func(email, password string) int {
			request := httptest.NewRequest(http.MethodPost, "/api/auth/login", strings.NewReader(`{"email":"`+email+`","password":"`+password+`"}`))
			request.RemoteAddr = "10.0.0.1:1"
			if test.forwarded != "" {
				request.Header.Set("X-Forwarded-For", test.forwarded)
			}
			recorder := httptest.NewRecorder()
			AuthRoutes(svc).ServeHTTP(recorder, request)
			return recorder.Code
		}
		for attempt := 0; attempt < loginFailsPerNetwork; attempt++ {
			if code := login("guess"+strconv.Itoa(attempt)+"@example.test", "wrong-password"); code != http.StatusUnauthorized {
				t.Fatalf("proxies %q: failed sign-in %d answered %d", test.proxies, attempt, code)
			}
		}
		want := http.StatusOK
		if test.throttled {
			want = http.StatusTooManyRequests
		}
		if code := login("admin@example.test", "secret-password"); code != want {
			t.Fatalf("proxies %q: the admin's sign-in after %d failures from the same address answered %d, want %d", test.proxies, loginFailsPerNetwork, code, want)
		}
	}
}

// Admins list sign-ups, remove them, and open or close sign-up at runtime;
// the removal tool touches only accounts sign-up created.
func TestAdminSignupTools(t *testing.T) {
	svc := newSignupService(t, SignupConfig{Open: true}, "")
	admin := newTestUser(t, svc, "admin@example.test", RoleAdmin, "active")
	member := newTestUser(t, svc, "member@example.test", RoleRead, "active")
	for index := 0; index < 3; index++ {
		if got := signUp(t, svc, "visitor"+strconv.Itoa(index)+"@example.test", "198.51.100.7:1"); got.Code != http.StatusCreated {
			t.Fatalf("sign-up %d answered %d", index, got.Code)
		}
	}
	mux := http.NewServeMux()
	RegisterAdminRoutes(mux, svc)
	serve := func(user *User, method, path, body string) *httptest.ResponseRecorder {
		recorder := httptest.NewRecorder()
		AuthenticateRequest(svc)(mux).ServeHTTP(recorder, newAuthenticatedRequest(t, svc, user, method, path, body))
		return recorder
	}
	listed := serve(admin, http.MethodGet, "/api/admin/signups?search=visitor", "")
	var list SignupList
	if err := json.Unmarshal(listed.Body.Bytes(), &list); err != nil || listed.Code != http.StatusOK || list.Total != 3 || list.LastDay != 3 {
		t.Fatalf("list: %d %s", listed.Code, listed.Body.String())
	}
	if strings.Contains(listed.Body.String(), "198.51.100") {
		t.Fatal("the sign-up list carries a network address")
	}
	if got := serve(member, http.MethodGet, "/api/admin/signups", ""); got.Code != http.StatusForbidden {
		t.Errorf("a read member listed sign-ups: %d", got.Code)
	}
	ids, _ := json.Marshal(map[string][]string{"ids": {list.Signups[0].ID, list.Signups[1].ID, member.ID}})
	removed := serve(admin, http.MethodDelete, "/api/admin/signups", string(ids))
	if removed.Code != http.StatusOK || !strings.Contains(removed.Body.String(), `"removed":2`) {
		t.Fatalf("remove: %d %s", removed.Code, removed.Body.String())
	}
	if still, err := svc.store.GetUserByID(context.Background(), member.ID); err != nil || still == nil {
		t.Fatal("the sign-up tool removed an invited member")
	}
	closed := serve(admin, http.MethodPut, "/api/admin/signup-settings", `{"open":false}`)
	if closed.Code != http.StatusOK || !strings.Contains(closed.Body.String(), `"open":false`) || !strings.Contains(closed.Body.String(), `"configuredOpen":true`) {
		t.Fatalf("close: %d %s", closed.Code, closed.Body.String())
	}
	if svc.SignupOpen(context.Background()) {
		t.Fatal("sign-up stayed open after an admin closed it")
	}
}

// ClientNetwork names a network only behind trusted proxies, keyed, and the
// same for two addresses of one block.
func TestClientNetworkNeedsTrustedProxies(t *testing.T) {
	request := func(forwarded string) *http.Request {
		r := httptest.NewRequest(http.MethodPost, "/api/topology/test-query", nil)
		r.RemoteAddr = "10.0.0.1:1"
		r.Header.Set("X-Forwarded-For", forwarded)
		return r
	}
	if network, ok := newSignupService(t, SignupConfig{}, "").ClientNetwork(request("198.51.100.7")); ok {
		t.Fatalf("without trusted proxies ClientNetwork reported %q", network)
	}
	svc := newSignupService(t, SignupConfig{}, "private")
	first, ok := svc.ClientNetwork(request("198.51.100.7"))
	if !ok || first == "" || strings.Contains(first, "198.51.100") {
		t.Fatalf("ClientNetwork = %q, %v; want a keyed name", first, ok)
	}
	if same, _ := svc.ClientNetwork(request("198.51.100.200")); same != first {
		t.Fatalf("two addresses of one /24 got %q and %q", first, same)
	}
	if other, _ := svc.ClientNetwork(request("203.0.113.9")); other == first {
		t.Fatal("two networks got one name")
	}
}

func TestAllowLoginDoesNotDuplicateSurvivingFailures(t *testing.T) {
	proxies, err := ParseTrustedProxies("all")
	if err != nil {
		t.Fatalf("ParseTrustedProxies: %v", err)
	}
	now := time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)
	svc := &Service{
		signup: &signupState{
			proxies:    proxies,
			loginFails: make(map[string][]time.Time),
			now:        func() time.Time { return now },
		},
	}
	addr := netip.MustParseAddr("198.51.100.7")

	// 4 failures at t=0, 4 failures at t=5m (window is 10m, email limit is 8).
	for i := 0; i < 4; i++ {
		svc.failLogin("alice@example.test", addr, true)
	}
	now = now.Add(5 * time.Minute)
	for i := 0; i < 4; i++ {
		svc.failLogin("alice@example.test", addr, true)
	}

	// At t=11m, the first 4 failures have expired; only 4 remain in window (< 8).
	now = now.Add(6 * time.Minute)
	if !svc.allowLogin("alice@example.test", addr, true) {
		t.Fatal("first allowLogin unexpectedly throttled with only 4 recent failures")
	}
	if !svc.allowLogin("alice@example.test", addr, true) {
		t.Fatal("second allowLogin falsely throttled after partial-window expiry")
	}

	// Same partial-window expiry check for the per-network throttle (limit 40).
	netNow := now.Add(20 * time.Minute)
	now = netNow
	for i := 0; i < 20; i++ {
		svc.failLogin("u"+strconv.Itoa(i)+"@example.test", addr, true)
	}
	now = now.Add(5 * time.Minute)
	for i := 20; i < 40; i++ {
		svc.failLogin("u"+strconv.Itoa(i)+"@example.test", addr, true)
	}
	now = now.Add(6 * time.Minute)
	if !svc.allowLogin("fresh@example.test", addr, true) {
		t.Fatal("first network allowLogin unexpectedly throttled with only 20 recent failures")
	}
	if !svc.allowLogin("fresh@example.test", addr, true) {
		t.Fatal("second network allowLogin falsely throttled after partial-window expiry")
	}
}
