package auth

import (
	"crypto/aes"
	"crypto/cipher"
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"database/sql"
	"encoding/base64"
	"encoding/json"
	"errors"
	"log"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/dashboard/backend/basepath"
)

const (
	oidcFlowCookie   = "vsr_oidc_flow"
	oidcFlowLifetime = 10 * time.Minute
	oidcCallbackPath = "/api/auth/oidc/callback"
)

var (
	errOIDCNoEmail         = errors.New("the ID token carries no email")
	errOIDCEmailUnverified = errors.New("the provider has not verified the email")
)

// ErrPasswordLoginDisabled is the answer of every password endpoint while
// DASHBOARD_PASSWORD_LOGIN is off.
var ErrPasswordLoginDisabled = errors.New("password sign-in is turned off; sign in with single sign-on")

// ConfigureOIDC installs OIDC sign-in and whether password sign-in stays on.
// Called once during route setup, before the server serves.
func (s *Service) ConfigureOIDC(cfg OIDCConfig, passwordLogin bool) {
	s.passwordLoginOff = !passwordLogin
	if cfg.Issuer == "" || cfg.ClientID == "" {
		s.oidc = nil
		return
	}
	s.oidc = newOIDCProvider(cfg, nil)
}

// PasswordLoginEnabled reports whether email-and-password sign-in is on.
func (s *Service) PasswordLoginEnabled() bool { return !s.passwordLoginOff }

// refusePasswordLogin answers a password endpoint while password sign-in is
// off, and reports whether it did.
func (s *Service) refusePasswordLogin(w http.ResponseWriter) bool {
	if !s.passwordLoginOff {
		return false
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusForbidden)
	_ = json.NewEncoder(w).Encode(map[string]string{"error": "password_login_disabled", "message": ErrPasswordLoginDisabled.Error()})
	return true
}

// oidcFlow travels sealed in a cookie from the start of a sign-in to its
// callback, so the dashboard keeps no server-side state for it.
type oidcFlow struct {
	State    string `json:"s"`
	Nonce    string `json:"n"`
	Verifier string `json:"v"`
	Next     string `json:"x"`
	Redirect string `json:"r"`
	Expires  int64  `json:"e"`
}

func (s *Service) flowKey() []byte {
	mac := hmac.New(sha256.New, s.jwtSecret)
	mac.Write([]byte("dashboard-oidc-flow"))
	return mac.Sum(nil)
}

func (s *Service) sealFlow(flow oidcFlow) (string, error) {
	plain, err := json.Marshal(flow)
	if err != nil {
		return "", err
	}
	block, err := aes.NewCipher(s.flowKey())
	if err != nil {
		return "", err
	}
	gcm, err := cipher.NewGCM(block)
	if err != nil {
		return "", err
	}
	nonce := make([]byte, gcm.NonceSize())
	if _, err := rand.Read(nonce); err != nil {
		return "", err
	}
	return base64.RawURLEncoding.EncodeToString(gcm.Seal(nonce, nonce, plain, []byte(oidcFlowCookie))), nil
}

func (s *Service) openFlow(sealed string) (*oidcFlow, error) {
	raw, err := base64.RawURLEncoding.DecodeString(sealed)
	if err != nil {
		return nil, err
	}
	block, err := aes.NewCipher(s.flowKey())
	if err != nil {
		return nil, err
	}
	gcm, err := cipher.NewGCM(block)
	if err != nil {
		return nil, err
	}
	if len(raw) < gcm.NonceSize() {
		return nil, errors.New("short flow cookie")
	}
	plain, err := gcm.Open(nil, raw[:gcm.NonceSize()], raw[gcm.NonceSize():], []byte(oidcFlowCookie))
	if err != nil {
		return nil, err
	}
	var flow oidcFlow
	if err := json.Unmarshal(plain, &flow); err != nil {
		return nil, err
	}
	if time.Now().Unix() > flow.Expires {
		return nil, errors.New("the sign-in took too long")
	}
	return &flow, nil
}

func randomToken() (string, error) {
	b := make([]byte, 32)
	if _, err := rand.Read(b); err != nil {
		return "", err
	}
	return base64.RawURLEncoding.EncodeToString(b), nil
}

func constantTimeEqual(a, b string) bool {
	return subtle.ConstantTimeCompare([]byte(a), []byte(b)) == 1
}

// safeNextPath keeps a post-sign-in destination inside the dashboard: a path
// that starts with one slash, with no scheme, host, backslash or control
// character. Anything else lands on the home page.
func safeNextPath(raw string) string {
	if raw == "" || !strings.HasPrefix(raw, "/") || strings.ContainsAny(raw, "\\\r\n\t") {
		return "/"
	}
	for _, r := range raw {
		if r < 0x20 || r == 0x7f {
			return "/"
		}
	}
	parsed, err := url.Parse(raw)
	if err != nil || parsed.Scheme != "" || parsed.Host != "" || parsed.User != nil || !strings.HasPrefix(parsed.Path, "/") {
		return "/"
	}
	if strings.HasPrefix(parsed.Path, "/api/") {
		return "/"
	}
	return parsed.RequestURI()
}

// oidcRedirectURL is the absolute callback URL: the configured one, else the
// request's origin and base path. Behind a reverse proxy the origin comes from
// X-Forwarded-Proto and X-Forwarded-Host only when the peer is a trusted proxy.
func (s *Service) oidcRedirectURL(r *http.Request) string {
	if s.oidc.cfg.RedirectURL != "" {
		return s.oidc.cfg.RedirectURL
	}
	scheme, host := "http", r.Host
	if r.TLS != nil {
		scheme = "https"
	}
	s.signup.mu.Lock()
	proxies := s.signup.proxies
	s.signup.mu.Unlock()
	if peer, ok := parseHostAddr(r.RemoteAddr); ok && proxies.trusts(peer) {
		if proto := strings.ToLower(strings.TrimSpace(strings.Split(r.Header.Get("X-Forwarded-Proto"), ",")[0])); proto == "https" || proto == "http" {
			scheme = proto
		}
		if forwarded := strings.TrimSpace(strings.Split(r.Header.Get("X-Forwarded-Host"), ",")[0]); forwarded != "" {
			host = forwarded
		}
	}
	return scheme + "://" + host + basepath.FromContext(r.Context()) + oidcCallbackPath
}

// oidcLoginURL sends a refused sign-in back to the sign-in page, which says
// why in plain words.
func oidcLoginURL(failure string) string {
	return "/login?" + url.Values{"sso_error": {failure}}.Encode()
}

// OIDCPublicConfig is what the sign-in page needs to know.
type OIDCPublicConfig struct {
	Enabled       bool   `json:"enabled"`
	Label         string `json:"label,omitempty"`
	LogoURL       string `json:"logoUrl,omitempty"`
	PasswordLogin bool   `json:"passwordLogin"`
}

func oidcHandler(svc *Service) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		switch strings.TrimSuffix(r.URL.Path, "/") {
		case "/api/auth/oidc/config":
			info := OIDCPublicConfig{Enabled: svc.oidc != nil, PasswordLogin: svc.PasswordLoginEnabled()}
			if svc.oidc != nil {
				info.Label, info.LogoURL = svc.oidc.cfg.Label, svc.oidc.cfg.LogoURL
			}
			respondJSON(w, info)
		case "/api/auth/oidc/start":
			oidcStartHandler(svc, w, r)
		case oidcCallbackPath:
			oidcCallbackHandler(svc, w, r)
		default:
			http.NotFound(w, r)
		}
	}
}

func oidcStartHandler(svc *Service, w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}
	if svc.oidc == nil {
		http.NotFound(w, r)
		return
	}
	state, err1 := randomToken()
	nonce, err2 := randomToken()
	verifier, err3 := randomToken()
	if err1 != nil || err2 != nil || err3 != nil {
		http.Error(w, "failed to start sign-in", http.StatusInternalServerError)
		return
	}
	redirectURL := svc.oidcRedirectURL(r)
	challenge := sha256.Sum256([]byte(verifier))
	target, err := svc.oidc.authorizeURL(r.Context(), redirectURL, state, nonce, base64.RawURLEncoding.EncodeToString(challenge[:]))
	if err != nil {
		log.Printf("OIDC sign-in unavailable: %v", err)
		svc.auditOIDC(r, "", "unavailable", http.StatusBadGateway, nil)
		http.Redirect(w, r, oidcLoginURL("unavailable"), http.StatusFound)
		return
	}
	sealed, err := svc.sealFlow(oidcFlow{
		State: state, Nonce: nonce, Verifier: verifier, Redirect: redirectURL,
		Next: safeNextPath(r.URL.Query().Get("next")), Expires: time.Now().Add(oidcFlowLifetime).Unix(),
	})
	if err != nil {
		http.Error(w, "failed to start sign-in", http.StatusInternalServerError)
		return
	}
	http.SetCookie(w, &http.Cookie{
		Name:     oidcFlowCookie,
		Value:    sealed,
		Path:     basepath.FromContext(r.Context()) + oidcCallbackPath,
		MaxAge:   int(oidcFlowLifetime / time.Second),
		HttpOnly: true,
		Secure:   requestUsesHTTPS(r),
		// Lax: the provider sends the browser back with a top-level GET.
		SameSite: http.SameSiteLaxMode,
	})
	w.Header().Set("Cache-Control", "no-store")
	http.Redirect(w, r, target, http.StatusFound)
}

func oidcCallbackHandler(svc *Service, w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}
	if svc.oidc == nil {
		http.NotFound(w, r)
		return
	}
	w.Header().Set("Cache-Control", "no-store")
	http.SetCookie(w, &http.Cookie{Name: oidcFlowCookie, Value: "", Path: basepath.FromContext(r.Context()) + oidcCallbackPath, MaxAge: -1, HttpOnly: true, Secure: requestUsesHTTPS(r), SameSite: http.SameSiteLaxMode})
	fail := func(userID, outcome string, status int, extra map[string]string) {
		svc.auditOIDC(r, userID, outcome, status, extra)
		http.Redirect(w, r, oidcLoginURL(outcome), http.StatusFound)
	}

	cookie, err := r.Cookie(oidcFlowCookie)
	if err != nil {
		fail("", "state", http.StatusBadRequest, map[string]string{"reason": "no sign-in in progress"})
		return
	}
	flow, err := svc.openFlow(cookie.Value)
	if err != nil {
		fail("", "state", http.StatusBadRequest, map[string]string{"reason": "the sign-in cookie is invalid or expired"})
		return
	}
	query := r.URL.Query()
	if !constantTimeEqual(query.Get("state"), flow.State) {
		fail("", "state", http.StatusBadRequest, map[string]string{"reason": "state does not match"})
		return
	}
	if providerErr := query.Get("error"); providerErr != "" {
		fail("", "denied", http.StatusForbidden, map[string]string{"reason": "the provider answered " + truncateASCII(providerErr, 64)})
		return
	}
	code := query.Get("code")
	if code == "" {
		fail("", "exchange", http.StatusBadRequest, map[string]string{"reason": "no authorization code"})
		return
	}
	rawIDToken, err := svc.oidc.exchange(r.Context(), code, flow.Verifier, flow.Redirect)
	if err != nil {
		log.Printf("OIDC code exchange failed: %v", err)
		outcome := "exchange"
		if errors.Is(err, errOIDCUnavailable) {
			outcome = "unavailable"
		}
		fail("", outcome, http.StatusBadGateway, map[string]string{"reason": err.Error()})
		return
	}
	identity, err := svc.oidc.verify(r.Context(), rawIDToken, flow.Nonce)
	if err != nil {
		log.Printf("OIDC ID token refused: %v", err)
		outcome := "token"
		switch {
		case errors.Is(err, errOIDCUnavailable):
			outcome = "unavailable"
		case errors.Is(err, errOIDCNoEmail), errors.Is(err, errOIDCEmailUnverified):
			outcome = "email"
		}
		fail("", outcome, http.StatusUnauthorized, map[string]string{"reason": err.Error()})
		return
	}
	domain := identity.Email[strings.LastIndex(identity.Email, "@")+1:]
	if !emailDomainAllowed(identity.Email, svc.oidc.cfg.Domains) {
		fail("", "domain", http.StatusForbidden, map[string]string{"domain": domain})
		return
	}
	role := svc.oidc.roleFor(identity.Claims)
	user, outcome, err := svc.syncOIDCAccount(r, identity, role, domain)
	if err != nil {
		var userID string
		if user != nil {
			userID = user.ID
		}
		status := http.StatusForbidden
		if outcome == "" {
			log.Printf("OIDC account sync failed: %v", err)
			outcome = "error"
			status = http.StatusInternalServerError
		}
		fail(userID, outcome, status, map[string]string{"domain": domain, "role": role})
		return
	}
	token, err := svc.issueTokenForContext(r.Context(), user)
	if err != nil {
		if errors.Is(err, ErrUserNotActive) {
			fail(user.ID, "disabled", http.StatusForbidden, map[string]string{"domain": domain, "role": role})
			return
		}
		log.Printf("OIDC session failed: %v", err)
		fail(user.ID, "error", http.StatusInternalServerError, nil)
		return
	}
	setSessionCookies(w, r, svc, token)
	if outcome == "linked" {
		svc.auditOIDC(r, user.ID, outcome, http.StatusOK, map[string]string{"role": user.Role, "domain": domain})
	}
	http.Redirect(w, r, flow.Next, http.StatusFound)
}

var rolePrivilege = map[string]int{RoleViewer: 1, RoleRead: 2, RoleWrite: 3, RoleAdmin: 4}

// roleFor maps the role claim to a dashboard role: the most privileged role
// any of its values maps to, else the default role ("" refuses).
func (p *oidcProvider) roleFor(claims map[string]any) string {
	best := ""
	if p.cfg.RoleClaim != "" {
		var values []string
		switch v := claims[p.cfg.RoleClaim].(type) {
		case string:
			values = []string{v}
		case []any:
			for _, item := range v {
				if text, ok := item.(string); ok {
					values = append(values, text)
				}
			}
		}
		for _, value := range values {
			if role, ok := p.cfg.RoleMap[value]; ok && rolePrivilege[role] > rolePrivilege[best] {
				best = role
			}
		}
	}
	if best == "" {
		return p.cfg.DefaultRole
	}
	return best
}

// syncOIDCAccount finds the account of a verified email or creates it, and
// sets its role to the mapped one at every sign-in, a demotion included.
// Account creation and role changes commit alongside their audit row in one
// transaction; an unchanged account ("linked") is audited once its session opens.
func (s *Service) syncOIDCAccount(r *http.Request, identity *oidcIdentity, role, domain string) (*User, string, error) {
	ctx := r.Context()
	email := strings.ToLower(strings.TrimSpace(identity.Email))
	origin := auditOrigin(r)

	var existing, user *User
	var outcome, refusal string
	err := s.store.withTx(ctx, func(tx *sql.Tx) error {
		var id, currentRole, status string
		lookupErr := tx.QueryRowContext(ctx, `SELECT id, role, status FROM users WHERE email = ?`, email).Scan(&id, &currentRole, &status)
		if lookupErr != nil && !errors.Is(lookupErr, sql.ErrNoRows) {
			return lookupErr
		}
		if lookupErr == nil {
			currentRole = canonicalRole(currentRole)
			existing = &User{ID: id}
			if status != defaultUserStatusActive {
				refusal = "disabled"
				return ErrUserNotActive
			}
		}
		if role == "" {
			refusal = "role"
			return errors.New("no role for this account")
		}
		normalized, normalizeErr := normalizeRole(role)
		if normalizeErr != nil {
			return normalizeErr
		}

		switch {
		case existing == nil:
			name := identity.Name
			if name == "" {
				name, _, _ = strings.Cut(identity.Email, "@")
			}
			created, createErr := createUser(ctx, tx, email, name, "", normalized, defaultUserStatusActive)
			if createErr != nil {
				return createErr
			}
			id = created.ID
			outcome = "created"
		case normalized != currentRole:
			if updateErr := updateUserRoleOrStatusTx(ctx, tx, id, normalized, ""); updateErr != nil {
				return updateErr
			}
			outcome = "role_synced"
		default:
			outcome = "linked"
		}

		if loginErr := updateLoginTime(ctx, tx, id); loginErr != nil {
			return loginErr
		}
		current, readErr := getUserByID(ctx, tx, id)
		if readErr != nil {
			return readErr
		}
		user = current
		if outcome == "linked" {
			return nil
		}
		return auditTx(ctx, tx, origin, AuditLog{
			UserID:   id,
			Action:   "auth.oidc." + outcome,
			Resource: oidcCallbackPath,
		}, auditExtra{
			Outcome: outcome,
			Role:    current.Role,
			Domain:  domain,
		})
	})
	if err != nil {
		return existing, refusal, err
	}
	return user, outcome, nil
}

// auditOIDC records one sign-in outcome. It never records a token, a code or
// the email itself.
func (s *Service) auditOIDC(r *http.Request, userID, outcome string, status int, extra map[string]string) {
	payload := map[string]string{"outcome": outcome}
	for key, value := range extra {
		payload[key] = value
	}
	encoded, _ := json.Marshal(payload)
	if err := s.store.AddAuditLog(r.Context(), AuditLog{
		UserID:     userID,
		Action:     "auth.oidc." + outcome,
		Resource:   oidcCallbackPath,
		Method:     r.Method,
		Path:       r.URL.Path,
		IP:         r.RemoteAddr,
		UserAgent:  r.UserAgent(),
		StatusCode: status,
		CreatedAt:  time.Now().Unix(),
		ExtraJSON:  string(encoded),
	}); err != nil {
		log.Printf("audit log write failed for OIDC outcome %s: %v", outcome, err)
	}
}

func truncateASCII(value string, limit int) string {
	var b strings.Builder
	for _, r := range value {
		if b.Len() >= limit {
			break
		}
		if r >= 0x20 && r < 0x7f {
			b.WriteRune(r)
		}
	}
	return b.String()
}
