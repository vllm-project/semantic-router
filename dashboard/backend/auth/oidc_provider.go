package auth

import (
	"context"
	"crypto"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rsa"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/big"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"

	"github.com/golang-jwt/jwt/v5"
)

// OIDCConfig is what the OIDC sign-in needs from the dashboard's settings.
type OIDCConfig struct {
	Issuer       string
	ClientID     string
	ClientSecret string
	Scopes       []string
	RedirectURL  string
	Label        string
	LogoURL      string
	RoleClaim    string
	RoleMap      map[string]string
	Domains      []string
	DefaultRole  string
	ClockSkew    time.Duration
}

const (
	oidcDiscoveryTTL   = time.Hour
	oidcJWKSRefetchGap = 30 * time.Second
	oidcMaxResponse    = 1 << 20
)

var (
	errOIDCUnavailable = errors.New("the identity provider is unavailable")
	errOIDCToken       = errors.New("the identity provider's ID token did not verify")
	errOIDCExchange    = errors.New("the identity provider refused the authorization code")
)

type oidcDiscovery struct {
	Issuer                string `json:"issuer"`
	AuthorizationEndpoint string `json:"authorization_endpoint"`
	TokenEndpoint         string `json:"token_endpoint"`
	JWKSURI               string `json:"jwks_uri"`
}

// oidcProvider talks to one OpenID Connect provider: discovery, its signing
// keys, the code exchange and ID token checks.
type oidcProvider struct {
	cfg    OIDCConfig
	client *http.Client
	now    func() time.Time

	mu          sync.Mutex
	discovery   *oidcDiscovery
	discoveryAt time.Time
	keys        map[string]crypto.PublicKey
	keysAt      time.Time
}

func newOIDCProvider(cfg OIDCConfig, client *http.Client) *oidcProvider {
	if client == nil {
		client = &http.Client{Timeout: 10 * time.Second}
	}
	return &oidcProvider{cfg: cfg, client: client, now: time.Now}
}

func (p *oidcProvider) getJSON(ctx context.Context, endpoint string, out any) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return err
	}
	req.Header.Set("Accept", "application/json")
	resp, err := p.client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("%s answered %d", endpoint, resp.StatusCode)
	}
	return json.NewDecoder(io.LimitReader(resp.Body, oidcMaxResponse)).Decode(out)
}

// endpoints returns the provider's discovery document, fetched at most once an
// hour. The document must name the configured issuer exactly.
func (p *oidcProvider) endpoints(ctx context.Context) (*oidcDiscovery, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.discovery != nil && p.now().Sub(p.discoveryAt) < oidcDiscoveryTTL {
		return p.discovery, nil
	}
	var doc oidcDiscovery
	if err := p.getJSON(ctx, p.cfg.Issuer+"/.well-known/openid-configuration", &doc); err != nil {
		return nil, fmt.Errorf("%w: discovery: %w", errOIDCUnavailable, err)
	}
	if doc.Issuer != p.cfg.Issuer {
		return nil, fmt.Errorf("%w: discovery names issuer %q, not %q", errOIDCUnavailable, doc.Issuer, p.cfg.Issuer)
	}
	for name, endpoint := range map[string]string{"authorization_endpoint": doc.AuthorizationEndpoint, "token_endpoint": doc.TokenEndpoint, "jwks_uri": doc.JWKSURI} {
		parsed, err := url.Parse(endpoint)
		if err != nil || parsed.Host == "" || (parsed.Scheme != "https" && !strings.HasPrefix(p.cfg.Issuer, "http://")) {
			return nil, fmt.Errorf("%w: discovery has no usable %s", errOIDCUnavailable, name)
		}
	}
	p.discovery, p.discoveryAt = &doc, p.now()
	return p.discovery, nil
}

type jsonWebKey struct {
	Kty string `json:"kty"`
	Kid string `json:"kid"`
	Use string `json:"use"`
	Alg string `json:"alg"`
	N   string `json:"n"`
	E   string `json:"e"`
	Crv string `json:"crv"`
	X   string `json:"x"`
	Y   string `json:"y"`
}

func (k jsonWebKey) publicKey() (crypto.PublicKey, error) {
	decode := func(s string) (*big.Int, error) {
		raw, err := base64.RawURLEncoding.DecodeString(strings.TrimRight(s, "="))
		if err != nil || len(raw) == 0 {
			return nil, errors.New("bad key number")
		}
		return new(big.Int).SetBytes(raw), nil
	}
	switch k.Kty {
	case "RSA":
		n, err := decode(k.N)
		if err != nil {
			return nil, err
		}
		e, err := decode(k.E)
		if err != nil || !e.IsInt64() || e.Int64() < 3 || n.BitLen() < 2048 {
			return nil, errors.New("unusable RSA key")
		}
		return &rsa.PublicKey{N: n, E: int(e.Int64())}, nil
	case "EC":
		var curve elliptic.Curve
		switch k.Crv {
		case "P-256":
			curve = elliptic.P256()
		case "P-384":
			curve = elliptic.P384()
		default:
			return nil, errors.New("unsupported curve")
		}
		x, err := decode(k.X)
		if err != nil {
			return nil, err
		}
		y, err := decode(k.Y)
		if err != nil {
			return nil, err
		}
		//nolint:staticcheck // IsOnCurve guards a key read from the network.
		if !curve.IsOnCurve(x, y) {
			return nil, errors.New("EC key not on its curve")
		}
		return &ecdsa.PublicKey{Curve: curve, X: x, Y: y}, nil
	default:
		return nil, errors.New("unsupported key type")
	}
}

// key returns the signing key kid names. An unknown kid fetches the key set
// again, at most once every 30 seconds, so a rotated key is picked up.
func (p *oidcProvider) key(ctx context.Context, kid string) (crypto.PublicKey, error) {
	doc, err := p.endpoints(ctx)
	if err != nil {
		return nil, err
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if found := pickKey(p.keys, kid); found != nil {
		return found, nil
	}
	if p.keys != nil && p.now().Sub(p.keysAt) < oidcJWKSRefetchGap {
		return nil, fmt.Errorf("%w: no signing key %q", errOIDCToken, kid)
	}
	var set struct {
		Keys []jsonWebKey `json:"keys"`
	}
	if err := p.getJSON(ctx, doc.JWKSURI, &set); err != nil {
		return nil, fmt.Errorf("%w: keys: %w", errOIDCUnavailable, err)
	}
	keys := map[string]crypto.PublicKey{}
	for _, jwk := range set.Keys {
		if jwk.Use != "" && jwk.Use != "sig" {
			continue
		}
		if public, keyErr := jwk.publicKey(); keyErr == nil {
			keys[jwk.Kid] = public
		}
	}
	p.keys, p.keysAt = keys, p.now()
	if found := pickKey(keys, kid); found != nil {
		return found, nil
	}
	return nil, fmt.Errorf("%w: no signing key %q", errOIDCToken, kid)
}

// pickKey finds kid; a token without one may use a set of exactly one key.
func pickKey(keys map[string]crypto.PublicKey, kid string) crypto.PublicKey {
	if found, ok := keys[kid]; ok {
		return found
	}
	if kid == "" && len(keys) == 1 {
		for _, only := range keys {
			return only
		}
	}
	return nil
}

// oidcIdentity is what a verified ID token says about the person.
type oidcIdentity struct {
	Subject string
	Email   string
	Name    string
	Claims  map[string]any
}

// verify checks an ID token: the signature by one of the provider's keys with
// an asymmetric algorithm, iss, aud and azp, exp, iat and nbf within the clock
// skew, the nonce, and a verified email.
func (p *oidcProvider) verify(ctx context.Context, raw, nonce string) (*oidcIdentity, error) {
	claims := jwt.MapClaims{}
	parser := jwt.NewParser(
		jwt.WithValidMethods([]string{"RS256", "RS384", "RS512", "PS256", "PS384", "PS512", "ES256", "ES384"}),
		jwt.WithIssuer(p.cfg.Issuer),
		jwt.WithAudience(p.cfg.ClientID),
		jwt.WithLeeway(p.cfg.ClockSkew),
		jwt.WithIssuedAt(),
		jwt.WithExpirationRequired(),
		jwt.WithTimeFunc(p.now),
	)
	_, err := parser.ParseWithClaims(raw, claims, func(token *jwt.Token) (any, error) {
		kid, _ := token.Header["kid"].(string)
		return p.key(ctx, kid)
	})
	if err != nil {
		if errors.Is(err, errOIDCUnavailable) {
			return nil, err
		}
		return nil, fmt.Errorf("%w: %w", errOIDCToken, err)
	}
	if _, ok := claims["iat"]; !ok {
		return nil, fmt.Errorf("%w: no iat", errOIDCToken)
	}
	audience, _ := claims.GetAudience()
	azp, _ := claims["azp"].(string)
	if (len(audience) > 1 || azp != "") && azp != p.cfg.ClientID {
		return nil, fmt.Errorf("%w: azp %q is not this client", errOIDCToken, azp)
	}
	if got, _ := claims["nonce"].(string); nonce == "" || !constantTimeEqual(got, nonce) {
		return nil, fmt.Errorf("%w: the nonce does not match", errOIDCToken)
	}
	subject, _ := claims["sub"].(string)
	email, _ := claims["email"].(string)
	email = strings.ToLower(strings.TrimSpace(email))
	if subject == "" || email == "" || !strings.Contains(email, "@") {
		return nil, errOIDCNoEmail
	}
	if !claimTrue(claims["email_verified"]) {
		return nil, errOIDCEmailUnverified
	}
	name, _ := claims["name"].(string)
	return &oidcIdentity{Subject: subject, Email: email, Name: strings.TrimSpace(name), Claims: claims}, nil
}

func claimTrue(value any) bool {
	switch v := value.(type) {
	case bool:
		return v
	case string:
		return strings.EqualFold(v, "true")
	default:
		return false
	}
}

// exchange trades an authorization code and its PKCE verifier for an ID token
// at the token endpoint, authenticating with client_secret_basic when the
// client has a secret.
func (p *oidcProvider) exchange(ctx context.Context, code, verifier, redirectURL string) (string, error) {
	doc, err := p.endpoints(ctx)
	if err != nil {
		return "", err
	}
	form := url.Values{
		"grant_type":    {"authorization_code"},
		"code":          {code},
		"redirect_uri":  {redirectURL},
		"code_verifier": {verifier},
	}
	if p.cfg.ClientSecret == "" {
		form.Set("client_id", p.cfg.ClientID)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, doc.TokenEndpoint, strings.NewReader(form.Encode()))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	req.Header.Set("Accept", "application/json")
	if p.cfg.ClientSecret != "" {
		req.SetBasicAuth(url.QueryEscape(p.cfg.ClientID), url.QueryEscape(p.cfg.ClientSecret))
	}
	resp, err := p.client.Do(req)
	if err != nil {
		return "", fmt.Errorf("%w: token endpoint: %w", errOIDCUnavailable, err)
	}
	defer resp.Body.Close()
	var body struct {
		IDToken string `json:"id_token"`
		Error   string `json:"error"`
	}
	decodeErr := json.NewDecoder(io.LimitReader(resp.Body, oidcMaxResponse)).Decode(&body)
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("%w: %d %s", errOIDCExchange, resp.StatusCode, body.Error)
	}
	if decodeErr != nil || body.IDToken == "" {
		return "", fmt.Errorf("%w: no ID token", errOIDCExchange)
	}
	return body.IDToken, nil
}

// authorizeURL is where the browser goes to sign in.
func (p *oidcProvider) authorizeURL(ctx context.Context, redirectURL, state, nonce, challenge string) (string, error) {
	doc, err := p.endpoints(ctx)
	if err != nil {
		return "", err
	}
	target, err := url.Parse(doc.AuthorizationEndpoint)
	if err != nil {
		return "", err
	}
	query := target.Query()
	query.Set("response_type", "code")
	query.Set("client_id", p.cfg.ClientID)
	query.Set("redirect_uri", redirectURL)
	query.Set("scope", strings.Join(p.cfg.Scopes, " "))
	query.Set("state", state)
	query.Set("nonce", nonce)
	query.Set("code_challenge", challenge)
	query.Set("code_challenge_method", "S256")
	target.RawQuery = query.Encode()
	return target.String(), nil
}
