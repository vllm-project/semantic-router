package auth

import (
	"context"
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"math/bits"
	"net/netip"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
)

// SignupConfig is the operator's sign-up policy. Self-service accounts are
// always viewers; only an admin can raise one's role.
type SignupConfig struct {
	// Open turns sign-up on; an admin can still close it at runtime.
	Open bool
	// Domains, when set, are the only email domains (and their subdomains)
	// that may sign up.
	Domains []string
	// PowBits is the proof of work each sign-up pays: a SHA-256 of the
	// challenge and a nonce with this many leading zero bits.
	PowBits int
	// PerNetworkHour and PerNetworkDay bound the sign-ups from one network;
	// DailyLimit bounds them all. Zero means no limit.
	PerNetworkHour int
	PerNetworkDay  int
	DailyLimit     int
	// ChallengesPerMinute bounds the challenges one network is issued.
	ChallengesPerMinute int
	ChallengeTTL        time.Duration
}

const (
	defaultSignupPowBits        = 20
	defaultSignupChallengeTTL   = 5 * time.Minute
	defaultSignupChallengesRate = 20
	// MinSignupPasswordCharacters is stricter than an admin-set password:
	// nobody vouches for a self-service account.
	MinSignupPasswordCharacters = 10
	maxSignupNameRunes          = 80
	signupSettingOpen           = "signup.open"
	loginFailWindow             = 10 * time.Minute
	loginFailsPerEmail          = 8
	loginFailsPerNetwork        = 40
)

var (
	ErrSignupClosed        = errors.New("sign-up is closed; ask an admin for an invitation")
	ErrSignupDomain        = errors.New("this email domain cannot sign up here")
	ErrSignupEmailTaken    = errors.New("an account with this email already exists; sign in instead")
	ErrSignupNetworkLimit  = errors.New("too many accounts were created from your network; try again later")
	ErrSignupDailyLimit    = errors.New("sign-up has reached today's limit; try again tomorrow")
	ErrSignupChallengeRate = errors.New("too many sign-up attempts from your network; wait a minute")
	ErrSignupProof         = errors.New("the proof of work is missing, expired or wrong; start again")
	ErrSignupName          = fmt.Errorf("name must be 1 to %d characters", maxSignupNameRunes)
	ErrLoginThrottled      = errors.New("too many failed sign-ins; wait ten minutes and try again")
)

// SignupPasswordError says which password rule a sign-up broke.
type SignupPasswordError struct{ Rule string }

func (e SignupPasswordError) Error() string { return e.Rule }

// commonPasswords are refused outright; an attacker tries them first.
var commonPasswords = map[string]bool{}

func init() {
	for _, password := range strings.Fields(`password password1 password12 password123 password1234 passw0rd123
		1234567890 12345678910 0123456789 0987654321 qwertyuiop qwertyuiop1 qwerty1234 qwerty12345
		1q2w3e4r5t 1qaz2wsx3edc asdfghjkl1 iloveyou12 iloveyou123 letmein123 welcome123 welcome1234
		administrator admin12345 admin123456 changeme123 trustno1234 football123 baseball123 dragon1234
		sunshine123 princess123 monkey12345 superman123 abcdefghij abc1234567 aaaaaaaaaa 1111111111
		zaq12wsxcde starwars123 whatever123 computer123 internet123 dashboard123 semanticrouter`) {
		commonPasswords[password] = true
	}
}

// ValidateSignupPassword applies the sign-up rules on top of ValidatePassword:
// at least MinSignupPasswordCharacters, not the email or its name, not one
// repeated character, not a common password.
func ValidateSignupPassword(email, password string) error {
	if utf8.RuneCountInString(password) < MinSignupPasswordCharacters {
		return SignupPasswordError{fmt.Sprintf("password must be at least %d characters", MinSignupPasswordCharacters)}
	}
	if err := ValidatePassword(password); err != nil {
		return SignupPasswordError{err.Error()}
	}
	lower := strings.ToLower(password)
	local, _, _ := strings.Cut(strings.ToLower(email), "@")
	if lower == strings.ToLower(email) || (len(local) >= 4 && strings.Contains(lower, local)) {
		return SignupPasswordError{"password must not contain your email address"}
	}
	if strings.Count(password, string([]rune(password)[0])) == utf8.RuneCountInString(password) {
		return SignupPasswordError{"password must not be one repeated character"}
	}
	if commonPasswords[lower] {
		return SignupPasswordError{"this password is too common; choose another"}
	}
	return nil
}

// signupState holds sign-up's in-memory limits: spent challenges until they
// expire, challenge issue buckets and failed sign-ins. The dashboard runs one
// replica, so process memory is the right place.
type signupState struct {
	mu         sync.Mutex
	config     SignupConfig
	proxies    TrustedProxies
	spent      map[string]time.Time
	issued     map[string][]time.Time
	loginFails map[string][]time.Time
	now        func() time.Time
}

func newSignupState() *signupState {
	return &signupState{spent: map[string]time.Time{}, issued: map[string][]time.Time{}, loginFails: map[string][]time.Time{}, now: time.Now}
}

// ConfigureSignup installs the sign-up policy and the trusted proxies. Called
// once during route setup, before the server serves.
func (s *Service) ConfigureSignup(config SignupConfig, proxies TrustedProxies) {
	if config.PowBits <= 0 {
		config.PowBits = defaultSignupPowBits
	}
	if config.ChallengeTTL <= 0 {
		config.ChallengeTTL = defaultSignupChallengeTTL
	}
	if config.ChallengesPerMinute <= 0 {
		config.ChallengesPerMinute = defaultSignupChallengesRate
	}
	for index, domain := range config.Domains {
		config.Domains[index] = strings.ToLower(strings.TrimPrefix(strings.TrimSpace(domain), "@"))
	}
	s.signup.mu.Lock()
	s.signup.config = config
	s.signup.proxies = proxies
	s.signup.mu.Unlock()
}

func (s *Service) signupConfig() SignupConfig {
	s.signup.mu.Lock()
	defer s.signup.mu.Unlock()
	config := s.signup.config
	config.Domains = append([]string(nil), config.Domains...)
	return config
}

// SignupOpen is the operator's setting unless an admin changed it at runtime.
func (s *Service) SignupOpen(ctx context.Context) bool {
	if value, ok, err := s.store.Setting(ctx, signupSettingOpen); err == nil && ok {
		return value == "true"
	}
	return s.signupConfig().Open
}

// SetSignupOpen records an admin's runtime choice.
func (s *Service) SetSignupOpen(ctx context.Context, open bool, actorID string) error {
	return s.store.PutSetting(ctx, signupSettingOpen, strconv.FormatBool(open), actorID)
}

// SetSignupOpenAuthorized records an admin's runtime choice and its audit event
// in one authorized transaction.
func (s *Service) SetSignupOpenAuthorized(ctx context.Context, actor AuthContext, open bool, origin AuditOrigin) error {
	return s.store.SetSignupOpenAuthorized(ctx, actor, open, origin)
}

// SignupInfo is what the login page needs to offer sign-up.
type SignupInfo struct {
	Open                bool     `json:"open"`
	Role                string   `json:"role"`
	Domains             []string `json:"domains"`
	PowBits             int      `json:"powBits"`
	MinPasswordLength   int      `json:"minPasswordLength"`
	MaxPasswordBytes    int      `json:"maxPasswordBytes"`
	EmailVerified       bool     `json:"emailVerified"`
	ChallengeTTLSeconds int      `json:"challengeTtlSeconds"`
}

func (s *Service) SignupInfo(ctx context.Context) SignupInfo {
	config := s.signupConfig()
	return SignupInfo{
		Open: s.SignupOpen(ctx), Role: RoleViewer, Domains: config.Domains, PowBits: config.PowBits,
		MinPasswordLength: MinSignupPasswordCharacters, MaxPasswordBytes: MaxPasswordBytes,
		ChallengeTTLSeconds: int(config.ChallengeTTL.Seconds()),
	}
}

func (s *Service) signupMAC(parts ...string) string {
	mac := hmac.New(sha256.New, s.jwtSecret)
	mac.Write([]byte("dashboard-signup"))
	for _, part := range parts {
		mac.Write([]byte{0})
		mac.Write([]byte(part))
	}
	return hex.EncodeToString(mac.Sum(nil))
}

// networkHash names a network without keeping its address.
func (s *Service) networkHash(addr netip.Addr) string {
	return s.signupMAC("network", networkOf(addr))[:16]
}

// SignupChallenge is a stateless signed proof-of-work challenge.
type SignupChallenge struct {
	Challenge  string    `json:"challenge"`
	Difficulty int       `json:"difficulty"`
	Algorithm  string    `json:"algorithm"`
	ExpiresAt  time.Time `json:"expiresAt"`
}

// NewSignupChallenge issues a challenge to the network of addr, within the
// network's challenge rate.
func (s *Service) NewSignupChallenge(ctx context.Context, addr netip.Addr) (SignupChallenge, error) {
	if !s.SignupOpen(ctx) {
		return SignupChallenge{}, ErrSignupClosed
	}
	config := s.signupConfig()
	network := s.networkHash(addr)
	if !s.signup.take(s.signup.issued, network, config.ChallengesPerMinute, time.Minute) {
		return SignupChallenge{}, ErrSignupChallengeRate
	}
	random := make([]byte, 16)
	if _, err := rand.Read(random); err != nil {
		return SignupChallenge{}, err
	}
	expires := s.signup.now().Add(config.ChallengeTTL).UTC().Truncate(time.Second)
	fields := []string{"v1", strconv.FormatInt(expires.Unix(), 10), strconv.Itoa(config.PowBits), hex.EncodeToString(random), network}
	challenge := strings.Join(append(fields[:4:4], s.signupMAC(fields...)[:32]), ".")
	return SignupChallenge{Challenge: challenge, Difficulty: config.PowBits, Algorithm: "sha256", ExpiresAt: expires}, nil
}

// take records one event for key unless limit events already fall inside
// window.
func (st *signupState) take(events map[string][]time.Time, key string, limit int, window time.Duration) bool {
	st.mu.Lock()
	defer st.mu.Unlock()
	now := st.now()
	kept := recentEvents(events[key], now.Add(-window))
	if limit > 0 && len(kept) >= limit {
		events[key] = kept
		return false
	}
	events[key] = append(kept, now)
	return true
}

func recentEvents(events []time.Time, since time.Time) []time.Time {
	kept := events[:0]
	for _, at := range events {
		if at.After(since) {
			kept = append(kept, at)
		}
	}
	return kept
}

// verifySignupProof checks the challenge's signature, network, expiry, single
// use and work.
func (s *Service) verifySignupProof(challenge, nonce string, network string) error {
	parts := strings.Split(challenge, ".")
	if len(parts) != 5 || parts[0] != "v1" || nonce == "" || len(nonce) > 24 {
		return ErrSignupProof
	}
	for _, c := range nonce {
		if c < '0' || c > '9' {
			return ErrSignupProof
		}
	}
	want := s.signupMAC(parts[0], parts[1], parts[2], parts[3], network)[:32]
	if !hmac.Equal([]byte(parts[4]), []byte(want)) {
		return ErrSignupProof
	}
	expires, expiresErr := strconv.ParseInt(parts[1], 10, 64)
	difficulty, difficultyErr := strconv.Atoi(parts[2])
	if expiresErr != nil || difficultyErr != nil || difficulty < s.signupConfig().PowBits || s.signup.now().Unix() > expires {
		return ErrSignupProof
	}
	sum := sha256.Sum256([]byte(challenge + ":" + nonce))
	if leadingZeroBits(sum[:]) < difficulty {
		return ErrSignupProof
	}
	s.signup.mu.Lock()
	defer s.signup.mu.Unlock()
	now := s.signup.now()
	for spent, until := range s.signup.spent {
		if now.After(until) {
			delete(s.signup.spent, spent)
		}
	}
	if _, used := s.signup.spent[challenge]; used {
		return ErrSignupProof
	}
	s.signup.spent[challenge] = time.Unix(expires, 0)
	return nil
}

func leadingZeroBits(sum []byte) int {
	count := 0
	for _, b := range sum {
		if b == 0 {
			count += 8
			continue
		}
		return count + bits.LeadingZeros8(b)
	}
	return count
}

// SignupRequest is one self-service sign-up.
type SignupRequest struct {
	Email     string `json:"email"`
	Name      string `json:"name"`
	Password  string `json:"password"`
	Challenge string `json:"challenge"`
	Nonce     string `json:"nonce"`
}

func emailDomainAllowed(email string, domains []string) bool {
	if len(domains) == 0 {
		return true
	}
	domain := email[strings.LastIndex(email, "@")+1:]
	for _, allowed := range domains {
		if domain == allowed || strings.HasSuffix(domain, "."+allowed) {
			return true
		}
	}
	return false
}

// Signup creates a viewer account for the visitor at addr and signs it in.
func (s *Service) Signup(ctx context.Context, request SignupRequest, addr netip.Addr) (string, *User, error) {
	return s.SignupWithAudit(ctx, request, addr, AuditOrigin{})
}

// SignupWithAudit creates a viewer account with its audit record atomically and signs it in.
func (s *Service) SignupWithAudit(ctx context.Context, request SignupRequest, addr netip.Addr, origin AuditOrigin) (string, *User, error) {
	if !s.SignupOpen(ctx) {
		return "", nil, ErrSignupClosed
	}
	config := s.signupConfig()
	network := s.networkHash(addr)
	if err := s.verifySignupProof(request.Challenge, request.Nonce, network); err != nil {
		return "", nil, err
	}
	email, name, err := validateInvitationIdentity(request.Email, strings.TrimSpace(request.Name))
	if errors.Is(err, ErrInvalidInvitationName) {
		local, _, _ := strings.Cut(strings.ToLower(strings.TrimSpace(request.Email)), "@")
		email, name, err = validateInvitationIdentity(request.Email, local)
	}
	if err != nil {
		return "", nil, err
	}
	if utf8.RuneCountInString(name) > maxSignupNameRunes || strings.ContainsAny(name, "\r\n\t<>") {
		return "", nil, ErrSignupName
	}
	if !emailDomainAllowed(email, config.Domains) {
		return "", nil, ErrSignupDomain
	}
	if err = ValidateSignupPassword(email, request.Password); err != nil {
		return "", nil, err
	}
	now := s.signup.now()
	if err = s.store.CheckSignupLimits(ctx, network, now, config); err != nil {
		return "", nil, err
	}
	hash, err := s.HashPassword(request.Password)
	if err != nil {
		return "", nil, err
	}
	user, err := s.store.CreateSignupUserWithAudit(ctx, email, name, hash, network, now, origin)
	if err != nil {
		return "", nil, err
	}
	token, err := s.issueTokenForContext(ctx, user)
	return token, user, err
}

// allowLogin reports whether email and the network of addr may try a
// password now. The network counts only behind trusted proxies: without
// them, a Dashboard behind an ingress sees every client as the ingress, and
// one guesser would lock everyone out.
func (s *Service) allowLogin(email string, addr netip.Addr, ok bool) bool {
	s.signup.mu.Lock()
	defer s.signup.mu.Unlock()
	ok = ok && s.signup.proxies.Configured()
	since := s.signup.now().Add(-loginFailWindow)
	if len(recentEvents(s.signup.loginFails["email:"+strings.ToLower(email)], since)) >= loginFailsPerEmail {
		return false
	}
	return !ok || len(recentEvents(s.signup.loginFails["network:"+networkOf(addr)], since)) < loginFailsPerNetwork
}

func (s *Service) failLogin(email string, addr netip.Addr, ok bool) {
	s.signup.mu.Lock()
	defer s.signup.mu.Unlock()
	ok = ok && s.signup.proxies.Configured()
	now := s.signup.now()
	keys := []string{"email:" + strings.ToLower(email)}
	if ok {
		keys = append(keys, "network:"+networkOf(addr))
	}
	for _, key := range keys {
		s.signup.loginFails[key] = append(recentEvents(s.signup.loginFails[key], now.Add(-loginFailWindow)), now)
	}
}
