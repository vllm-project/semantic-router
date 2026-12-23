package authzrbac

import (
	"context"
	"crypto"
	"crypto/rand"
	"crypto/rsa"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"math/big"
	"strings"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes"
)

// The gateway's jwt_authn provider accepts tokens from this issuer for this
// audience, signed by the key the profile generates at setup.
const (
	jwtIssuer   = "https://authz-rbac.e2e.invalid"
	jwtAudience = "semantic-router-e2e"
	jwtKeyID    = "authz-rbac-e2e"

	// jwksPlaceholder marks where gwapi-resources.yaml takes the public JWKS.
	jwksPlaceholder = "${AUTHZ_RBAC_JWKS}"

	// The authz-routing testcase reads the tokens from this Secret, so a run
	// with -skip-setup uses the tokens of the deployed gateway's key.
	tokenSecretNamespace = "default"
	tokenSecretName      = "authz-rbac-test-tokens" // #nosec G101 -- the Secret's name, not a credential
)

// testIdentity is one caller the profile issues a token for. Groups is a
// comma-separated string claim: jwt_authn copies a string claim verbatim into
// x-authz-user-groups, where an array claim would arrive base64 JSON.
type testIdentity struct {
	Key     string
	Subject string
	Groups  string
}

// testIdentities covers each role binding in values.yaml and one group that
// no binding names.
var testIdentities = []testIdentity{
	{Key: "admin", Subject: "alice", Groups: "platform-admins"},
	{Key: "premium", Subject: "bob", Groups: "premium-tier"},
	{Key: "free", Subject: "carol", Groups: "free-tier"},
	{Key: "unbound", Subject: "dave", Groups: "guest-tier"},
}

// testIssuer holds a key pair generated for one profile setup. The private
// key never leaves the process: only its public JWKS and the tokens it signs
// reach the cluster.
type testIssuer struct {
	key *rsa.PrivateKey
}

func newTestIssuer() (*testIssuer, error) {
	key, err := rsa.GenerateKey(rand.Reader, 2048)
	if err != nil {
		return nil, fmt.Errorf("generate signing key: %w", err)
	}
	return &testIssuer{key: key}, nil
}

// jwks returns the public key as a one-key JWKS document.
func (i *testIssuer) jwks() (string, error) {
	pub := i.key.PublicKey
	doc := map[string]any{
		"keys": []map[string]string{{
			"kty": "RSA",
			"alg": "RS256",
			"use": "sig",
			"kid": jwtKeyID,
			"n":   base64.RawURLEncoding.EncodeToString(pub.N.Bytes()),
			"e":   base64.RawURLEncoding.EncodeToString(big.NewInt(int64(pub.E)).Bytes()),
		}},
	}
	data, err := json.Marshal(doc)
	if err != nil {
		return "", fmt.Errorf("marshal jwks: %w", err)
	}
	return string(data), nil
}

// token signs an RS256 JWT for one identity. It carries no exp, so a later
// run against the same deployment can still use it; the key lives only as
// long as that deployment.
func (i *testIssuer) token(id testIdentity, issuedAt time.Time) (string, error) {
	header, err := json.Marshal(map[string]string{"alg": "RS256", "typ": "JWT", "kid": jwtKeyID})
	if err != nil {
		return "", fmt.Errorf("marshal jwt header: %w", err)
	}
	claims, err := json.Marshal(map[string]any{
		"iss":    jwtIssuer,
		"aud":    jwtAudience,
		"sub":    id.Subject,
		"groups": id.Groups,
		"iat":    issuedAt.Unix(),
	})
	if err != nil {
		return "", fmt.Errorf("marshal jwt claims: %w", err)
	}
	signingInput := base64.RawURLEncoding.EncodeToString(header) + "." + base64.RawURLEncoding.EncodeToString(claims)
	digest := sha256.Sum256([]byte(signingInput))
	signature, err := rsa.SignPKCS1v15(rand.Reader, i.key, crypto.SHA256, digest[:])
	if err != nil {
		return "", fmt.Errorf("sign jwt: %w", err)
	}
	return signingInput + "." + base64.RawURLEncoding.EncodeToString(signature), nil
}

// tokens signs one token per test identity, keyed by testIdentity.Key.
func (i *testIssuer) tokens(issuedAt time.Time) (map[string]string, error) {
	out := make(map[string]string, len(testIdentities))
	for _, id := range testIdentities {
		token, err := i.token(id, issuedAt)
		if err != nil {
			return nil, fmt.Errorf("token for %s: %w", id.Key, err)
		}
		out[id.Key] = token
	}
	return out, nil
}

// renderGatewayResources puts the JWKS in place of the manifest's one
// placeholder. The JWKS is JSON without single quotes, so it fits the
// single-quoted YAML scalar that holds the placeholder.
func renderGatewayResources(manifest, jwks string) (string, error) {
	if n := strings.Count(manifest, jwksPlaceholder); n != 1 {
		return "", fmt.Errorf("gateway resources hold %d %s placeholders, want 1", n, jwksPlaceholder)
	}
	if strings.Contains(jwks, "'") {
		return "", fmt.Errorf("jwks must not contain a single quote")
	}
	return strings.Replace(manifest, jwksPlaceholder, jwks, 1), nil
}

// storeTokens writes the tokens to the Secret the testcase reads, replacing
// the tokens of an earlier setup.
func storeTokens(ctx context.Context, client kubernetes.Interface, tokens map[string]string) error {
	secret := &corev1.Secret{
		ObjectMeta: metav1.ObjectMeta{Name: tokenSecretName, Namespace: tokenSecretNamespace},
		Type:       corev1.SecretTypeOpaque,
		StringData: tokens,
	}
	secrets := client.CoreV1().Secrets(tokenSecretNamespace)
	_, err := secrets.Create(ctx, secret, metav1.CreateOptions{})
	if apierrors.IsAlreadyExists(err) {
		_, err = secrets.Update(ctx, secret, metav1.UpdateOptions{})
	}
	if err != nil {
		return fmt.Errorf("store test tokens in %s/%s: %w", tokenSecretNamespace, tokenSecretName, err)
	}
	return nil
}

func deleteTokens(ctx context.Context, client kubernetes.Interface) error {
	err := client.CoreV1().Secrets(tokenSecretNamespace).Delete(ctx, tokenSecretName, metav1.DeleteOptions{})
	if err != nil && !apierrors.IsNotFound(err) {
		return err
	}
	return nil
}
