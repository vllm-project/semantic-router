package authzrbac

import (
	"crypto"
	"crypto/rsa"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"math/big"
	"os"
	"strings"
	"testing"
	"time"

	"sigs.k8s.io/yaml"
)

func TestIssuerTokensVerifyAgainstRenderedJWKS(t *testing.T) {
	issuer, err := newTestIssuer()
	if err != nil {
		t.Fatal(err)
	}
	jwks, err := issuer.jwks()
	if err != nil {
		t.Fatal(err)
	}
	pub := publicKeyFromJWKS(t, jwks)

	tokens, err := issuer.tokens(time.Unix(1700000000, 0))
	if err != nil {
		t.Fatal(err)
	}
	if len(tokens) != len(testIdentities) {
		t.Fatalf("got %d tokens, want %d", len(tokens), len(testIdentities))
	}
	for _, id := range testIdentities {
		parts := strings.Split(tokens[id.Key], ".")
		if len(parts) != 3 {
			t.Fatalf("%s token has %d parts", id.Key, len(parts))
		}
		signature := decodeSegment(t, parts[2])
		digest := sha256.Sum256([]byte(parts[0] + "." + parts[1]))
		if err := rsa.VerifyPKCS1v15(pub, crypto.SHA256, digest[:], signature); err != nil {
			t.Fatalf("%s token does not verify against the JWKS: %v", id.Key, err)
		}

		var claims map[string]any
		if err := json.Unmarshal(decodeSegment(t, parts[1]), &claims); err != nil {
			t.Fatal(err)
		}
		if claims["iss"] != jwtIssuer || claims["aud"] != jwtAudience || claims["sub"] != id.Subject || claims["groups"] != id.Groups {
			t.Fatalf("%s claims = %v", id.Key, claims)
		}
	}
}

func TestGatewayResourcesRenderJWKSIntoValidYAML(t *testing.T) {
	manifest, err := os.ReadFile("gateway-resources/gwapi-resources.yaml")
	if err != nil {
		t.Fatal(err)
	}
	issuer, err := newTestIssuer()
	if err != nil {
		t.Fatal(err)
	}
	jwks, err := issuer.jwks()
	if err != nil {
		t.Fatal(err)
	}
	rendered, err := renderGatewayResources(string(manifest), jwks)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(rendered, jwksPlaceholder) {
		t.Fatal("rendered manifest still holds the placeholder")
	}

	found := false
	for _, doc := range strings.Split(rendered, "\n---\n") {
		var obj map[string]any
		if err := yaml.Unmarshal([]byte(doc), &obj); err != nil {
			t.Fatalf("rendered document does not parse: %v", err)
		}
		if strings.Contains(doc, "jwt_authn") {
			found = true
			if !strings.Contains(doc, jwks) {
				t.Fatal("jwt_authn document lacks the rendered JWKS")
			}
		}
	}
	if !found {
		t.Fatal("gateway resources hold no jwt_authn filter")
	}

	if _, err := renderGatewayResources("no placeholder", jwks); err == nil {
		t.Fatal("render accepted a manifest without the placeholder")
	}
}

func publicKeyFromJWKS(t *testing.T, jwks string) *rsa.PublicKey {
	t.Helper()
	var doc struct {
		Keys []struct {
			Kty, Alg, Kid, N, E string
		} `json:"keys"`
	}
	if err := json.Unmarshal([]byte(jwks), &doc); err != nil {
		t.Fatal(err)
	}
	if len(doc.Keys) != 1 || doc.Keys[0].Kty != "RSA" || doc.Keys[0].Alg != "RS256" || doc.Keys[0].Kid != jwtKeyID {
		t.Fatalf("jwks = %s", jwks)
	}
	return &rsa.PublicKey{
		N: new(big.Int).SetBytes(decodeSegment(t, doc.Keys[0].N)),
		E: int(new(big.Int).SetBytes(decodeSegment(t, doc.Keys[0].E)).Int64()),
	}
}

func decodeSegment(t *testing.T, segment string) []byte {
	t.Helper()
	data, err := base64.RawURLEncoding.DecodeString(segment)
	if err != nil {
		t.Fatal(err)
	}
	return data
}
