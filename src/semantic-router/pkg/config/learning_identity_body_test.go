package config

import "testing"

func TestIdentityBodyAcceptsTrustOrIgnore(t *testing.T) {
	for value, valid := range map[string]bool{"": true, "trust": true, "ignore": true, "off": false, "Ignore": false} {
		cfg := RouterLearningProtectionConfig{Identity: RouterLearningIdentityConfig{Body: value}}
		if err := validateRouterLearningProtectionConfig(cfg, nil, nil); (err == nil) != valid {
			t.Fatalf("identity.body %q: err = %v, want valid %v", value, err, valid)
		}
	}
}

func TestIdentitySynthesizeAcceptsConversationStart(t *testing.T) {
	for value, valid := range map[string]bool{"": true, "conversation_start": true, "message_hash": false} {
		cfg := RouterLearningProtectionConfig{Identity: RouterLearningIdentityConfig{Synthesize: value}}
		if err := validateRouterLearningProtectionConfig(cfg, nil, nil); (err == nil) != valid {
			t.Fatalf("identity.synthesize %q: err = %v, want valid %v", value, err, valid)
		}
	}
}
