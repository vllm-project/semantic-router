package config

import (
	"strings"
	"testing"

	"gopkg.in/yaml.v2"
)

// entrypointProtectionConfig puts Claude Code's identity headers in global
// protection, and claudeCode and codex under each harness's entrypoint.
func entrypointProtectionConfig(claudeCode, codex string) []byte {
	return []byte(strings.Replace(string(entrypointLossyTranslationConfig(claudeCode, codex)), "global:\n  router:\n", `global:
  router:
    learning:
      protection:
        identity:
          headers:
            session: x-claude-code-session-id
            agent: x-claude-code-agent-id
`, 1))
}

func identityHeaders(cfg RouterLearningProtectionConfig) [3]string {
	return [3]string{cfg.HeaderName("session"), cfg.IdentityHeaderNames("agent")[0], cfg.HeaderName("conversation")}
}

// An entrypoint without protection inherits global identity, identity: {}
// reads the harnesses' own headers, and a block replaces the global identity
// headers as a whole; each survives the canonical round trip.
func TestEntrypointProtectionIdentityReachesRuntimeAndExport(t *testing.T) {
	cfg, err := ParseYAMLBytes(entrypointProtectionConfig(
		"    protection:\n      identity: {}",
		"    protection:\n      identity:\n        headers: {session: x-gw-session, agent: x-gw-agent}",
	))
	if err != nil {
		t.Fatalf("ParseYAMLBytes() error = %v", err)
	}
	inherit, err := ParseYAMLBytes(entrypointProtectionConfig("", ""))
	if err != nil {
		t.Fatalf("ParseYAMLBytes() error = %v", err)
	}
	want := map[string][3]string{
		"vllm-sr/claude-code": {"", "x-claude-code-agent-id", "x-conversation-id"},
		"vllm-sr/codex":       {"x-gw-session", "x-gw-agent", "x-conversation-id"},
		"cheap":               {"x-claude-code-session-id", "x-claude-code-agent-id", "x-conversation-id"},
	}
	check := func(stage string, cfg *RouterConfig, want map[string][3]string) {
		t.Helper()
		for model, headers := range want {
			var protection RouterLearningProtectionConfig
			if entrypoint, ok := cfg.ResolveEntrypoint(ChatAPI, model); ok {
				protection = cfg.ProtectionFor(&entrypoint)
			} else {
				protection = cfg.ProtectionFor(nil)
			}
			if got := identityHeaders(protection); got != headers {
				t.Fatalf("%s: identity headers for %s = %v, want %v", stage, model, got, headers)
			}
		}
	}
	check("parsed", cfg, want)
	encoded, err := yaml.Marshal(CanonicalConfigFromRouterConfig(cfg))
	if err != nil {
		t.Fatal(err)
	}
	roundTrip, err := ParseYAMLBytes(encoded)
	if err != nil {
		t.Fatalf("round trip: %v\n%s", err, encoded)
	}
	check("round trip", roundTrip, want)

	global := want["cheap"]
	check("unset", inherit, map[string][3]string{"vllm-sr/claude-code": global, "vllm-sr/codex": global})
}

func TestEntrypointProtectionIdentityIsChecked(t *testing.T) {
	for name, tc := range map[string]struct {
		codex string
		want  string
	}{
		"no value": {
			"    protection:\n      identity:",
			"entrypoints[1].protection.identity has no value",
		},
		"empty header": {
			"    protection:\n      identity:\n        headers: {agent: \" \"}",
			"entrypoints[1].protection.identity.headers.agent cannot be empty",
		},
		"release header": {
			"    protection:\n      identity:\n        headers: {session: x-vsr-protection-release}",
			`release.header "x-vsr-protection-release" must differ from identity header session of entrypoints[1].protection.identity`,
		},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := ParseYAMLBytes(entrypointProtectionConfig("", tc.codex))
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("ParseYAMLBytes() error = %v, want %q", err, tc.want)
			}
		})
	}
}

// With no session header of its own, an entrypoint reads the session ids the
// request pins, which global identity may not: a release header that global
// identity allows is refused for that entrypoint.
func TestEntrypointProtectionIdentityChecksPinnedSessionHeaders(t *testing.T) {
	raw := strings.Replace(string(entrypointProtectionConfig("", "    protection:\n      identity: {}")),
		"            agent: x-claude-code-agent-id\n",
		"            agent: x-claude-code-agent-id\n        release:\n          header: x-session-id\n", 1)
	_, err := ParseYAMLBytes([]byte(raw))
	if err == nil || !strings.Contains(err.Error(), `release.header "x-session-id" must differ from identity header session of entrypoints[1].protection.identity`) {
		t.Fatalf("ParseYAMLBytes() error = %v, want the pinned session header refused for entrypoints[1]", err)
	}
	if _, err := ParseYAMLBytes([]byte(strings.Replace(raw, "    protection:\n      identity: {}\n", "", 1))); err != nil {
		t.Fatalf("global identity alone: %v", err)
	}
}

// An entrypoint's identity replaces only the identity headers: global body
// and synthesize hold for its requests, and writing either under an
// entrypoint is refused.
func TestEntrypointProtectionIdentityKeepsGlobalBodyAndSynthesize(t *testing.T) {
	withGlobal := func(claudeCode, codex string) []byte {
		return []byte(strings.Replace(string(entrypointProtectionConfig(claudeCode, codex)),
			"            agent: x-claude-code-agent-id\n",
			"            agent: x-claude-code-agent-id\n          body: ignore\n          synthesize: conversation_start\n", 1))
	}
	cfg, err := ParseYAMLBytes(withGlobal(
		"    protection:\n      identity: {}",
		"    protection:\n      identity:\n        headers: {session: x-gw-session}",
	))
	if err != nil {
		t.Fatalf("ParseYAMLBytes() error = %v", err)
	}
	for _, model := range []string{"vllm-sr/claude-code", "vllm-sr/codex"} {
		entrypoint, ok := cfg.ResolveEntrypoint(ChatAPI, model)
		if !ok {
			t.Fatalf("no entrypoint %s", model)
		}
		identity := cfg.ProtectionFor(&entrypoint).Identity
		if !identity.IgnoresBody() || identity.Synthesize != RouterLearningIdentitySynthesizeConversationStart {
			t.Fatalf("%s: body %q, synthesize %q, want the global ignore and conversation_start", model, identity.Body, identity.Synthesize)
		}
	}
	for _, key := range []string{"body: ignore", "synthesize: conversation_start"} {
		field := strings.SplitN(key, ":", 2)[0]
		_, err := ParseYAMLBytes(withGlobal("", "    protection:\n      identity: {"+key+"}"))
		want := "entrypoints[1].protection.identity." + field + ": an entrypoint's identity names headers only"
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Fatalf("%s: ParseYAMLBytes() error = %v, want %q", key, err, want)
		}
	}
}
