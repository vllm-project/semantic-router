package config

import (
	"strings"
	"testing"

	"gopkg.in/yaml.v2"
)

const tagTestBody = `
providers:
  models:
    - name: cheap
      backend_refs: [{name: local, endpoint: 127.0.0.1:8000}]
recipes:
  - name: default
    decisions:
      - name: fallback
        modelRefs: [{model: cheap}]
`

// tag names the config for operators; it loads and survives the
// canonical export.
func TestConfigTagLoadsAndRoundTrips(t *testing.T) {
	cfg, err := ParseYAMLBytes([]byte("version: v0.5\ntag: cfg-7\n" + tagTestBody))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Tag != "cfg-7" {
		t.Fatalf("tag = %q", cfg.Tag)
	}
	encoded, err := yaml.Marshal(CanonicalConfigFromRouterConfig(cfg))
	if err != nil {
		t.Fatal(err)
	}
	again, err := ParseYAMLBytes(encoded)
	if err != nil {
		t.Fatal(err)
	}
	if again.Tag != cfg.Tag {
		t.Fatalf("tag after export = %q", again.Tag)
	}
}

func TestConfigWithoutTagExportsNone(t *testing.T) {
	cfg, err := ParseYAMLBytes([]byte("version: v0.5\n" + tagTestBody))
	if err != nil {
		t.Fatal(err)
	}
	encoded, err := yaml.Marshal(CanonicalConfigFromRouterConfig(cfg))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Tag != "" || strings.Contains(string(encoded), "\ntag:") {
		t.Fatalf("tag = %q, export:\n%s", cfg.Tag, encoded)
	}
}

func TestConfigTagRejectsUnsafeValues(t *testing.T) {
	for name, tag := range map[string]string{
		"too long":      strings.Repeat("a", MaxConfigTagLength+1),
		"control chars": `"cfg-1\nx-injected: 1"`,
	} {
		t.Run(name, func(t *testing.T) {
			if _, err := ParseYAMLBytes([]byte("version: v0.5\ntag: " + tag + "\n" + tagTestBody)); err == nil {
				t.Fatal("accepted")
			}
		})
	}
}
