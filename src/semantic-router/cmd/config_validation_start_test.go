//go:build !windows

package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

const startParityConfig = `version: v0.5
LISTENERS
providers:
  DEFAULTS
  models:
    - name: m
      backend_refs:
        - endpoint: 127.0.0.1:8000
recipes:
  - name: default
GLOBAL
`

// -validate-config refuses what the Router refuses when it starts with the
// same file in the same gateway mode, and nothing more.
func TestValidateConfigRefusesWhatStartRefuses(t *testing.T) {
	listener := "listeners:\n  - {name: http, address: 127.0.0.1, port: 8899}"
	for _, tc := range []struct {
		name, listeners, defaults, global string
		mode                              config.GatewayMode
		want                              string
	}{
		{name: "a known store", listeners: listener, defaults: "defaults: {model: m}", global: "global:\n  services:\n    router_replay: {store_backend: memory}", mode: config.GatewayStandalone},
		{
			name: "an unknown store", listeners: listener, defaults: "defaults: {model: m}", global: "global:\n  services:\n    router_replay: {store_backend: bogus}", mode: config.GatewayStandalone,
			want: `global.services.router_replay.store_backend "bogus" is not supported: use one of file, memory, redis, postgres, milvus, qdrant`,
		},
		{
			name: "standalone without a listener", defaults: "defaults: {model: m}", mode: config.GatewayStandalone,
			want: "standalone mode needs at least one listener in the configuration",
		},
		{name: "extproc without a listener", defaults: "defaults: {model: m}", mode: config.GatewayExtProc},
	} {
		t.Run(tc.name, func(t *testing.T) {
			document := strings.NewReplacer("LISTENERS", tc.listeners, "DEFAULTS", tc.defaults, "GLOBAL", tc.global).Replace(startParityConfig)
			path := filepath.Join(t.TempDir(), "config.yaml")
			if err := os.WriteFile(path, []byte(document), 0o600); err != nil {
				t.Fatal(err)
			}
			var out bytes.Buffer
			status := validateConfigFile(path, tc.mode, false, &out)
			var report configValidationReport
			if err := json.Unmarshal(out.Bytes(), &report); err != nil {
				t.Fatalf("stdout is not one JSON report: %q", out.String())
			}
			if tc.want == "" && (status != 0 || !report.Valid) {
				t.Fatalf("status %d, report %+v: the Router starts with this file", status, report)
			}
			if tc.want != "" && (status != 1 || report.Valid || !strings.Contains(report.Error, tc.want)) {
				t.Fatalf("status %d, report %+v: want the start's refusal %q", status, report, tc.want)
			}
		})
	}
}

func firstYAMLBlock(t *testing.T, path string) string {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	lines := strings.Split(string(data), "\n")
	for i := 0; i < len(lines); i++ {
		trimmed := strings.TrimLeft(lines[i], " ")
		if !strings.HasPrefix(trimmed, "```yaml") {
			continue
		}
		indent := len(lines[i]) - len(trimmed)
		var body []string
		for i++; i < len(lines); i++ {
			if strings.HasPrefix(strings.TrimLeft(lines[i], " "), "```") {
				return strings.Join(body, "\n") + "\n"
			}
			line := lines[i]
			if len(line) >= indent && strings.TrimSpace(line[:indent]) == "" {
				line = line[indent:]
			}
			body = append(body, line)
		}
		t.Fatalf("unterminated yaml code block in %s", path)
	}
	t.Fatalf("no yaml code block found in %s", path)
	return ""
}

// The first v0.5 YAML examples on the Simplified Chinese model configuration
// pages must include the same standalone listener as their English sources
// and pass standalone validation (#10953).
func TestValidateConfigTranslatedModelExamplesPassStandalone(t *testing.T) {
	for _, tc := range []struct {
		name      string
		enPath    string
		zhPath    string
		wantModel string
	}{
		{
			name:      "zh-Hans model-configuration local-chat",
			enPath:    filepath.Join("..", "..", "..", "website", "docs", "installation", "model-configuration.md"),
			zhPath:    filepath.Join("..", "..", "..", "website", "i18n", "zh-Hans", "docusaurus-plugin-content-docs", "current", "installation", "model-configuration.md"),
			wantModel: "local-chat",
		},
		{
			name:      "zh-Hans custom-models private-chat",
			enPath:    filepath.Join("..", "..", "..", "website", "docs", "installation", "custom-models.md"),
			zhPath:    filepath.Join("..", "..", "..", "website", "i18n", "zh-Hans", "docusaurus-plugin-content-docs", "current", "installation", "custom-models.md"),
			wantModel: "private-chat",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			enExample := firstYAMLBlock(t, tc.enPath)
			zhExample := firstYAMLBlock(t, tc.zhPath)
			if !strings.Contains(zhExample, tc.wantModel) {
				t.Fatalf("first YAML block in %s does not define %q:\n%s", tc.zhPath, tc.wantModel, zhExample)
			}

			path := filepath.Join(t.TempDir(), "config.yaml")
			if err := os.WriteFile(path, []byte(zhExample), 0o600); err != nil {
				t.Fatal(err)
			}
			var out bytes.Buffer
			status := validateConfigFile(path, config.GatewayStandalone, false, &out)
			var report configValidationReport
			if err := json.Unmarshal(out.Bytes(), &report); err != nil {
				t.Fatalf("stdout is not one JSON report: %q", out.String())
			}
			if status != 0 || !report.Valid || report.Error != "" {
				t.Fatalf("status %d, report %+v: translated example must pass standalone validation", status, report)
			}
			if zhExample != enExample {
				t.Fatalf("first YAML block in %s drifted from %s:\n--- zh-Hans ---\n%s\n--- en ---\n%s", tc.zhPath, tc.enPath, zhExample, enExample)
			}
		})
	}
}
