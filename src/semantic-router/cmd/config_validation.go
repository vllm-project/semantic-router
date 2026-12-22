//go:build !windows

package main

import (
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"os"
	"slices"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/upstream"
)

// configValidationReport is what -validate-config prints: the verdict of the
// Router's own load-time validation of one file, and the warnings it would
// log, without starting anything. The CLI's `vllm-sr config validate` reads it.
type configValidationReport struct {
	Valid    bool                   `json:"valid"`
	Error    string                 `json:"error,omitempty"`
	Warnings []config.ConfigWarning `json:"warnings"`
	// Migrated is the file with its removed and renamed forms in the forms
	// that replace them (-migrate-config), whether or not the file itself
	// loads; Notes say what migrate rewrote (migration_change) and what an
	// operator must do (migration_action); MigrationError is why it could not
	// be written.
	Migrated       string                 `json:"migrated,omitempty"`
	Notes          []config.ConfigWarning `json:"notes,omitempty"`
	MigrationError string                 `json:"migration_error,omitempty"`
}

// validateConfigFile validates the file as the Router loads it, with
// environment references left unresolved, and returns the exit status: 0 when
// it would load, 1 when it wouldn't.
func validateConfigFile(path string, gateway config.GatewayMode, migrate bool, out io.Writer) int {
	report := configValidationReport{Warnings: []config.ConfigWarning{}}
	// The file may be a pipe (-config /dev/stdin): it is read once.
	data, err := os.ReadFile(path)
	if err == nil {
		err = validateConfigInto(&report, data, gateway)
	}
	if err != nil {
		report.Error = err.Error()
	}
	report.Valid = err == nil
	if migrate && data != nil {
		migrateConfigInto(&report, data)
	}
	encoded, encodeErr := json.Marshal(report)
	if encodeErr != nil {
		fmt.Fprintf(os.Stderr, "encode the validation report: %v\n", encodeErr)
		return 1
	}
	fmt.Fprintln(out, string(encoded))
	if !report.Valid {
		return 1
	}
	return 0
}

// migrateConfigInto writes the file's migration into the report.
func migrateConfigInto(report *configValidationReport, data []byte) {
	migrated, notes, err := config.MigrateConfig(data)
	if err != nil {
		report.MigrationError = err.Error()
		return
	}
	report.Migrated, report.Notes = string(migrated), notes
}

func validateConfigInto(report *configValidationReport, data []byte, gateway config.GatewayMode) error {
	mode, err := config.ParseGatewayMode(string(gateway))
	if err != nil {
		return err
	}
	cfg, err := config.ParseYAMLBytesWithoutEnvExpansion(data)
	if err != nil {
		return err
	}
	report.Warnings = append(report.Warnings, config.Warnings(cfg)...)
	if err := validateGatewayConfig(cfg, mode); err != nil {
		return err
	}
	if err := validateRecipeKeywordRules(cfg); err != nil {
		return err
	}
	// A standalone Router refuses to start when its upstream topology does
	// not compile; in ext_proc mode Envoy carries the traffic and the Router
	// only logs it. See upstreamPart.
	if mode == config.GatewayStandalone && cfg.RoutingEnabled() {
		if _, err := upstream.Compile(withoutEnvironmentReferences(cfg)); err != nil {
			return err
		}
	}
	return nil
}

// validateRecipeKeywordRules compiles every recipe's keyword rules with the
// same classifier constructor startup uses, so -validate-config refuses any
// rule that BuildRecipeClassifiers would reject.
func validateRecipeKeywordRules(cfg *config.RouterConfig) error {
	if len(cfg.Recipes) == 0 {
		if len(cfg.KeywordRules) == 0 {
			return nil
		}
		if _, err := classification.NewKeywordClassifier(cfg.KeywordRules); err != nil {
			return fmt.Errorf("recipes[%s]: %w", cfg.DefaultRecipe().Name, err)
		}
		return nil
	}
	for i := range cfg.Recipes {
		recipe := &cfg.Recipes[i]
		if len(recipe.Profile.Signals.KeywordRules) == 0 {
			continue
		}
		if _, err := classification.NewKeywordClassifier(recipe.Profile.Signals.KeywordRules); err != nil {
			return fmt.Errorf("recipes[%s]: %w", recipe.Name, err)
		}
	}
	return nil
}

// validateGatewayConfig refuses what the gateway mode cannot serve, the same
// way at start and for -validate-config.
func validateGatewayConfig(cfg *config.RouterConfig, mode config.GatewayMode) error {
	if mode == config.GatewayStandalone && len(cfg.Listeners) == 0 {
		return errStandaloneNeedsListener
	}
	return config.ValidateGatewayCapabilities(cfg, mode)
}

// withoutEnvironmentReferences is cfg for the upstream compiler, without the
// values validation keeps as written that the serving Router resolves first:
// a listener timeout and a backend base URL that hold an environment
// reference. The timeout takes the default and the base URL adds no path
// prefix; the endpoint itself, and every other value, is checked as written.
func withoutEnvironmentReferences(cfg *config.RouterConfig) *config.RouterConfig {
	deferred := *cfg
	deferred.Listeners = slices.Clone(cfg.Listeners)
	for i := range deferred.Listeners {
		if holdsEnvironmentReference(deferred.Listeners[i].Timeout) {
			deferred.Listeners[i].Timeout = ""
		}
	}
	deferred.ProviderProfiles = maps.Clone(cfg.ProviderProfiles)
	for name, profile := range deferred.ProviderProfiles {
		if holdsEnvironmentReference(profile.BaseURL) {
			profile.BaseURL = ""
			deferred.ProviderProfiles[name] = profile
		}
	}
	return &deferred
}

func holdsEnvironmentReference(value string) bool {
	return len(config.EnvironmentReferenceNames(value)) > 0
}
