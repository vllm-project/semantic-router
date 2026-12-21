package config

import (
	"fmt"
	"slices"
	"strings"
)

// validateConfigSourceContract refuses a config_source the Router does not
// know. Only ConfigSourceKubernetes starts the CRD controller and defers the
// routing checks, so any other spelling would run as a file configuration.
func validateConfigSourceContract(cfg *RouterConfig) error {
	source := string(cfg.ConfigSource)
	if source == "" || slices.Contains(SupportedConfigSources(), source) {
		return nil
	}
	// A load that keeps environment references as written leaves the value
	// to the Router's own load, which resolves the reference first.
	if cfg.SkipExternalAssetValidation && len(EnvironmentReferenceNames(source)) > 0 {
		return nil
	}
	return fmt.Errorf("global.router.config_source: %q is not supported, use one of: %s",
		source, strings.Join(SupportedConfigSources(), ", "))
}
