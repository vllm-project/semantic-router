package config

import "fmt"

// ResponseAPIEncryptionConfig seals stored Responses and conversations before
// they reach Redis. Each field names an environment variable holding a 32-byte
// key, base64 or hex; the key itself never appears in the configuration.
type ResponseAPIEncryptionConfig struct {
	// KeyEnv seals every record the store writes and opens what it reads.
	KeyEnv string `yaml:"key_env" json:"key_env"`
	// PreviousKeyEnv still opens records sealed before a rotation.
	PreviousKeyEnv string `yaml:"previous_key_env,omitempty" json:"previous_key_env,omitempty"`
}

// Configured reports whether stored records are sealed.
func (c *ResponseAPIEncryptionConfig) Configured() bool {
	return c != nil && c.KeyEnv != ""
}

func validateResponseAPIEncryption(cfg *RouterConfig) error {
	e := cfg.ResponseAPI.Encryption
	if e == nil {
		return nil
	}
	const at = "global.services.response_api.encryption"
	if e.KeyEnv == "" {
		return fmt.Errorf("%s.key_env is required", at)
	}
	for field, name := range map[string]string{"key_env": e.KeyEnv, "previous_key_env": e.PreviousKeyEnv} {
		if name != "" && !guardVerdictEnvName.MatchString(name) {
			return fmt.Errorf("%s.%s must be an environment variable name matching [A-Z_][A-Z0-9_]*", at, field)
		}
	}
	if e.PreviousKeyEnv == e.KeyEnv {
		return fmt.Errorf("%s.previous_key_env must name another variable than key_env", at)
	}
	if cfg.ResponseAPI.Enabled && cfg.ResponseAPI.withDefaultStoreBackend().StoreBackend != "redis" {
		return fmt.Errorf("%s applies to store_backend redis; the memory store never leaves the process", at)
	}
	return nil
}

// checkRawResponseAPIEncryptionEnvNames checks the key variable names before
// interpolation could replace a mistaken ${SECRET} with the key itself.
func checkRawResponseAPIEncryptionEnvNames(raw map[string]interface{}) error {
	encryption := nestedStringMap(nestedStringMap(nestedStringMap(nestedStringMap(raw["global"])["services"])["response_api"])["encryption"])
	for _, field := range []string{"key_env", "previous_key_env"} {
		value, present := encryption[field]
		if !present || value == nil {
			continue
		}
		name, ok := value.(string)
		if !ok || (name != "" && !guardVerdictEnvName.MatchString(name)) {
			return fmt.Errorf("global.services.response_api.encryption.%s must be an environment variable name without interpolation or whitespace", field)
		}
	}
	return nil
}
