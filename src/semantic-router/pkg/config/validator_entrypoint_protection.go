package config

import (
	"fmt"
	"slices"
	"strings"
)

// validateEntrypointProtectionContracts checks each entrypoint's protection
// override as global protection identity is checked: no empty header, and
// none the release header would share.
func validateEntrypointProtectionContracts(cfg *RouterConfig) error {
	for index, entrypoint := range cfg.Entrypoints {
		if entrypoint.Protection == nil {
			continue
		}
		path := fmt.Sprintf("entrypoints[%d].protection", index)
		if entrypoint.API == SystemOneAPI {
			return fmt.Errorf("%s: a systemone entrypoint keeps no protection state", path)
		}
		identity := entrypoint.Protection.Identity
		if identity == nil {
			continue
		}
		for _, header := range []struct {
			key   string
			value *string
		}{
			{"session", identity.Headers.Session},
			{"conversation", identity.Headers.Conversation},
			{"agent", identity.Headers.Agent},
		} {
			if header.value != nil && strings.TrimSpace(*header.value) == "" {
				return fmt.Errorf("%s.identity.headers.%s cannot be empty", path, header.key)
			}
		}
		protection := cfg.ProtectionFor(&entrypoint)
		release := protection.Release.EffectiveHeader()
		for _, key := range []string{"session", "conversation", "agent"} {
			names := protection.IdentityHeaderNames(key)
			if key == "session" && protection.HeaderName(key) == "" {
				names = append(slices.Clone(cfg.Headers.SessionIDHeaderNames()), names...)
			}
			for _, name := range names {
				if strings.EqualFold(release, name) {
					return fmt.Errorf("global.router.learning.protection.release.header %q must differ from identity header %s of %s.identity", release, key, path)
				}
			}
		}
	}
	return nil
}

// checkRawEntrypointProtection refuses an entrypoint protection identity
// written without a value, which would otherwise read as unset and inherit
// the global identity: identity: {} reads the harnesses' own headers. It also
// refuses body and synthesize there, which only the global identity sets.
func checkRawEntrypointProtection(raw map[string]interface{}) error {
	entrypoints, _ := raw["entrypoints"].([]interface{})
	for index, item := range entrypoints {
		protection, present := nestedStringMap(item)["protection"]
		if !present {
			continue
		}
		identity, present := nestedStringMap(protection)["identity"]
		if present && identity == nil {
			return fmt.Errorf("entrypoints[%d].protection.identity has no value: omit it to inherit global identity, or write identity: {} to read the harnesses' own headers", index)
		}
		for _, key := range []string{"body", "synthesize"} {
			if _, set := nestedStringMap(identity)[key]; set {
				return fmt.Errorf("entrypoints[%d].protection.identity.%s: an entrypoint's identity names headers only; set %s under global.router.learning.protection.identity", index, key, key)
			}
		}
	}
	return nil
}
