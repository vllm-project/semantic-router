package config

import (
	"regexp"
	"strings"
)

// RedactedValue replaces plaintext secret fields in redacted configuration views and diffs.
const RedactedValue = "[REDACTED]"

// sensitiveAssignmentPattern matches YAML/JSON-style secret assignments that
// sometimes appear inside parse or validation error strings.
var sensitiveAssignmentPattern = regexp.MustCompile(
	`(?i)((?:["']?(?:api[_-]?key|x[_-]?api[_-]?key|access[_-]?(?:key|token)|auth[_-]?(?:password|token)|refresh[_-]?token|client[_-]?secret|private[_-]?key|proxy[_-]?authorization|authorization|password|credential|secret|token)["']?)\s*[:=]\s*)(?:"[^"]*"|'[^']*'|(?:Bearer|Basic)\s+[^\s,}\]]+|[^\s,}\]]+)`,
)

// ScrubSecretsInMessage removes plaintext credential assignments from error or
// diagnostic strings so validation and management responses cannot leak secrets.
func ScrubSecretsInMessage(message string) string {
	if message == "" {
		return message
	}
	return sensitiveAssignmentPattern.ReplaceAllString(message, "${1}"+RedactedValue)
}

// RedactSensitiveValue recursively redacts known secret fields while preserving
// pure $NAME / ${NAME} environment references and *_env variable names.
func RedactSensitiveValue(value interface{}) interface{} {
	switch typed := value.(type) {
	case map[string]interface{}:
		out := make(map[string]interface{}, len(typed))
		for key, nested := range typed {
			if IsSensitiveConfigKey(key) {
				if IsPureEnvironmentReference(nested) {
					out[key] = nested
				} else {
					out[key] = RedactedValue
				}
				continue
			}
			out[key] = RedactSensitiveValue(nested)
		}
		return out
	case []interface{}:
		out := make([]interface{}, len(typed))
		for i, nested := range typed {
			out[i] = RedactSensitiveValue(nested)
		}
		return out
	default:
		return value
	}
}

// IsPureEnvironmentReference reports a value that is exactly one $NAME or
// ${NAME} the loader reads from the environment.
func IsPureEnvironmentReference(value interface{}) bool {
	text, ok := value.(string)
	if !ok {
		return false
	}
	text = strings.TrimSpace(text)
	names := EnvironmentReferenceNames(text)
	return len(names) == 1 && (text == "$"+names[0] || text == "${"+names[0]+"}")
}

// IsSensitiveConfigKey reports whether a configuration key carries secret material.
func IsSensitiveConfigKey(key string) bool {
	normalized := strings.ToLower(strings.TrimSpace(key))
	compact := strings.NewReplacer("_", "", "-", "", " ", "").Replace(normalized)
	// Env var names (api_key_env) and presence flags stay visible.
	if strings.HasSuffix(compact, "env") || strings.HasSuffix(compact, "envset") {
		return false
	}
	if isSensitiveConfigName(compact) {
		return true
	}
	for _, suffix := range []string{
		"apikey",
		"accesskey",
		"password",
		"clientsecret",
		"privatekey",
		"authorization",
		"credential",
		"token",
	} {
		if strings.HasSuffix(compact, suffix) {
			return true
		}
	}
	// A plural names the same secret only when its singular is one of the names
	// above: listeners[].api_keys, tokens, credentials. It is not a suffix rule,
	// which would read a count such as max_tokens as a token.
	if strings.HasSuffix(compact, "s") && isSensitiveConfigName(strings.TrimSuffix(compact, "s")) {
		return true
	}
	return false
}

func isSensitiveConfigName(compact string) bool {
	switch compact {
	case "apikey", "xapikey", "accesskey", "password", "authpassword",
		"clientsecret", "privatekey", "authorization", "proxyauthorization",
		"credential", "secret", "token":
		return true
	}
	return false
}
