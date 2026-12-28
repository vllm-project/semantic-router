package handlers

import (
	"bytes"
	"net/http"
	"net/url"
	"regexp"
	"strings"

	"gopkg.in/yaml.v3"
	sigsyaml "sigs.k8s.io/yaml"

	"github.com/vllm-project/semantic-router/dashboard/backend/auth"
	routerconfig "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

//nolint:gosec // G101: this is a fixed redaction marker, not a credential.
const redactedConfigSecret = "__VLLM_SR_REDACTED__"

// configEnvReference matches a value that is only an environment reference
// the Router expands: an uppercase ${NAME} or $NAME. Any other value, such as
// ${lowercase}, is a literal and is masked like one.
var configEnvReference = regexp.MustCompile(`^\$(?:\{[A-Z_][A-Z0-9_]*\}|[A-Z_][A-Z0-9_]*)$`)

func callerCanViewConfigSecrets(r *http.Request) bool {
	if r == nil {
		return false
	}
	ac, ok := auth.AuthFromContext(r)
	return ok && ac.Perms[auth.PermConfigSecretsRead]
}

func compactConfigKey(key string) string {
	return strings.NewReplacer("_", "", "-", "", " ", "").Replace(strings.ToLower(key))
}

func sensitiveConfigKey(key string) bool {
	key = compactConfigKey(key)
	if strings.HasSuffix(key, "env") || strings.HasSuffix(key, "file") || strings.HasSuffix(key, "envset") {
		return false
	}
	for _, suffix := range []string{"apikey", "apikeys", "accesskey", "accesskeys", "password", "clientsecret", "privatekey", "authorization", "credential", "secret", "token"} {
		if strings.HasSuffix(key, suffix) {
			return true
		}
	}
	return key == "extraheaders"
}

// Decode and re-encode before redaction so aliases, merge keys and comments
// cannot retain a second, unredacted copy of a credential.
func configSecretDocument(data []byte) (*yaml.Node, error) {
	var value any
	if err := yaml.Unmarshal(data, &value); err != nil {
		return nil, err
	}
	var node yaml.Node
	if err := node.Encode(value); err != nil {
		return nil, err
	}
	return &node, nil
}

func redactConfigYAML(data []byte) ([]byte, error) {
	doc, err := parseYAMLDocument(data)
	if err != nil {
		return nil, err
	}
	if containsAliasNode(doc) && !configSecretAliasesSafe(doc) {
		return nil, errConfigSecretReuse
	}
	node, err := configSecretDocument(data)
	if err != nil {
		return nil, err
	}
	if !redactConfigNode(node, false) {
		return data, nil
	}
	return yaml.Marshal(node)
}

func redactConfigNode(node *yaml.Node, sensitive bool) bool {
	return redactConfigNodeAt(node, sensitive, "")
}

func configSecretChild(key, path string) bool {
	if strings.TrimPrefix(path, ".global") == ".services.authz.delegated_credential" {
		// This is a policy container, not the requesting user's credential.
		// Continue examining its children so actual secret fields stay masked.
		return false
	}
	if compactConfigKey(key) != "headers" {
		return sensitiveConfigKey(key)
	}
	// These typed sections describe header names/policy, not values sent to
	// an upstream. Masking their enum fields would break an editor round trip.
	return !strings.HasSuffix(path, ".router.headers") && !strings.HasSuffix(path, ".identity.headers")
}

// Only the supported enum at typed upstream auth locations is public metadata.
// Other fields named credential, including invalid mode values, remain secrets.
func configSecretCredentialMode(node *yaml.Node, path string) bool {
	if node.Tag != "!!str" || node.Value != routerconfig.CredentialDelegated {
		return false
	}
	if path == ".providers.models.backend_refs.auth.credential" {
		return true
	}
	path = strings.TrimPrefix(path, ".global")
	return strings.HasPrefix(path, ".model_catalog.deployments.") && strings.HasSuffix(path, ".auth.credential")
}

func redactConfigNodeAt(node *yaml.Node, sensitive bool, path string) bool {
	changed := false
	switch node.Kind {
	case yaml.MappingNode:
		for i := 0; i+1 < len(node.Content); i += 2 {
			key := node.Content[i].Value
			if redactConfigNodeAt(node.Content[i+1], sensitive || configSecretChild(key, path+"."+key), path+"."+key) {
				changed = true
			}
		}
	case yaml.SequenceNode, yaml.DocumentNode:
		for _, child := range node.Content {
			if redactConfigNodeAt(child, sensitive, path) {
				changed = true
			}
		}
	case yaml.ScalarNode:
		if node.Tag == "!!null" || node.Value == "" || configEnvReference.MatchString(node.Value) {
			return false
		}
		if configSecretCredentialMode(node, path) {
			return false
		}
		if sensitive {
			node.SetString(redactedConfigSecret)
			return true
		}
		// URL userinfo and query strings may carry credentials regardless of
		// the surrounding field name. Preserve only the non-secret origin/path.
		parsed, err := url.Parse(node.Value)
		if err != nil && strings.Contains(node.Value, "://") {
			node.SetString(redactedConfigSecret)
			return true
		}
		if err == nil && parsed.Host != "" && (parsed.User != nil || parsed.RawQuery != "" || parsed.Fragment != "") {
			if parsed.User != nil {
				parsed.User = url.UserPassword(redactedConfigSecret, redactedConfigSecret)
			}
			if parsed.RawQuery != "" {
				parsed.RawQuery = redactedConfigSecret
			}
			if parsed.Fragment != "" {
				parsed.Fragment = redactedConfigSecret
				parsed.RawFragment = ""
			}
			node.SetString(parsed.String())
			return true
		}
	}
	return changed
}

func writeConfigViewPayloadJSON(w http.ResponseWriter, r *http.Request, data []byte) error {
	data, err := configViewPayloadJSON(data, !callerCanViewConfigSecrets(r))
	if err != nil {
		return err
	}
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "private, no-store")
	_, err = w.Write(data)
	return err
}

// configViewPayloadJSON is a YAML config view as JSON, its credentials
// redacted when redact is set.
func configViewPayloadJSON(data []byte, redact bool) ([]byte, error) {
	if redact {
		var err error
		if data, err = redactConfigYAML(data); err != nil {
			return nil, err
		}
	}
	return sigsyaml.YAMLToJSON(data)
}

func sameConfigNode(a, b *yaml.Node) bool {
	left, err := yaml.Marshal(a)
	if err != nil {
		return false
	}
	right, err := yaml.Marshal(b)
	return err == nil && bytes.Equal(left, right)
}

// Resolving aliases loses the shared identity between a secret and an innocent
// field. Identify that sharing first; ordinary aliases need no special masking.
func configSecretAliasesSafe(root *yaml.Node) bool {
	secrets := make(map[*yaml.Node]bool)
	aliases := make(map[*yaml.Node]bool)
	active := make(map[*yaml.Node]bool)
	// Bound expansion before decoding: aliases can form cycles or a large DAG.
	remaining := 100000
	var visit func(*yaml.Node, bool, string, int) bool
	visit = func(node *yaml.Node, sensitive bool, path string, depth int) bool {
		remaining--
		if node == nil || active[node] || remaining < 0 || depth > 128 {
			return false
		}
		active[node] = true
		defer delete(active, node)
		switch node.Kind {
		case yaml.AliasNode:
			aliases[node.Alias] = true
			return visit(node.Alias, sensitive, path, depth+1)
		case yaml.MappingNode:
			for i := 0; i+1 < len(node.Content); i += 2 {
				// Keys can also alias a secret or hide a sensitive field name.
				keyNode := node.Content[i]
				if !visit(keyNode, false, "", depth+1) {
					return false
				}
				for keyNode.Kind == yaml.AliasNode {
					keyNode = keyNode.Alias
				}
				key := keyNode.Value
				childPath := path + "." + key
				if !visit(node.Content[i+1], sensitive || configSecretChild(key, childPath), childPath, depth+1) {
					return false
				}
			}
		case yaml.ScalarNode:
			masked := *node
			if redactConfigNodeAt(&masked, sensitive, path) {
				secrets[node] = true
			}
		default:
			for _, child := range node.Content {
				if !visit(child, sensitive, path, depth+1) {
					return false
				}
			}
		}
		return true
	}
	if !visit(root, false, "", 0) {
		return false
	}
	// A later sensitive use may taint a target visited earlier as public data.
	// Inspect all targets only after every context has contributed its secrets.
	checked := make(map[*yaml.Node]bool)
	for target := range aliases {
		if configSecretAliasTouchesSecret(target, secrets, checked) {
			return false
		}
	}
	return true
}

func configSecretAliasTouchesSecret(node *yaml.Node, secrets, checked map[*yaml.Node]bool) bool {
	if node == nil || checked[node] {
		return false
	}
	if secrets[node] {
		return true
	}
	checked[node] = true
	if configSecretAliasTouchesSecret(node.Alias, secrets, checked) {
		return true
	}
	for _, child := range node.Content {
		if configSecretAliasTouchesSecret(child, secrets, checked) {
			return true
		}
	}
	return false
}
