package config

import (
	"testing"

	"github.com/stretchr/testify/require"
	"gopkg.in/yaml.v2"
)

const sessionNamespaceConfig = `version: v0.5
recipes:
  - name: default
  - name: coding-v7
  - name: coding-v8
    session_namespace: coding-v7
  - name: coding-v9
    session_namespace: coding-v7
entrypoints:
  - {model_names: [vllm-sr/auto], recipe: default, default: true}
  - {model_names: [coding], recipe: coding-v9}
`

// Recipes with one session_namespace keep their sessions under it, and a
// recipe without one under its own name, which others can give.
func TestSessionNamespaceIsWhereARecipeKeepsItsSessions(t *testing.T) {
	cfg, err := ParseYAMLBytes([]byte(sessionNamespaceConfig))
	require.NoError(t, err)
	scopes := func(cfg *RouterConfig) map[RecipeName]RecipeName {
		found := map[RecipeName]RecipeName{}
		for index := range cfg.Recipes {
			found[cfg.Recipes[index].Name] = cfg.Recipes[index].SessionScope()
		}
		return found
	}
	want := map[RecipeName]RecipeName{"default": "default", "coding-v7": "coding-v7", "coding-v8": "coding-v7", "coding-v9": "coding-v7"}
	require.Equal(t, want, scopes(cfg))
	require.Empty(t, (*RoutingRecipe)(nil).SessionScope())
	assembled := &RouterConfig{IntelligentRouting: IntelligentRouting{SessionNamespace: "coding"}}
	require.Equal(t, RecipeName("coding"), assembled.DefaultRecipe().SessionScope())

	encoded, err := yaml.Marshal(CanonicalConfigFromRouterConfig(cfg))
	require.NoError(t, err)
	exported, err := ParseYAMLBytes(encoded)
	require.NoError(t, err)
	require.Equal(t, want, scopes(exported))
}

func TestSessionNamespaceIsWrittenWithoutSpaceAround(t *testing.T) {
	_, err := ParseYAMLBytes([]byte("version: v0.5\nrecipes: [{name: coding, session_namespace: \" coding\"}]\n"))
	require.ErrorContains(t, err, "recipes[coding].session_namespace must not contain surrounding whitespace")
}
