package dsl

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// ROUTING names the session_namespace of the default recipe and of a named
// one, and a recipe keeps its own through the DSL and back.
func TestSessionNamespaceRoundTrip(t *testing.T) {
	cfg, errs := Compile(`ROUTING {session_namespace: "assistant"}
RECIPE coding-v8 {
 ROUTING {session_namespace: "coding"}
}
RECIPE plain {
 ROUTING {strategy: priority}
}
ENTRYPOINT {model_names: ["coding"] recipe: coding-v8}
`)
	require.Empty(t, errs)
	namespaces := func(recipes []config.RoutingRecipe) map[config.RecipeName]config.RecipeName {
		found := map[config.RecipeName]config.RecipeName{}
		for _, recipe := range recipes {
			found[recipe.Name] = recipe.Profile.SessionNamespace
		}
		return found
	}
	want := map[config.RecipeName]config.RecipeName{"default": "assistant", "coding-v8": "coding", "plain": ""}
	require.Equal(t, want, namespaces(cfg.Recipes))

	text, err := DecompileConfig(cfg)
	require.NoError(t, err)
	again, errs := Compile(text)
	require.Empty(t, errs, text)
	require.Equal(t, want, namespaces(again.Recipes), text)

	document, err := EmitRoutingYAMLFromConfig(cfg)
	require.NoError(t, err)
	parsed, err := config.ParseYAMLBytes(append([]byte("version: v0.5\n"), document...))
	require.NoError(t, err)
	require.Equal(t, want, namespaces(parsed.Recipes), string(document))
	require.Equal(t, "assistant", ProgramToJSON(DecompileRoutingToAST(parsed)).SessionNamespace)

	merged, err := MergeRoutingIntoBase(cfg, []byte("version: v0.5\nrecipes: [{name: default, session_namespace: before}]\n"))
	require.NoError(t, err)
	deployed, err := config.ParseYAMLBytes(merged)
	require.NoError(t, err)
	require.Equal(t, want, namespaces(deployed.Recipes), "the DSL owns the field")
}

// A top level that names its sessions is a recipe of its own, beside one that
// serves the default entrypoint.
func TestSessionNamespaceMakesTheTopLevelARecipe(t *testing.T) {
	cfg, errs := Compile(`ROUTING {session_namespace: "assistant"}
RECIPE coding {}
ENTRYPOINT {model_names: ["vllm-sr/auto"] recipe: coding default: true}
`)
	require.Empty(t, errs)
	require.Len(t, cfg.Recipes, 2)
	require.Equal(t, config.RecipeName("assistant"), cfg.Recipes[0].SessionScope())
	require.Equal(t, config.RecipeName("coding"), cfg.Recipes[1].SessionScope())
}

// The editor still shows the namespace of a program with a broken block.
func TestSessionNamespaceSurvivesABrokenBlock(t *testing.T) {
	prog, errs := Parse("ROUTING {session_namespace: \"coding\"}\nROUTE broken {PRIORITY}\n")
	require.NotEmpty(t, errs)
	require.NotNil(t, prog)
	require.Equal(t, "coding", prog.SessionNamespace)
}
