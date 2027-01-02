package config

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestSessionTokenBudgetConfig(t *testing.T) {
	for budget, wantErr := range map[string]string{
		"{limit: 1000}":                         "",
		"{limit: 1000, on_exhausted: refuse}":   "",
		"{on_exhausted: refuse}":                "recipes[agent].session_token_budget.limit must be greater than 0",
		"{limit: -1}":                           "recipes[agent].session_token_budget.limit must be greater than 0",
		"{limit: 1000, on_exhausted: compress}": `recipes[agent].session_token_budget.on_exhausted must be "refuse", got "compress"`,
	} {
		t.Run(budget, func(t *testing.T) {
			document := strings.Replace(hostedToolExecutorsDocument, "  - name: agent\n", "  - name: agent\n    session_token_budget: "+budget+"\n", 1)
			cfg, err := ParseYAMLBytes([]byte(document))
			if wantErr != "" {
				require.ErrorContains(t, err, wantErr)
				return
			}
			require.NoError(t, err)
			agent, _ := cfg.RecipeByName("agent")
			plain, _ := cfg.RecipeByName("plain")
			require.Equal(t, int64(1000), agent.Profile.SessionTokenBudget.Limit)
			require.Nil(t, plain.Profile.SessionTokenBudget, "a recipe without the block has no limit")
			require.Equal(t, agent.Profile.SessionTokenBudget, CanonicalConfigFromRouterConfig(cfg).Recipes[0].SessionTokenBudget)
		})
	}
}
