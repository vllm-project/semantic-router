package dsl

import (
	"fmt"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// DecompileConfig emits the shared model catalog with the recipe named
// default as the top-level program, followed by request-facing entrypoints
// and every other recipe as a RECIPE program.
func DecompileConfig(cfg *config.RouterConfig) (string, error) {
	return decompileConfig(cfg, nil)
}

// decompileConfig is DecompileConfig with the TEST blocks of named recipes.
// A config has no TEST blocks, so Format hands over the ones its source
// declared, by recipe name; each list is written inside its own recipe.
func decompileConfig(cfg *config.RouterConfig, recipeTests map[string][]*TestBlockDecl) (string, error) {
	if cfg == nil {
		return "", fmt.Errorf("cannot decompile a nil config")
	}
	base, err := DecompileRouting(topLevelView(cfg))
	if err != nil {
		return "", err
	}

	var sb strings.Builder
	sb.WriteString(base)
	if len(cfg.Entrypoints) > 0 {
		writeEntrypoints(&sb, cfg.Entrypoints)
	}
	written := make(map[string]bool, len(cfg.Recipes))
	for i := range cfg.Recipes {
		recipe := &cfg.Recipes[i]
		if recipe.Name == config.DefaultRecipeName {
			continue
		}
		body, bodyErr := decompileRecipeBody(cfg, recipe)
		if bodyErr != nil {
			return "", bodyErr
		}
		name := string(recipe.Name)
		writeRecipe(&sb, recipe, appendFormattedTestBlocks(body, recipeTests[name]))
		written[name] = true
	}
	for _, name := range sortedKeys(recipeTests) {
		if !written[name] {
			return "", fmt.Errorf("recipe %q has TEST blocks but the config has no such recipe to write them in", name)
		}
	}
	return canonicalDSLOutput(sb.String()), nil
}

// topLevelView is the routing view the top-level program describes: the
// recipe named default, or an empty one when every recipe has its own name.
func topLevelView(cfg *config.RouterConfig) *config.RouterConfig {
	if len(cfg.Recipes) == 0 {
		return cfg
	}
	if recipe, ok := cfg.RecipeByName(config.DefaultRecipeName); ok {
		return cfg.ConfigForRecipe(recipe)
	}
	return cfg.ConfigForRecipe(&config.RoutingRecipe{Name: config.DefaultRecipeName})
}

func canonicalDSLOutput(input string) string {
	return strings.TrimRight(input, "\n") + "\n"
}

func writeEntrypoints(sb *strings.Builder, entrypoints []config.EntrypointMapping) {
	sb.WriteString("# =============================================================================\n")
	sb.WriteString("# ENTRYPOINTS\n")
	sb.WriteString("# =============================================================================\n\n")
	for _, entrypoint := range entrypoints {
		sb.WriteString("ENTRYPOINT {\n")
		if entrypoint.API != "" {
			fmt.Fprintf(sb, "  api: %q\n", entrypoint.API)
		}
		fmt.Fprintf(sb, "  model_names: %s\n", formatStringArray(entrypoint.ModelNames))
		if len(entrypoint.Targets) > 0 {
			sb.WriteString("  targets: [\n")
			for i, target := range entrypoint.Targets {
				comma := ","
				if i == len(entrypoint.Targets)-1 {
					comma = ""
				}
				fmt.Fprintf(sb, "    { recipe: %q, weight: %d }%s\n", target.Recipe, target.Weight, comma)
			}
			sb.WriteString("  ]\n")
		} else {
			fmt.Fprintf(sb, "  recipe: %q\n", entrypoint.Recipe)
		}
		if auth := entrypoint.ClientAuth; auth != nil {
			fmt.Fprintf(sb, "  client_auth: { type: %q, api_key_envs: %s }\n", auth.Type, formatStringArray(auth.APIKeyEnvs))
		}
		if entrypoint.ReviewModel != "" {
			fmt.Fprintf(sb, "  review_model: %q\n", entrypoint.ReviewModel)
		}
		if entrypoint.MemoryModel != "" {
			fmt.Fprintf(sb, "  memory_model: %q\n", entrypoint.MemoryModel)
		}
		if entrypoint.AllowLossyTranslation != nil {
			fmt.Fprintf(sb, "  allow_lossy_translation: %s\n", formatStringArray(*entrypoint.AllowLossyTranslation))
		}
		if entrypoint.ReasoningEffortPolicy != "" {
			fmt.Fprintf(sb, "  reasoning_effort_policy: %q\n", entrypoint.ReasoningEffortPolicy)
		}
		if entrypoint.Protection != nil {
			fmt.Fprintf(sb, "  protection: %s\n", formatPluginConfigValue(entrypointProtectionValue(entrypoint.Protection)))
		}
		if entrypoint.Default {
			sb.WriteString("  default: true\n")
		}
		sb.WriteString("}\n\n")
	}
}

func writeRecipe(sb *strings.Builder, recipe *config.RoutingRecipe, body string) {
	sb.WriteString("# =============================================================================\n")
	fmt.Fprintf(sb, "# RECIPE %s\n", recipe.Name)
	sb.WriteString("# =============================================================================\n\n")
	fmt.Fprintf(sb, "RECIPE %s", quoteName(string(recipe.Name)))
	if recipe.Description != "" {
		fmt.Fprintf(sb, " (description = %q)", recipe.Description)
	}
	sb.WriteString(" {\n")
	sb.WriteString(indentDSL(body, "  "))
	sb.WriteString("}\n\n")
}

func decompileRecipeBody(cfg *config.RouterConfig, recipe *config.RoutingRecipe) (string, error) {
	scoped := cfg.ConfigForRecipe(recipe)
	if scoped == nil {
		return "", fmt.Errorf("cannot construct routing view for recipe %q", recipe.Name)
	}
	d := &decompiler{cfg: scoped, pluginTemplates: make(map[string]*pluginTemplate)}
	d.extractPluginTemplates()
	d.decompileRoutingStrategy()
	d.writeSection("SIGNALS")
	d.decompileSignals()
	if len(d.pluginTemplates) > 0 {
		d.writeSection("PLUGINS")
		d.decompilePluginTemplates()
	}
	d.writeSection("ROUTES")
	d.decompileDecisions()
	return d.sb.String(), nil
}

func indentDSL(input, prefix string) string {
	if input == "" {
		return ""
	}
	lines := strings.Split(input, "\n")
	var sb strings.Builder
	for i, line := range lines {
		if i == len(lines)-1 && line == "" {
			continue
		}
		if line != "" {
			sb.WriteString(prefix)
		}
		sb.WriteString(line)
		sb.WriteByte('\n')
	}
	return sb.String()
}

func appendConfigScopesToAST(prog *Program, cfg *config.RouterConfig) {
	if prog == nil || cfg == nil {
		return
	}
	for _, entrypoint := range cfg.Entrypoints {
		var targets []EntrypointTargetDecl
		recipe := string(entrypoint.Recipe)
		if len(entrypoint.Targets) > 0 {
			recipe = ""
			targets = make([]EntrypointTargetDecl, 0, len(entrypoint.Targets))
			for _, target := range entrypoint.Targets {
				targets = append(targets, EntrypointTargetDecl{
					Recipe: string(target.Recipe),
					Weight: target.Weight,
				})
			}
		}
		prog.Entrypoints = append(prog.Entrypoints, &EntrypointDecl{
			API:         string(entrypoint.API),
			ModelNames:  append([]string(nil), entrypoint.ModelNames...),
			Recipe:      recipe,
			Targets:     targets,
			Default:     entrypoint.Default,
			ClientAuth:  entrypoint.ClientAuth.Clone(),
			ReviewModel: entrypoint.ReviewModel,
			MemoryModel: entrypoint.MemoryModel,

			AllowLossyTranslation: cloneStringList(entrypoint.AllowLossyTranslation),
			ReasoningEffortPolicy: entrypoint.ReasoningEffortPolicy,
			Protection:            entrypoint.Protection.Clone(),
		})
	}
	for i := range cfg.Recipes {
		recipe := &cfg.Recipes[i]
		if recipe.Name == config.DefaultRecipeName {
			continue
		}
		scoped := cfg.ConfigForRecipe(recipe)
		prog.Recipes = append(prog.Recipes, &RecipeDecl{
			Name:        string(recipe.Name),
			Description: recipe.Description,
			Program:     DecompileRoutingToAST(scoped),
		})
	}
}

func entrypointProtectionValue(protection *config.EntrypointProtection) map[string]interface{} {
	value := map[string]interface{}{}
	if protection.Identity == nil {
		return value
	}
	headers := map[string]interface{}{}
	for key, header := range map[string]*string{
		"session":      protection.Identity.Headers.Session,
		"conversation": protection.Identity.Headers.Conversation,
		"agent":        protection.Identity.Headers.Agent,
	} {
		if header != nil {
			headers[key] = *header
		}
	}
	identity := map[string]interface{}{}
	if len(headers) > 0 {
		identity["headers"] = headers
	}
	value["identity"] = identity
	return value
}
