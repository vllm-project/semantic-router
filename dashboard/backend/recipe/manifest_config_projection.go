package recipe

import (
	"errors"
	"io"
	"sort"
	"strings"

	"gopkg.in/yaml.v3"

	routerconfig "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

type configDocument struct {
	Entrypoints []struct {
		ModelNames []string `yaml:"model_names"`
		Recipe     string   `yaml:"recipe"`
		Targets    []struct {
			Recipe string `yaml:"recipe"`
			Weight int    `yaml:"weight"`
		} `yaml:"targets"`
		Default bool `yaml:"default"`
	} `yaml:"entrypoints"`
	Recipes []struct {
		Name      string `yaml:"name"`
		Decisions []struct {
			Name string `yaml:"name"`
		} `yaml:"decisions"`
	} `yaml:"recipes"`
}

// defaultRecipe is the only recipe, or the recipe of the default entrypoint.
func (config configDocument) defaultRecipe() routerconfig.RecipeName {
	if len(config.Recipes) == 1 {
		return routerconfig.RecipeName(config.Recipes[0].Name)
	}
	for _, entrypoint := range config.Entrypoints {
		if entrypoint.Default {
			if entrypoint.Recipe != "" {
				return routerconfig.RecipeName(entrypoint.Recipe)
			}
			if len(entrypoint.Targets) > 0 {
				return routerconfig.RecipeName(entrypoint.Targets[0].Recipe)
			}
		}
	}
	return routerconfig.DefaultRecipeName
}

type configProjection struct {
	counts          Counts
	defaultModels   []string
	modelsByRecipe  map[string][]string
	unifiedModelIDs []string
}

func projectConfig(data []byte) (configProjection, error) {
	if len(data) == 0 {
		return configProjection{}, errors.New("missing or empty")
	}
	var config configDocument
	// Config is an independently versioned runtime contract, so intentionally
	// do not use KnownFields here. Only the count projection above is consumed.
	if err := decodeYAML(data, &config); err != nil {
		return configProjection{}, err
	}
	projection := configProjection{modelsByRecipe: map[string][]string{}}
	resolved := &routerconfig.RouterConfig{}
	resolved.UseDefaultRecipe(config.defaultRecipe())
	for _, entrypoint := range config.Entrypoints {
		var targets []routerconfig.EntrypointTarget
		if len(entrypoint.Targets) > 0 {
			targets = make([]routerconfig.EntrypointTarget, 0, len(entrypoint.Targets))
			for _, target := range entrypoint.Targets {
				targets = append(targets, routerconfig.EntrypointTarget{
					Recipe: routerconfig.RecipeName(target.Recipe),
					Weight: target.Weight,
				})
			}
		}
		resolved.Entrypoints = append(resolved.Entrypoints, routerconfig.EntrypointMapping{
			ModelNames: entrypoint.ModelNames,
			Recipe:     routerconfig.RecipeName(entrypoint.Recipe),
			Targets:    targets,
			Default:    entrypoint.Default,
		})
	}
	models := map[string]struct{}{}
	for _, entrypoint := range resolved.EffectiveEntrypoints(routerconfig.ChatAPI) {
		recipeNames := entrypoint.TargetRecipes()
		for _, model := range entrypoint.ModelNames {
			models[model] = struct{}{}
			for _, recipeName := range recipeNames {
				name := string(recipeName)
				projection.modelsByRecipe[name] = append(projection.modelsByRecipe[name], model)
			}
		}
		for _, recipeName := range recipeNames {
			name := string(recipeName)
			projection.modelsByRecipe[name] = stableUnique(projection.modelsByRecipe[name])
		}
	}
	projection.defaultModels = projection.modelsByRecipe[string(config.defaultRecipe())]
	counts := Counts{UnifiedModels: len(models), Recipes: len(config.Recipes)}
	for _, recipe := range config.Recipes {
		counts.Decisions += len(recipe.Decisions)
	}
	if counts.Recipes == 0 {
		counts.Recipes = 1
	}
	projection.counts = counts
	projection.unifiedModelIDs = make([]string, 0, len(models))
	for model := range models {
		projection.unifiedModelIDs = append(projection.unifiedModelIDs, model)
	}
	sort.Strings(projection.unifiedModelIDs)
	return projection, nil
}

func (projection configProjection) requestModelFor(expectedRecipe string) (string, error) {
	if candidates := projection.modelsByRecipe[strings.TrimSpace(expectedRecipe)]; len(candidates) > 0 {
		return candidates[0], nil
	}
	if strings.TrimSpace(expectedRecipe) == "" && len(projection.defaultModels) > 0 {
		return projection.defaultModels[0], nil
	}
	return "", errors.New("config has no unambiguous request-facing model")
}

func decodeYAML(data []byte, target any) error {
	decoder := yaml.NewDecoder(strings.NewReader(string(data)))
	if err := decoder.Decode(target); err != nil {
		return err
	}
	var extra any
	if err := decoder.Decode(&extra); !errors.Is(err, io.EOF) {
		if err == nil {
			return errors.New("must contain exactly one YAML document")
		}
		return err
	}
	return nil
}
