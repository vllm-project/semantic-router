package handlers

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"slices"

	"gopkg.in/yaml.v3"
)

// configSummary is each recipe of a configuration by name, with its
// entrypoints' model names and how many entities it holds: what a recipe
// picker or an overview needs without the whole configuration.
type configSummary struct {
	Recipes []recipeSummary `json:"recipes"`
}

type recipeSummary struct {
	Name        string              `json:"name"`
	Description string              `json:"description,omitempty"`
	Entrypoints []string            `json:"entrypoints"`
	Counts      recipeSummaryCounts `json:"counts"`
}

type recipeSummaryCounts struct {
	Signals     int `json:"signals"`
	Projections int `json:"projections"`
	Decisions   int `json:"decisions"`
	Models      int `json:"models"`
}

// summarySource is the part of a configuration the summary reads.
type summarySource struct {
	Entrypoints []struct {
		ModelNames []string `yaml:"model_names"`
		Recipe     string   `yaml:"recipe"`
		Targets    []struct {
			Recipe string `yaml:"recipe"`
			Weight int    `yaml:"weight"`
		} `yaml:"targets"`
	} `yaml:"entrypoints"`
	Recipes []struct {
		Name        string                `yaml:"name"`
		Description string                `yaml:"description"`
		Signals     map[string][]struct{} `yaml:"signals"`
		Projections map[string][]struct{} `yaml:"projections"`
		Decisions   []struct {
			ModelRefs []struct {
				Model string `yaml:"model"`
			} `yaml:"modelRefs"`
		} `yaml:"decisions"`
	} `yaml:"recipes"`
}

func summarizeConfig(data []byte) (configSummary, error) {
	var source summarySource
	if err := yaml.Unmarshal(data, &source); err != nil {
		return configSummary{}, err
	}
	entrypoints := map[string][]string{}
	appendUnique := func(recipeName string, modelNames []string) {
		if recipeName == "" {
			return
		}
		for _, modelName := range modelNames {
			if !slices.Contains(entrypoints[recipeName], modelName) {
				entrypoints[recipeName] = append(entrypoints[recipeName], modelName)
			}
		}
	}
	for _, entrypoint := range source.Entrypoints {
		if entrypoint.Recipe != "" {
			appendUnique(entrypoint.Recipe, entrypoint.ModelNames)
		}
		for _, target := range entrypoint.Targets {
			appendUnique(target.Recipe, entrypoint.ModelNames)
		}
	}
	summary := configSummary{Recipes: make([]recipeSummary, 0, len(source.Recipes))}
	for _, recipe := range source.Recipes {
		counts := recipeSummaryCounts{Decisions: len(recipe.Decisions)}
		for _, signals := range recipe.Signals {
			counts.Signals += len(signals)
		}
		for _, projections := range recipe.Projections {
			counts.Projections += len(projections)
		}
		models := map[string]bool{}
		for _, decision := range recipe.Decisions {
			for _, ref := range decision.ModelRefs {
				models[ref.Model] = true
			}
		}
		counts.Models = len(models)
		names := entrypoints[recipe.Name]
		if names == nil {
			names = []string{}
		}
		summary.Recipes = append(summary.Recipes, recipeSummary{
			Name: recipe.Name, Description: recipe.Description, Entrypoints: names, Counts: counts,
		})
	}
	return summary, nil
}

// configSummaryView is the encoded recipe summary of a configuration.
func configSummaryView(data []byte) ([]byte, error) {
	return configViews.get(fmt.Sprintf("summary:%x", sha256.Sum256(data)), func() ([]byte, error) {
		summary, err := summarizeConfig(data)
		if err != nil {
			return nil, err
		}
		return json.Marshal(summary)
	})
}

// ConfigSummaryHandler serves the configuration's recipe summary, built once
// per revision and revalidated by its entity tag.
func ConfigSummaryHandler(configPath string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}
		data, err := readPersistedDashboardConfig(configPath)
		if err != nil {
			log.Printf("Failed to read config: %v", err)
			http.Error(w, "Failed to read config", http.StatusInternalServerError)
			return
		}
		body, err := configSummaryView(data)
		if err != nil {
			log.Printf("Failed to summarize config: %v", err)
			http.Error(w, "Failed to read config", http.StatusInternalServerError)
			return
		}
		writeConditionalPayload(w, r, "application/json", body)
	}
}
