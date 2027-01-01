package handlers

import (
	"context"
	"encoding/json"
	"errors"
	"os/exec"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/dashboard/backend/recipesetup"
)

const (
	recipeSetupModule  = "cli.recipe_setup_json"
	recipeSetupTimeout = 60 * time.Second
	// recipeSetupRejectedExitCode is how the module reports a request it
	// refused; its standard output is then the reason.
	recipeSetupRejectedExitCode = 65
)

// RecipeSetupRunner runs the recipe setup operations of the packaged vllm-sr
// CLI, which owns the recipes and their composer, so their rules are never
// copied into Go.
type RecipeSetupRunner interface {
	// Describe returns the setup document of a selection.
	Describe(ctx context.Context, selection recipesetup.Selection, style string) ([]byte, error)
	// Compose returns the Router config a selection serves with the given
	// models in each group, or a *RecipeSetupRejection.
	Compose(ctx context.Context, request RecipeSetupComposeRequest) ([]byte, error)
	// Harnesses returns the harnesses a setup document lists, with no recipe.
	Harnesses(ctx context.Context) ([]byte, error)
}

// RecipeSetupComposeRequest is a recipe, its style and the live models of
// each group, in order; a group with none has its steps skipped. ConfigPath
// is the running config, whose listeners and decision model the result keeps.
type RecipeSetupComposeRequest struct {
	Selection  recipesetup.Selection              `json:"selection"`
	Style      string                             `json:"style"`
	Groups     map[string][]RecipeSetupBoundModel `json:"groups"`
	ConfigPath string                             `json:"config_path,omitempty"`
}

// RecipeSetupBoundModel is one model as the Router config names and reaches it.
type RecipeSetupBoundModel struct {
	Name            string                 `json:"name"`
	Catalog         string                 `json:"catalog,omitempty"`
	ProviderModelID string                 `json:"provider_model_id"`
	APIFormat       string                 `json:"api_format"`
	Facts           recipesetup.ModelFacts `json:"facts"`
	Provider        string                 `json:"provider"`
	BaseURL         string                 `json:"base_url"`
	APIKeyFile      string                 `json:"api_key_file,omitempty"`
}

// RecipeSetupRejection carries the CLI's reason for refusing a request.
type RecipeSetupRejection struct {
	Message string
}

func (rejection *RecipeSetupRejection) Error() string { return rejection.Message }

type packagedRecipeSetupRunner struct {
	cli packagedCLI
}

// NewPackagedRecipeSetupRunner runs the CLI packaged with the Dashboard.
func NewPackagedRecipeSetupRunner(pythonPath string) RecipeSetupRunner {
	return &packagedRecipeSetupRunner{cli: newPackagedCLI(pythonPath)}
}

func (runner *packagedRecipeSetupRunner) Describe(ctx context.Context, selection recipesetup.Selection, style string) ([]byte, error) {
	input, err := json.Marshal(struct {
		Selection recipesetup.Selection `json:"selection"`
		Style     string                `json:"style,omitempty"`
	}{Selection: selection, Style: style})
	if err != nil {
		return nil, err
	}
	return runner.run(ctx, input, "describe")
}

func (runner *packagedRecipeSetupRunner) Compose(ctx context.Context, request RecipeSetupComposeRequest) ([]byte, error) {
	input, err := json.Marshal(request)
	if err != nil {
		return nil, err
	}
	return runner.run(ctx, input, "compose")
}

func (runner *packagedRecipeSetupRunner) Harnesses(ctx context.Context) ([]byte, error) {
	return runner.run(ctx, []byte("{}"), "harnesses")
}

func (runner *packagedRecipeSetupRunner) run(ctx context.Context, input []byte, operation string) ([]byte, error) {
	output, err := runner.cli.run(ctx, recipeSetupTimeout, input, recipeSetupModule, operation)
	if err != nil {
		var exit *exec.ExitError
		if errors.As(err, &exit) && exit.ExitCode() == recipeSetupRejectedExitCode {
			return nil, &RecipeSetupRejection{Message: strings.TrimSpace(string(output))}
		}
		return nil, err
	}
	return output, nil
}
