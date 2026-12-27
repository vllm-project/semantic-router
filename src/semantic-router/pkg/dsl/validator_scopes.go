package dsl

import (
	"fmt"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// checkRoutingScopes validates every recipe with an independent symbol table.
// Only the model catalog is inherited from the parent program.
func (v *Validator) checkRoutingScopes() {
	if v.prog == nil {
		return
	}
	v.checkStrategy(v.prog.Strategy, Position{})
	v.checkCandidateRequirements(v.prog.CandidateRequirements, Position{})
	v.checkDuplicateLocalNames()

	recipeNames := map[string]Position{"default": {}}
	for _, recipe := range v.prog.Recipes {
		if recipe.Name == "" {
			v.addDiag(DiagError, recipe.Pos, "RECIPE name cannot be empty", nil)
			continue
		}
		if first, exists := recipeNames[recipe.Name]; exists {
			v.addDiag(DiagError, recipe.Pos,
				fmt.Sprintf("Recipe %q is declared more than once (first declaration at %s)", recipe.Name, first), nil)
			continue
		}
		recipeNames[recipe.Name] = recipe.Pos
		v.checkRecipeScope(recipe)
	}
	v.checkEntrypointScopes(recipeNames)
}

func (v *Validator) checkRecipeScope(recipe *RecipeDecl) {
	scoped := recipeProgramWithSharedModels(v.prog, recipe.Program)
	child := newValidator(scoped)
	child.buildSymbolTable()
	child.checkReferences()
	child.checkConstraints()
	child.checkConflicts()
	child.checkDuplicateLocalNames()
	child.checkStrategy(scoped.Strategy, recipe.Pos)
	child.checkCandidateRequirements(scoped.CandidateRequirements, recipe.Pos)
	for _, diag := range child.diagnostics {
		diag.Message = fmt.Sprintf("RECIPE %q: %s", recipe.Name, diag.Message)
		v.diagnostics = append(v.diagnostics, diag)
	}
}

func (v *Validator) checkEntrypointScopes(recipeNames map[string]Position) {
	seenModels := make(map[config.InferenceAPI]map[string]Position)
	for _, entrypoint := range v.prog.Entrypoints {
		if _, exists := recipeNames[entrypoint.Recipe]; !exists {
			v.addDiag(DiagWarning, entrypoint.Pos,
				fmt.Sprintf("Entrypoint references unknown recipe %q", entrypoint.Recipe), nil)
		}
		api := entrypointAPI(entrypoint)
		if seenModels[api] == nil {
			seenModels[api] = make(map[string]Position)
		}
		for _, modelName := range entrypoint.ModelNames {
			if first, exists := seenModels[api][modelName]; exists {
				v.addDiag(DiagWarning, entrypoint.Pos,
					fmt.Sprintf("Entrypoint model %q is already mapped at %s", modelName, first), nil)
				continue
			}
			seenModels[api][modelName] = entrypoint.Pos
		}
	}
}

func recipeProgramWithSharedModels(parent, recipe *Program) *Program {
	if recipe == nil {
		return &Program{Models: parent.Models}
	}
	return &Program{
		Strategy:              recipe.Strategy,
		CandidateRequirements: recipe.CandidateRequirements.Clone(),
		ModelBindings:         cloneModelBindings(recipe.ModelBindings),
		Signals:               recipe.Signals,
		ProjectionPartitions:  recipe.ProjectionPartitions,
		ProjectionScores:      recipe.ProjectionScores,
		ProjectionMappings:    recipe.ProjectionMappings,
		Routes:                recipe.Routes,
		Models:                parent.Models,
		Plugins:               recipe.Plugins,
		TestBlocks:            recipe.TestBlocks,
	}
}

func (v *Validator) checkStrategy(strategy string, pos Position) {
	if err := config.RoutingStrategy(strategy).Validate(); err != nil {
		v.addDiag(DiagConstraint, pos, err.Error(), nil)
	}
}

func (v *Validator) checkCandidateRequirements(requirements *config.CandidateRequirements, pos Position) {
	if err := requirements.Validate(); err != nil {
		v.addDiag(DiagConstraint, pos, err.Error(), nil)
	}
}

// checkDuplicateLocalNames reports a signal type/name or decision name declared
// twice in one recipe: the loader refuses the compiled document, so the DSL
// surface must not call it valid.
func (v *Validator) checkDuplicateLocalNames() {
	seenSignal := make(map[string]Position)
	for _, signal := range v.prog.Signals {
		key := signal.SignalType + "/" + strings.TrimSpace(signal.Name)
		if first, exists := seenSignal[key]; exists {
			v.addDiag(DiagError, signal.Pos,
				fmt.Sprintf("%s signal %q is declared more than once (first declaration at %s)", signal.SignalType, signal.Name, first), nil)
			continue
		}
		seenSignal[key] = signal.Pos
	}
	seenRoute := make(map[string]Position)
	for _, route := range v.prog.Routes {
		key := strings.TrimSpace(route.Name)
		if first, exists := seenRoute[key]; exists {
			v.addDiag(DiagError, route.Pos,
				fmt.Sprintf("decision %q is declared more than once (first declaration at %s)", route.Name, first), nil)
			continue
		}
		seenRoute[key] = route.Pos
	}
}
