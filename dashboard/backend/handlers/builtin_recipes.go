package handlers

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"time"
)

const (
	builtinRecipesPath   = "/api/recipes/builtin"
	builtinRecipeModule  = "cli.builtin_recipes_json"
	builtinRecipeTimeout = 60 * time.Second
)

var errInvalidBuiltinRecipeCatalog = errors.New("invalid built-in recipe catalog")

// BuiltinRecipeRunner lists the routing recipe bundles of the packaged vllm-sr
// CLI. A recipe is set up through `vllm-sr serve --recipe` and the recipe
// setup, so the Dashboard only shows what is installed.
type BuiltinRecipeRunner interface {
	List(context.Context) ([]byte, error)
}

// BuiltinRecipeCatalog lists the Recipes in the bundles installed with vllm-sr.
type BuiltinRecipeCatalog struct {
	CatalogVersion string                `json:"catalog_version"`
	Bundles        []BuiltinRecipeBundle `json:"bundles"`
}

type BuiltinRecipeBundle struct {
	Name    string          `json:"name"`
	SHA256  string          `json:"sha256"`
	Recipes []BuiltinRecipe `json:"recipes"`
}

type BuiltinRecipe struct {
	Name        string                  `json:"name"`
	Description string                  `json:"description"`
	Decisions   []BuiltinRecipeDecision `json:"decisions"`
}

// BuiltinRecipeDecision is the candidate pool one decision needs. A decision
// that responds without calling a backend has no algorithm and a minimum of 0.
type BuiltinRecipeDecision struct {
	Name              string  `json:"name"`
	Description       string  `json:"description"`
	Algorithm         *string `json:"algorithm"`
	MinimumCandidates int     `json:"minimum_candidates"`
}

// BuiltinRecipeErrorResponse is the body of every built-in Recipe API error.
type BuiltinRecipeErrorResponse struct {
	Error   string `json:"error"`
	Message string `json:"message"`
}

type packagedBuiltinRecipeRunner struct {
	cli packagedCLI
}

// NewPackagedBuiltinRecipeRunner runs the CLI packaged in the same runtime
// image as the Dashboard.
func NewPackagedBuiltinRecipeRunner(pythonPath string) BuiltinRecipeRunner {
	return &packagedBuiltinRecipeRunner{cli: newPackagedCLI(pythonPath)}
}

func (runner *packagedBuiltinRecipeRunner) List(ctx context.Context) ([]byte, error) {
	return withPackagedDataFallback(packagedBuiltinRecipesFile, func() ([]byte, error) {
		return runner.cli.run(ctx, builtinRecipeTimeout, nil, builtinRecipeModule, "list")
	})
}

func normalizeBuiltinRecipeCatalog(raw []byte) ([]byte, error) {
	var catalog BuiltinRecipeCatalog
	if err := json.Unmarshal(raw, &catalog); err != nil || !validBuiltinRecipeCatalog(catalog) {
		return nil, errInvalidBuiltinRecipeCatalog
	}
	return json.Marshal(catalog)
}

func validBuiltinRecipeCatalog(catalog BuiltinRecipeCatalog) bool {
	if catalog.CatalogVersion == "" || catalog.Bundles == nil {
		return false
	}
	for _, bundle := range catalog.Bundles {
		if bundle.Name == "" || bundle.Recipes == nil {
			return false
		}
		for _, recipe := range bundle.Recipes {
			if recipe.Name == "" || recipe.Decisions == nil {
				return false
			}
			for _, decision := range recipe.Decisions {
				if decision.Name == "" || decision.MinimumCandidates < 0 {
					return false
				}
			}
		}
	}
	return true
}

// BuiltinRecipesHandler lists the Recipes installed with vllm-sr and the
// models each decision needs.
func BuiltinRecipesHandler(runner BuiltinRecipeRunner) http.HandlerFunc {
	catalog := &packagedDocument{load: func(ctx context.Context) ([]byte, error) {
		raw, err := runner.List(ctx)
		if err != nil {
			return nil, err
		}
		return normalizeBuiltinRecipeCatalog(raw)
	}}
	return func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != builtinRecipesPath {
			http.NotFound(w, r)
			return
		}
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			w.Header().Set("Allow", "GET, HEAD")
			writeBuiltinRecipeError(w, http.StatusMethodNotAllowed, "method_not_allowed", "Only GET and HEAD are supported.")
			return
		}

		payload, err := catalog.get(r.Context())
		if errors.Is(err, errInvalidBuiltinRecipeCatalog) {
			writeBuiltinRecipeError(w, http.StatusBadGateway, "builtin_recipes_contract_invalid", "The installed vllm-sr package returned an invalid built-in recipe listing.")
			return
		}
		if err != nil {
			writeBuiltinRecipeError(w, http.StatusServiceUnavailable, "builtin_recipes_unavailable", "Built-in recipes could not be loaded from the installed vllm-sr package.")
			return
		}

		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Cache-Control", "private, max-age=60")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(payload)
	}
}

func writeBuiltinRecipeError(w http.ResponseWriter, status int, code, message string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(BuiltinRecipeErrorResponse{Error: code, Message: message})
}
