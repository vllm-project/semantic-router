package config

import (
	"cmp"
	"fmt"
	"hash/fnv"
	"net/url"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
)

// RecipeName identifies an isolated routing namespace.
type RecipeName string

// DefaultRecipeName names the default recipe of a configuration that
// declares none, and the recipe migrate writes the old top-level routing
// block as. A declared default recipe keeps its own name.
const DefaultRecipeName RecipeName = "default"

// RoutingStrategy controls how matching decisions are ordered within one
// routing profile.
type RoutingStrategy string

const (
	RoutingStrategyPriority   RoutingStrategy = "priority"
	RoutingStrategyConfidence RoutingStrategy = "confidence"
	routingNamespaceSeparator                 = "::"
)

// Validate rejects strategy values outside the public routing contract.
func (s RoutingStrategy) Validate() error {
	switch s {
	case "", RoutingStrategyPriority, RoutingStrategyConfidence:
		return nil
	default:
		return fmt.Errorf("strategy must be %q or %q, got %q", RoutingStrategyPriority, RoutingStrategyConfidence, s)
	}
}

// RoutingProfile contains all state whose names and execution are isolated by
// a recipe. Shared provider bindings, model assets, and runtime services stay
// on RouterConfig. Plugins are the recipe's declared plugins; its decisions
// carry their effective plugins.
type RoutingProfile struct {
	// SessionNamespace, when set, names the session state the recipe shares
	// with every recipe that has the same one (RoutingRecipe.SessionScope).
	SessionNamespace      RecipeName
	CandidateRequirements *CandidateRequirements
	ModelBindings         map[string]ModelBinding
	Plugins               []DecisionPlugin
	// DefaultPlugins are global.plugins layered with Plugins: what a request
	// that matches no decision runs, and the layer below each decision's own.
	DefaultPlugins []DecisionPlugin
	Signals        Signals
	Projections    Projections
	Decisions      []Decision
	Strategy       RoutingStrategy
	Fallback       *fallback.FallbackPolicy
	// HostedToolExecutors, when set, replaces global.router's for the
	// recipe's decisions (RouterConfig.HostedToolExecutorsFor).
	HostedToolExecutors *[]string
	// NoReading is what an instruction the decision model gives no reading
	// does; nil routes the catch-all decision it matched.
	NoReading *NoReadingPolicy
	// OnRefusal is what the recipe's decisions do when a provider refuses
	// to answer (OnRefusalOf).
	OnRefusal string
	// SessionTokenBudget caps the tokens each session may use in the recipe;
	// nil sets no limit.
	SessionTokenBudget *SessionTokenBudget
}

// RoutingRecipe gives an isolated routing profile a stable name and optional
// request-facing description.
type RoutingRecipe struct {
	Name        RecipeName
	Description string
	Profile     RoutingProfile
}

// SessionScope is the name the recipe keeps the state of its sessions under:
// its session_namespace, which the versions of one recipe share, else its own
// name. Metrics, Replay and what the Router learns of models go by the name.
func (recipe *RoutingRecipe) SessionScope() RecipeName {
	if recipe == nil {
		return ""
	}
	return cmp.Or(recipe.Profile.SessionNamespace, recipe.Name)
}

// EntrypointTarget binds one weighted target recipe inside an EntrypointMapping.
type EntrypointTarget struct {
	Recipe RecipeName `yaml:"recipe"`
	Weight int        `yaml:"weight"`
}

// EntrypointMapping binds request-facing virtual model names to a named
// recipe (or weighted target recipes). The virtual names never reach a backend;
// they only select which routing profile evaluates the request.
type EntrypointMapping struct {
	ModelNames []string
	Recipe     RecipeName
	Targets    []EntrypointTarget `yaml:"targets,omitempty"`
	API        InferenceAPI
	Source     EntrypointSource
	// ClientAuth, when set, requires a client key for every name of the
	// mapping; nil means public. Builtin mappings are always public.
	ClientAuth *EntrypointClientAuth
	// Default marks the entrypoint of the default recipe.
	Default bool
	// ReviewModel names another entrypoint model used for agent approval reviews.
	ReviewModel string
	// MemoryModel names another entrypoint model used for agent memory calls.
	MemoryModel string
	// AllowLossyTranslation, when set, replaces the global accepted losses for
	// requests to this entrypoint. RouterConfig.AcceptedLosses reads it.
	AllowLossyTranslation *[]string
	// ReasoningEffortPolicy, when set, replaces the global one for requests to
	// this entrypoint. RouterConfig.ReasoningEffortPolicyFor reads it.
	ReasoningEffortPolicy string
	// Protection, when set, overrides global protection settings for requests
	// to this entrypoint. RouterConfig.ProtectionFor reads it.
	Protection *EntrypointProtection
}

// TargetRecipes returns every recipe reachable through this entrypoint.
func (e EntrypointMapping) TargetRecipes() []RecipeName {
	if len(e.Targets) > 0 {
		recipes := make([]RecipeName, 0, len(e.Targets))
		for _, target := range e.Targets {
			if target.Recipe != "" {
				recipes = append(recipes, target.Recipe)
			}
		}
		return recipes
	}
	if e.Recipe != "" {
		return []RecipeName{e.Recipe}
	}
	return nil
}

// PrimaryRecipe returns the first target recipe for weighted entrypoints, or
// the single Recipe when unsplit.
func (e EntrypointMapping) PrimaryRecipe() RecipeName {
	if len(e.Targets) > 0 {
		return e.Targets[0].Recipe
	}
	return e.Recipe
}

// SelectRecipe chooses a target recipe for a request. Sticky keys hash
// deterministically via FNV-1a; stateless requests draw via draw (or fall back
// to slot 0 when draw is nil).
func (e EntrypointMapping) SelectRecipe(stickyKey string, draw func(total int) int) RecipeName {
	if len(e.Targets) == 0 {
		return e.Recipe
	}
	if len(e.Targets) == 1 {
		return e.Targets[0].Recipe
	}
	totalWeight := 0
	for _, target := range e.Targets {
		if target.Weight > 0 {
			totalWeight += target.Weight
		}
	}
	if totalWeight <= 0 {
		return e.PrimaryRecipe()
	}
	var slot uint64
	if stickyKey != "" {
		h := fnv.New64a()
		canonicalModel := ""
		if len(e.ModelNames) > 0 {
			canonicalModel = e.ModelNames[0]
		}
		_, _ = h.Write([]byte(canonicalModel))
		_, _ = h.Write([]byte{0})
		_, _ = h.Write([]byte(stickyKey))
		slot = h.Sum64() % uint64(totalWeight)
	} else if draw != nil {
		drawn := draw(totalWeight)
		if drawn < 0 {
			drawn = 0
		} else if drawn >= totalWeight {
			drawn = totalWeight - 1
		}
		slot = uint64(drawn)
	}
	var cumulative uint64
	for _, target := range e.Targets {
		if target.Weight <= 0 {
			continue
		}
		cumulative += uint64(target.Weight)
		if slot < cumulative {
			return target.Recipe
		}
	}
	return e.PrimaryRecipe()
}

// RoutingDecisionRef identifies a decision inside its owning recipe. The
// object pointer is stable after startup because normalized configs are
// immutable.
type RoutingDecisionRef struct {
	Recipe   RecipeName
	Decision *Decision
}

// RoutingNamespaceKey returns a readable internal key for any recipe-local
// name. Public API fields continue to expose the local name alongside recipe.
func RoutingNamespaceKey(recipeName RecipeName, localName string) string {
	localName = strings.TrimSpace(localName)
	if localName == "" {
		return ""
	}
	scope := RoutingNamespaceScope(recipeName)
	if scope == "" {
		return localName
	}
	return scope + routingNamespaceSeparator + url.QueryEscape(localName)
}

// RoutingNamespaceScope returns the escaped storage component for a named
// recipe. A recipe named DefaultRecipeName keeps the unscoped keys of the
// configurations migrate writes it from.
func RoutingNamespaceScope(recipeName RecipeName) string {
	normalizedRecipe := RecipeName(strings.TrimSpace(string(recipeName)))
	if normalizedRecipe == "" {
		normalizedRecipe = DefaultRecipeName
	}
	if normalizedRecipe == DefaultRecipeName {
		return ""
	}
	return url.QueryEscape(string(normalizedRecipe))
}

// RoutingDecisionKey is the decision-specific spelling of RoutingNamespaceKey.
func RoutingDecisionKey(recipeName RecipeName, decisionName string) string {
	return RoutingNamespaceKey(recipeName, decisionName)
}

// RoutingDecisionRefs returns every decision with its owning recipe for
// startup inventory such as replay-recorder and selector initialization.
func (c *RouterConfig) RoutingDecisionRefs() []RoutingDecisionRef {
	if c == nil {
		return nil
	}
	if len(c.Recipes) == 0 {
		refs := make([]RoutingDecisionRef, 0, len(c.Decisions))
		for i := range c.Decisions {
			refs = append(refs, RoutingDecisionRef{Recipe: c.defaultRecipeName(), Decision: &c.Decisions[i]})
		}
		return refs
	}
	refs := make([]RoutingDecisionRef, 0)
	for i := range c.Recipes {
		recipe := &c.Recipes[i]
		for j := range recipe.Profile.Decisions {
			refs = append(refs, RoutingDecisionRef{Recipe: recipe.Name, Decision: &recipe.Profile.Decisions[j]})
		}
	}
	return refs
}

// RecipeByName returns the normalized recipe with the given name.
func (c *RouterConfig) RecipeByName(name RecipeName) (*RoutingRecipe, bool) {
	if c == nil {
		return nil, false
	}
	for i := range c.Recipes {
		if c.Recipes[i].Name == name {
			return &c.Recipes[i], true
		}
	}
	return nil, false
}

// DefaultRecipe returns the recipe backing the flat routing fields: the only
// recipe, or the one the default entrypoint maps. Programmatically assembled
// single-profile configs get an equivalent immutable view so callers do not
// need a second routing path.
func (c *RouterConfig) DefaultRecipe() *RoutingRecipe {
	if c == nil {
		return nil
	}
	recipe, ok := c.RecipeByName(c.defaultRecipeName())
	if ok {
		return recipe
	}
	return &RoutingRecipe{
		Name: c.defaultRecipeName(),
		Profile: RoutingProfile{
			SessionNamespace:      c.SessionNamespace,
			ModelBindings:         cloneModelMap(c.ModelBindings),
			CandidateRequirements: c.CandidateRequirements.Clone(),
			Plugins:               copyDecisionPlugins(c.Plugins),
			DefaultPlugins:        copyDecisionPlugins(c.DefaultPlugins),
			Signals:               c.Signals,
			Projections:           c.Projections,
			Decisions:             c.Decisions,
			Strategy:              c.Strategy,
			Fallback:              c.Fallback.Clone(),
		},
	}
}

// RecipeForRequestModel resolves a request model name through the entrypoint
// table. It returns false when the name matches no entrypoint; callers then
// resolve a concrete backend model.
func (c *RouterConfig) RecipeForRequestModel(modelName string) (*RoutingRecipe, bool) {
	if c == nil {
		return nil, false
	}
	trimmed := strings.TrimSpace(modelName)
	if trimmed == "" {
		return nil, false
	}
	if entrypoint, ok := c.ResolveEntrypoint(ChatAPI, trimmed); ok {
		primary := entrypoint.PrimaryRecipe()
		if c.IsDefaultRecipe(primary) {
			return c.DefaultRecipe(), true
		}
		return c.RecipeByName(primary)
	}
	return nil, false
}

// ResolveEntrypointRecipe resolves a request model name through the entrypoint
// table, selecting among weighted targets when present using stickyKey or draw.
func (c *RouterConfig) ResolveEntrypointRecipe(api InferenceAPI, model string, stickyKey string, draw func(int) int) (*RoutingRecipe, bool) {
	if c == nil {
		return nil, false
	}
	trimmed := strings.TrimSpace(model)
	if trimmed == "" {
		return nil, false
	}
	entrypoint, ok := c.ResolveEntrypoint(api, trimmed)
	if !ok {
		return nil, false
	}
	selected := entrypoint.SelectRecipe(stickyKey, draw)
	if c.IsDefaultRecipe(selected) {
		return c.DefaultRecipe(), true
	}
	return c.RecipeByName(selected)
}

// UseDefaultRecipe makes the recipe name the default of a programmatically
// assembled config, as the loader does for the recipe of the default
// entrypoint, and mirrors its profile in the flat routing fields.
func (c *RouterConfig) UseDefaultRecipe(name RecipeName) {
	c.defaultRecipe = name
	c.mirrorDefaultRecipe()
}

// IsDefaultRecipe reports whether name is the default recipe.
func (c *RouterConfig) IsDefaultRecipe(name RecipeName) bool {
	return name == c.defaultRecipeName()
}

func (c *RouterConfig) defaultRecipeName() RecipeName {
	if c == nil || c.defaultRecipe == "" {
		return DefaultRecipeName
	}
	return c.defaultRecipe
}

// RecipeForRoutingModel resolves every request-facing routing model. Effective entrypoints
// select their mapped recipe. Concrete backend model IDs intentionally do not
// resolve to a recipe.
func (c *RouterConfig) RecipeForRoutingModel(modelName string) (*RoutingRecipe, bool) {
	if c == nil {
		return nil, false
	}
	return c.RecipeForRequestModel(modelName)
}

// ReachableRoutingRecipes returns the profiles that a request-facing routing
// model can select through effective entrypoints. The built-in default mapping
// applies when no explicit default mapping replaces it.
// Startup resource discovery should use this view instead of treating every
// declared recipe as request reachable.
func (c *RouterConfig) ReachableRoutingRecipes() []*RoutingRecipe {
	if c == nil {
		return nil
	}

	reachable := make(map[RecipeName]struct{}, len(c.Entrypoints)+1)
	for _, entrypoint := range c.EffectiveEntrypoints(ChatAPI) {
		if len(normalizeEntrypointNames(entrypoint.ModelNames)) > 0 {
			for _, recipeName := range entrypoint.TargetRecipes() {
				reachable[recipeName] = struct{}{}
			}
		}
	}

	for _, listener := range c.Listeners {
		for _, model := range c.SystemOneModels(listener) {
			if entrypoint, ok := c.ResolveEntrypoint(SystemOneAPI, model); ok {
				for _, recipeName := range entrypoint.TargetRecipes() {
					reachable[recipeName] = struct{}{}
				}
			}
		}
	}

	if len(c.Recipes) == 0 {
		if _, ok := reachable[c.defaultRecipeName()]; !ok {
			return nil
		}
		return []*RoutingRecipe{c.DefaultRecipe()}
	}

	recipes := make([]*RoutingRecipe, 0, len(reachable))
	for i := range c.Recipes {
		recipe := &c.Recipes[i]
		if _, ok := reachable[recipe.Name]; ok {
			recipes = append(recipes, recipe)
		}
	}
	return recipes
}

// IsRecipeReachableForRouting reports whether a normalized recipe can be
// selected by a request-facing model name.
func (c *RouterConfig) IsRecipeReachableForRouting(name RecipeName) bool {
	for _, recipe := range c.ReachableRoutingRecipes() {
		if recipe != nil && recipe.Name == name {
			return true
		}
	}
	return false
}

// ConfigForRecipe returns an immutable routing view over the shared router
// configuration. The returned value owns recipe-local routing fields while
// reusing read-only provider, model, and service configuration. Callers must
// not mutate either the returned config or the source config after startup.
func (c *RouterConfig) ConfigForRecipe(recipe *RoutingRecipe) *RouterConfig {
	if c == nil || recipe == nil {
		return nil
	}

	scoped := *c
	scoped.RoutingScope = recipe.Name
	scoped.IntelligentRouting = IntelligentRouting{
		SessionNamespace:      recipe.Profile.SessionNamespace,
		ModelBindings:         c.EffectiveModelBindings(recipe.Profile.ModelBindings),
		CandidateRequirements: recipe.Profile.CandidateRequirements.Clone(),
		Plugins:               copyDecisionPlugins(recipe.Profile.Plugins),
		DefaultPlugins:        copyDecisionPlugins(recipe.Profile.DefaultPlugins),
		Signals:               recipe.Profile.Signals,
		Projections:           recipe.Profile.Projections,
		Decisions:             recipe.Profile.Decisions,
		Strategy:              recipe.Profile.Strategy,
		Fallback:              recipe.Profile.Fallback.Clone(),
		ModelSelection:        c.ModelSelection,
		ReasoningConfig:       c.ReasoningConfig,
	}
	scoped.scopedBindings = cloneModelMap(recipe.Profile.ModelBindings)
	if scoped.scopedBindings == nil {
		scoped.scopedBindings = map[string]ModelBinding{}
	}
	// A scoped config represents exactly one routing profile. Keeping the full
	// recipe list here would make helpers such as AllRoutingDecisions escape the
	// selected recipe again.
	scoped.Recipes = nil
	return &scoped
}

// IsEntrypointModelName reports whether the name is a request-facing virtual
// model name from the entrypoint table. Such names never reach a backend; the
// router resolves them like auto-model aliases.
func (c *RouterConfig) IsEntrypointModelName(modelName string) bool {
	_, ok := c.RecipeForRequestModel(modelName)
	return ok
}

// EntrypointRecipeDescription returns the model-listing description for an
// entrypoint's recipe: the recipe's own description when set, otherwise a
// generic label naming the recipe.
func (c *RouterConfig) EntrypointRecipeDescription(recipeName RecipeName) string {
	if recipe, ok := c.RecipeByName(recipeName); ok && strings.TrimSpace(recipe.Description) != "" {
		return recipe.Description
	}
	return fmt.Sprintf("Entrypoint for the %s routing recipe", recipeName)
}

// AllRoutingDecisions returns the decisions of every routing profile for
// startup-only resource discovery and whole-config inventory. Request-time
// routing must use ConfigForRecipe instead.
func (c *RouterConfig) AllRoutingDecisions() []Decision {
	if c == nil {
		return nil
	}
	if len(c.Recipes) == 0 {
		return c.Decisions
	}
	if len(c.Recipes) == 1 {
		return c.Recipes[0].Profile.Decisions
	}
	all := make([]Decision, 0, 2*len(c.Decisions))
	for i := range c.Recipes {
		all = append(all, c.Recipes[i].Profile.Decisions...)
	}
	return all
}

// HasRoutingDecisions reports whether any routing profile declares decisions,
// without the per-request allocation of AllRoutingDecisions. The flat gate
// `len(c.Decisions) == 0` is wrong for recipes-only configs, where every
// decision lives in a non-default recipe.
func (c *RouterConfig) HasRoutingDecisions() bool {
	if c == nil {
		return false
	}
	if len(c.Decisions) > 0 {
		return true
	}
	for i := range c.Recipes {
		if len(c.Recipes[i].Profile.Decisions) > 0 {
			return true
		}
	}
	return false
}

// RoutingProfileSignals returns the default profile's signals for canonical
// export. The flat Signals field mirrors this value for single-profile readers.
func (c *RouterConfig) RoutingProfileSignals() Signals {
	if c == nil {
		return Signals{}
	}
	if recipe := c.DefaultRecipe(); recipe != nil {
		return recipe.Profile.Signals
	}
	return c.Signals
}

// RoutingProfileProjections is the projections counterpart of
// RoutingProfileSignals.
func (c *RouterConfig) RoutingProfileProjections() Projections {
	if c == nil {
		return Projections{}
	}
	if recipe := c.DefaultRecipe(); recipe != nil {
		return recipe.Profile.Projections
	}
	return c.Projections
}
