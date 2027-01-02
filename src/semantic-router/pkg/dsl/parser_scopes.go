package dsl

import (
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func applyRawRouting(prog *Program, raw *rawRoutingDecl) []error {
	fields := entriesToMap(raw.Fields)
	for name := range fields {
		if name != "strategy" && name != "model_bindings" && name != "candidate_requirements" && name != "plugins" && name != "session_namespace" {
			return []error{fmt.Errorf("%s: unknown ROUTING field %q", posFromLexer(raw.Pos), name)}
		}
	}
	strategy, ok := getStringField(fields, "strategy")
	namespace, named := getStringField(fields, "session_namespace")
	if !ok && !named && fields["model_bindings"] == nil && fields["candidate_requirements"] == nil && fields["plugins"] == nil {
		return []error{fmt.Errorf("%s: ROUTING requires strategy, model_bindings, candidate_requirements, plugins, or session_namespace", posFromLexer(raw.Pos))}
	}
	if value, exists := fields["plugins"]; exists {
		plugins, err := parseRecipePlugins(value)
		if err != nil {
			return []error{fmt.Errorf("%s: ROUTING plugins: %w", posFromLexer(raw.Pos), err)}
		}
		prog.RecipePlugins = plugins
	}
	if err := applyRoutingPolicies(prog, fields); err != nil {
		return []error{fmt.Errorf("%s: ROUTING %w", posFromLexer(raw.Pos), err)}
	}
	if ok {
		prog.Strategy = strategy
	}
	if named {
		prog.SessionNamespace = namespace
	}
	if value, exists := fields["model_bindings"]; exists {
		bindings, err := parseModelBindings(value)
		if err != nil {
			return []error{fmt.Errorf("%s: ROUTING model_bindings: %w", posFromLexer(raw.Pos), err)}
		}
		prog.ModelBindings = bindings
	}
	return nil
}

func rawToEntrypoint(raw *rawEntrypointDecl) (*EntrypointDecl, []error) {
	decl := &EntrypointDecl{Pos: posFromLexer(raw.Pos)}
	fields := entriesToMap(raw.Fields)
	if api, ok := getStringField(fields, "api"); ok {
		decl.API = api
	}
	if recipe, ok := getStringField(fields, "recipe"); ok {
		decl.Recipe = strings.TrimSpace(recipe)
	}
	var errs []error
	if rawTargets, ok := fields["targets"]; ok {
		arr, ok := rawTargets.(ArrayValue)
		if !ok {
			errs = append(errs, fmt.Errorf("%s: ENTRYPOINT targets must be an array", decl.Pos))
		} else {
			for idx, item := range arr.Items {
				obj, ok := item.(ObjectValue)
				if !ok {
					errs = append(errs, fmt.Errorf("%s: ENTRYPOINT targets[%d] must be an object", decl.Pos, idx))
					continue
				}
				recipe, _ := getStringField(obj.Fields, "recipe")
				weightVal, hasWeight := obj.Fields["weight"].(IntValue)
				if !hasWeight {
					errs = append(errs, fmt.Errorf("%s: ENTRYPOINT targets[%d].weight must be an integer", decl.Pos, idx))
					continue
				}
				decl.Targets = append(decl.Targets, EntrypointTargetDecl{
					Recipe: strings.TrimSpace(recipe),
					Weight: weightVal.V,
				})
			}
		}
	}
	if review, ok := getStringField(fields, "review_model"); ok {
		decl.ReviewModel = strings.TrimSpace(review)
	}
	if memory, ok := getStringField(fields, "memory_model"); ok {
		decl.MemoryModel = strings.TrimSpace(memory)
	}
	if losses, ok := getStringArrayField(fields, "allow_lossy_translation"); ok {
		losses = append([]string{}, losses...)
		decl.AllowLossyTranslation = &losses
	}
	if policy, ok := getStringField(fields, "reasoning_effort_policy"); ok {
		decl.ReasoningEffortPolicy = strings.TrimSpace(policy)
	}
	if value, exists := fields["protection"]; exists {
		protection, err := parseEntrypointProtection(value)
		if err != nil {
			errs = append(errs, fmt.Errorf("%s: ENTRYPOINT protection: %w", decl.Pos, err))
		}
		decl.Protection = protection
	}
	if marked, ok := fields["default"].(BoolValue); ok {
		decl.Default = marked.V
	}
	if modelNames, ok := fields["model_names"].(ArrayValue); ok {
		for _, item := range modelNames.Items {
			if name, ok := item.(StringValue); ok {
				decl.ModelNames = append(decl.ModelNames, name.V)
			}
		}
	}
	var authSeen bool
	for _, field := range raw.Fields {
		switch field.Key {
		case "api", "model_names", "recipe", "targets", "default", "review_model", "memory_model", "allow_lossy_translation", "reasoning_effort_policy", "protection":
		case "client_auth":
			if authSeen {
				errs = append(errs, fmt.Errorf("%s: ENTRYPOINT client_auth is declared more than once", decl.Pos))
				continue
			}
			authSeen = true
			policy, err := parseEntrypointClientAuth(field.Value)
			if err != nil {
				errs = append(errs, fmt.Errorf("%s: ENTRYPOINT %w", decl.Pos, err))
			}
			decl.ClientAuth = policy
		default:
			errs = append(errs, fmt.Errorf("%s: unknown ENTRYPOINT field %q", decl.Pos, field.Key))
		}
	}
	if len(decl.ModelNames) == 0 {
		errs = append(errs, fmt.Errorf("%s: ENTRYPOINT requires a non-empty model_names array", decl.Pos))
	}
	hasRecipe := decl.Recipe != ""
	hasTargets := len(decl.Targets) > 0
	if hasRecipe && hasTargets {
		errs = append(errs, fmt.Errorf("%s: ENTRYPOINT cannot specify both recipe and targets", decl.Pos))
	} else if !hasRecipe && !hasTargets {
		errs = append(errs, fmt.Errorf("%s: ENTRYPOINT requires recipe", decl.Pos))
	}
	return decl, errs
}

func parseEntrypointClientAuth(value *Val) (*config.EntrypointClientAuth, error) {
	if value == nil || value.Object == nil || len(value.Object.Fields) != 2 {
		return nil, fmt.Errorf("client_auth must contain type and api_key_envs")
	}
	fields := objectEntriesToMap(value.Object.Fields)
	policyType, typeOK := getStringField(fields, "type")
	array, arrayOK := fields["api_key_envs"].(ArrayValue)
	if !typeOK || !arrayOK {
		return nil, fmt.Errorf("client_auth requires a type and an array of environment variable names")
	}
	names, _ := getStringArrayField(fields, "api_key_envs")
	if len(names) != len(array.Items) {
		return nil, fmt.Errorf("client_auth.api_key_envs entries must be strings")
	}
	policy := &config.EntrypointClientAuth{Type: config.ClientAuthType(policyType), APIKeyEnvs: names}
	if err := policy.Validate("client_auth"); err != nil {
		return nil, err
	}
	return policy, nil
}

func rawToRecipe(raw *rawRecipeDecl) (*RecipeDecl, []error) {
	decl := &RecipeDecl{
		Name:    unquoteIdent(raw.Name),
		Program: &Program{},
		Pos:     posFromLexer(raw.Pos),
	}
	applyRawRecipeOptions(decl, raw.Opts)

	state := recipeParseState{decl: decl}
	for _, entry := range raw.Body {
		state.appendEntry(entry)
	}
	if state.hasDirectRoutes && state.treeCount > 0 {
		state.errs = append(state.errs, fmt.Errorf("RECIPE %q: DECISION_TREE and ROUTE declarations cannot coexist", decl.Name))
	}
	return decl, state.errs
}

func applyRawRecipeOptions(decl *RecipeDecl, opts []*RouteOpt) {
	for _, opt := range opts {
		switch opt.Key {
		case "description":
			if opt.Value != nil && opt.Value.Str != nil {
				decl.Description = unquote(*opt.Value.Str)
			}
		case "strategy":
			if opt.Value != nil {
				if value, ok := valToValue(opt.Value).(StringValue); ok {
					decl.Program.Strategy = value.V
				}
			}
		}
	}
}

type recipeParseState struct {
	decl            *RecipeDecl
	errs            []error
	hasDirectRoutes bool
	treeCount       int
}

func (state *recipeParseState) appendEntry(entry *rawRecipeEntry) {
	prog := state.decl.Program
	switch {
	case entry.Routing != nil:
		state.errs = append(state.errs, applyRawRouting(prog, entry.Routing)...)
	case entry.Signal != nil:
		prog.Signals = append(prog.Signals, rawToSignal(entry.Signal))
	case entry.Projection != nil:
		appendRawProjection(prog, entry.Projection)
	case entry.Route != nil:
		state.hasDirectRoutes = true
		state.errs = append(state.errs, optionErrors(entry.Route)...)
		prog.Routes = append(prog.Routes, rawToRoute(entry.Route))
	case entry.DecisionTree != nil:
		routes, errs := rawDecisionTreeToRoutes(entry.DecisionTree, state.treeCount)
		state.treeCount++
		prog.Routes = append(prog.Routes, routes...)
		state.errs = append(state.errs, errs...)
	case entry.Plugin != nil:
		prog.Plugins = append(prog.Plugins, rawToPlugin(entry.Plugin))
	case entry.TestBlock != nil:
		prog.TestBlocks = append(prog.TestBlocks, rawToTestBlock(entry.TestBlock))
	}
}

func appendRawProjection(prog *Program, raw *rawProjectionDecl) {
	switch raw.Kind {
	case "partition":
		prog.ProjectionPartitions = append(prog.ProjectionPartitions, rawToProjectionPartition(raw))
	case "score":
		prog.ProjectionScores = append(prog.ProjectionScores, rawToProjectionScore(raw))
	case "mapping":
		prog.ProjectionMappings = append(prog.ProjectionMappings, rawToProjectionMapping(raw))
	}
}

func parseEntrypointProtection(value Value) (*config.EntrypointProtection, error) {
	protection, err := entrypointProtectionObject(value, "identity")
	if err != nil {
		return nil, err
	}
	result := &config.EntrypointProtection{}
	value, exists := protection["identity"]
	if !exists {
		return result, nil
	}
	identity, err := entrypointProtectionObject(value, "headers")
	if err != nil {
		return nil, fmt.Errorf("identity: %w", err)
	}
	result.Identity = &config.EntrypointIdentityConfig{}
	value, exists = identity["headers"]
	if !exists {
		return result, nil
	}
	headers, err := entrypointProtectionObject(value, "session", "conversation", "agent")
	if err != nil {
		return nil, fmt.Errorf("identity.headers: %w", err)
	}
	for _, field := range []struct {
		key    string
		target **string
	}{
		{"session", &result.Identity.Headers.Session},
		{"conversation", &result.Identity.Headers.Conversation},
		{"agent", &result.Identity.Headers.Agent},
	} {
		if _, exists := headers[field.key]; !exists {
			continue
		}
		header, ok := getStringField(headers, field.key)
		if !ok {
			return nil, fmt.Errorf("identity.headers.%s must be a string", field.key)
		}
		if strings.TrimSpace(header) == "" {
			return nil, fmt.Errorf("identity.headers.%s cannot be empty", field.key)
		}
		*field.target = &header
	}
	return result, nil
}

// entrypointProtectionObject is value as an object whose fields are all known.
func entrypointProtectionObject(value Value, known ...string) (map[string]Value, error) {
	object, ok := value.(ObjectValue)
	if !ok {
		return nil, fmt.Errorf("must be an object")
	}
	names := slices.Sorted(maps.Keys(object.Fields))
	for _, name := range names {
		if !slices.Contains(known, name) {
			return nil, fmt.Errorf("unknown field %q", name)
		}
	}
	return object.Fields, nil
}
