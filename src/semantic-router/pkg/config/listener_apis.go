package config

import (
	"fmt"
	"regexp"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/apiregistry"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
)

// CodeDuplicateAPI is the load error of an apis map that names one API twice,
// by its name and by an alias.
const CodeDuplicateAPI = "duplicate_api"

// ListenerAPIs are the APIs a listener serves, by API name.
type ListenerAPIs map[string]ListenerAPI

// ListenerAPI is one API a listener serves. Every entry has the same shape;
// which settings an API takes is the API registry's.
type ListenerAPI struct {
	// Schema is the version of a versioned API (systemone) the listener
	// speaks to its clients; omitted, the API's listener default. Naming one
	// on an API without versions is a load error.
	Schema string `yaml:"schema,omitempty" json:"schema,omitempty" jsonschema:"enum=vllm-sr/5.0,enum=vllm-sr/4.0"`
	// Prefix, when set, mounts the API under that path root as well: a
	// listener with prefix /anthropic on messages answers
	// /anthropic/v1/messages as it answers /v1/messages, the way a gateway
	// registers a provider's endpoints under a root. The upstream request
	// never carries it. Omitted, the API is served at its own paths only.
	Prefix string `yaml:"prefix,omitempty" json:"prefix,omitempty"`
	// Models, when set, are the only request models the API accepts, by
	// exact `model` value; others get 403 model_not_allowed, or, on an LLM
	// API, 404 model_not_found when the Router serves them on no listener.
	// Omitted, the API accepts every model of its kind: the LLM models for
	// the LLM APIs, the public System One models for systemone.
	Models []string `yaml:"models,omitempty" json:"models,omitempty"`
	// MaxDeadlineMs (systemone) bounds how long the listener waits for a
	// model it calls directly, however long a request's options.deadline_ms
	// asks for. Omitted, DefaultSystemOneMaxDeadlineMs.
	MaxDeadlineMs *int `yaml:"max_deadline_ms,omitempty" json:"max_deadline_ms,omitempty" jsonschema:"minimum=1"`
	// VSR (systemone) is what the vSR agent plugins pointed at the listener
	// do: the listener's System One listing hands it to them, and each field
	// set here wins over the plugin's own option of the same name.
	VSR *VSRProfile `yaml:"vsr,omitempty" json:"vsr,omitempty"`
	// UnservedModels (chat_completions, responses, messages) is what the API
	// does with a request whose model it does not accept or the Router does
	// not serve: refuse it, the default, or route it as if it named RouteTo.
	UnservedModels *UnservedModels `yaml:"unserved_models,omitempty" json:"unserved_models,omitempty"`
}

// The policies an API's unserved_models may name.
const (
	UnservedModelsReject = "reject"
	UnservedModelsRoute  = "route"
)

// UnservedModels routes the models a client names but the API does not
// serve, for clients that send every model of a provider family to one base
// URL. RouteTo is one of the API's models and names an entrypoint of it.
type UnservedModels struct {
	Policy  string `yaml:"policy,omitempty" json:"policy,omitempty" jsonschema:"enum=reject,enum=route"`
	RouteTo string `yaml:"route_to,omitempty" json:"route_to,omitempty"`
}

// UnservedRoute is the model a request naming a model the API does not
// serve is routed as, empty when the API refuses such requests.
func (a ListenerAPI) UnservedRoute() string {
	if a.UnservedModels == nil || a.UnservedModels.Policy != UnservedModelsRoute {
		return ""
	}
	return a.UnservedModels.RouteTo
}

// VSRProfile turns the vSR plugins' applications on or off and sets the
// router's goal. A field left out keeps the plugin's own option.
type VSRProfile struct {
	// Router picks the model and effort of subagents.
	Router *bool `yaml:"router,omitempty" json:"router,omitempty"`
	// RouterTurns also picks the model and effort of the person's own turns.
	RouterTurns *bool `yaml:"router_turns,omitempty" json:"router_turns,omitempty"`
	// RouterGoal is how far the router may go down: quality never below the
	// session's model, balanced when the decision is sure, save whenever it
	// answers clearly enough.
	RouterGoal string `yaml:"router_goal,omitempty" json:"router_goal,omitempty" jsonschema:"enum=quality,enum=balanced,enum=save"`
	// Escalate raises the next turn's model or effort after a pushback.
	Escalate *bool `yaml:"escalate,omitempty" json:"escalate,omitempty"`
	// Redact hides personal data in what a tool returns before the agent reads it.
	Redact *bool `yaml:"redact,omitempty" json:"redact,omitempty"`
	// Shield marks text in a tool's output that gives the agent orders.
	Shield *bool `yaml:"shield,omitempty" json:"shield,omitempty"`
	// Guard holds a destructive command for the person to approve.
	Guard *bool `yaml:"guard,omitempty" json:"guard,omitempty"`
	// Check compares the agent's answer with what it read.
	Check *bool `yaml:"check,omitempty" json:"check,omitempty"`
	// Rules are the recipe rules guard and redact enforce besides their own
	// checks.
	Rules *VSRRules `yaml:"rules,omitempty" json:"rules,omitempty"`
}

// VSRRouterGoals are the router goals a vsr profile can name.
var VSRRouterGoals = []string{"quality", "balanced", "save"}

// listenerAPIPrefix is what a prefix must look like: one or more path
// segments, each of unreserved characters, with no trailing slash.
var listenerAPIPrefix = regexp.MustCompile(`^(/[A-Za-z0-9._~-]+)+$`)

// APIPath is the path a request to the listener asks for, as the API it
// belongs to answers it: a path under one of the listener's API prefixes
// without the prefix, the model listing under any of them, any other path
// unchanged.
func (l Listener) APIPath(path string) string {
	for name, entry := range l.APIs {
		api, ok := apiregistry.Lookup(name)
		if !ok {
			continue
		}
		if apiregistry.ServesListing(entry.Prefix, path) {
			return apiregistry.ModelsPath
		}
		if rest, ok := api.Unprefixed(entry.Prefix, path); ok {
			return rest
		}
	}
	return path
}

// APIPath is the path a request asks for, as the API it belongs to answers
// it, under the API prefix of whichever listener mounts it.
func (c *RouterConfig) APIPath(path string) string {
	if c == nil {
		return path
	}
	for _, listener := range c.Listeners {
		if rest := listener.APIPath(path); rest != path {
			return rest
		}
	}
	return path
}

// APIRequestTarget is APIPath of a request target, a path with its query: the
// query is kept as the client sent it.
func (c *RouterConfig) APIRequestTarget(target string) string {
	return PrefixedRequestTarget(target, c.APIPath)
}

// PrefixedRequestTarget is target read under apiPath: a path apiPath mounts
// under a prefix becomes the path the API answers there, and the query is kept
// as the client sent it.
func PrefixedRequestTarget(target string, apiPath func(path string) string) string {
	path, query, hasQuery := strings.Cut(target, "?")
	canonical := apiPath(path)
	if canonical == path {
		return target
	}
	if hasQuery {
		return canonical + "?" + query
	}
	return canonical
}

// settingValues are the settings an entry sets, by name, for the registry's
// check of which settings the API takes.
func (a ListenerAPI) settingValues() []string {
	var set []string
	if a.MaxDeadlineMs != nil {
		set = append(set, "max_deadline_ms")
	}
	if a.VSR != nil {
		set = append(set, "vsr")
	}
	if a.UnservedModels != nil {
		set = append(set, "unserved_models")
	}
	return set
}

// EffectiveAPIs are the APIs the listener serves: its apis, or without them
// the APIs on by default (chat_completions, responses, messages, images and speech),
// each with no settings.
func (l Listener) EffectiveAPIs() ListenerAPIs {
	if l.APIs != nil {
		return l.APIs
	}
	apis := ListenerAPIs{}
	for _, api := range apiregistry.All() {
		if api.DefaultOn {
			apis[string(api.Name)] = ListenerAPI{}
		}
	}
	return apis
}

// API is the listener's entry for an API, and whether it serves the API.
func (l Listener) API(name apiregistry.Name) (ListenerAPI, bool) {
	api, ok := l.EffectiveAPIs()[string(name)]
	return api, ok
}

// Serves reports whether the listener serves an API.
func (l Listener) Serves(name apiregistry.Name) bool {
	_, ok := l.API(name)
	return ok
}

// ServedAPIs are the names of the APIs the listener serves, in registry
// order.
func (l Listener) ServedAPIs() []string {
	apis := l.EffectiveAPIs()
	var names []string
	for _, api := range apiregistry.All() {
		if _, ok := apis[string(api.Name)]; ok {
			names = append(names, string(api.Name))
		}
	}
	return names
}

// PathGrant answers which models the listener accepts on a request path, as
// the listener's API answers it (APIPath). With apis, a path of an API it
// does not serve, or of no API, is not served, and detail names the listener
// and the APIs it serves. Both gateways apply it to the client's path.
func (l Listener) PathGrant(path string) (models []string, detail string, served bool) {
	refuse := func() ([]string, string, bool) {
		return nil, fmt.Sprintf("listener %q does not serve %s; it serves %s", l.Name, path,
			strings.Join(l.ServedAPIs(), ", ")), false
	}
	api, isAPI := apiregistry.ForPath(path)
	if !isAPI {
		if l.APIs == nil {
			return nil, "", true
		}
		return refuse()
	}
	entry, ok := l.API(api.Name)
	if !ok {
		if l.APIs == nil && api.Name == apiregistry.SystemOne {
			// The System One API answers its own 404 there, as before.
			return nil, "", true
		}
		return refuse()
	}
	return entry.Models, "", true
}

// ListenerByName is the listener named name, and whether there is one.
func (c *RouterConfig) ListenerByName(name string) (Listener, bool) {
	if c == nil {
		return Listener{}, false
	}
	for _, listener := range c.Listeners {
		if listener.Name == name {
			return listener, true
		}
	}
	return Listener{}, false
}

// listenerHeaderReserved refuses name, the header that setting names, when
// it is x-vsr-listener. The gateway names the listener there, for the Router
// alone. The generated Envoy listener removes a client's copy of a configured
// header after it sets that one, which would take the listener's apis off
// every request, and a setting the Router reads would read the listener's
// name.
func listenerHeaderReserved(setting, name string) error {
	name = strings.TrimSpace(name)
	if !strings.EqualFold(name, headers.VSRListener) {
		return nil
	}
	return fmt.Errorf("%s %q is reserved: an Envoy gateway names its listener to the Router in that header; name a header the authenticator sets", setting, name)
}

// LLMModels are the request models the listener's LLM APIs accept, and
// whether they are restricted: nil and false when one of them accepts every
// model. A listener that serves no LLM API accepts none.
func (l Listener) LLMModels() ([]string, bool) {
	var models []string
	served := false
	for name, api := range l.EffectiveAPIs() {
		entry, ok := apiregistry.Lookup(name)
		if !ok || entry.Kind != apiregistry.KindLLM {
			continue
		}
		served = true
		if api.Models == nil {
			return nil, false
		}
		for _, model := range api.Models {
			if !slices.Contains(models, model) {
				models = append(models, model)
			}
		}
	}
	if !served {
		return []string{}, true
	}
	sort.Strings(models)
	return models, true
}

// Allows reports whether the API accepts a request model.
func (a ListenerAPI) Allows(model string) bool {
	return a.Models == nil || slices.Contains(a.Models, model)
}

// MaxDeadline is the longest the listener's System One API waits for a model
// it calls directly.
func (a ListenerAPI) MaxDeadline() time.Duration {
	if a.MaxDeadlineMs == nil {
		return DefaultSystemOneMaxDeadlineMs * time.Millisecond
	}
	return time.Duration(*a.MaxDeadlineMs) * time.Millisecond
}

// SchemaID is the schema the listener speaks on an API: its schema, or the
// API's listener default.
func (a ListenerAPI) SchemaID(name apiregistry.Name) string {
	if a.Schema != "" {
		return a.Schema
	}
	api, ok := apiregistry.Lookup(string(name))
	if !ok {
		return ""
	}
	return api.ListenerDefault
}

// SystemOneModels are the public System One models a listener's systemone
// API serves: its models, or without them every public System One model of
// the configuration. A listener that does not serve systemone serves none.
func (c *RouterConfig) SystemOneModels(listener Listener) []string {
	api, ok := listener.API(apiregistry.SystemOne)
	if !ok {
		return nil
	}
	if api.Models != nil {
		return api.Models
	}
	return c.PublicSystemOneModels()
}

// PublicSystemOneModels are every model name a System One request can
// name: the routed System One entrypoints, the providers.models on
// api_format systemone, and the managed deployments with a public name.
func (c *RouterConfig) PublicSystemOneModels() []string {
	if c == nil {
		return nil
	}
	seen := map[string]bool{}
	var models []string
	add := func(name string) {
		if name != "" && !seen[name] {
			seen[name] = true
			models = append(models, name)
		}
	}
	for _, entrypoint := range c.EffectiveEntrypoints(SystemOneAPI) {
		for _, name := range normalizeEntrypointNames(entrypoint.ModelNames) {
			add(name)
		}
	}
	for name, backend := range c.ModelConfig {
		if backend.APIFormat == APIFormatSystemOne {
			add(name)
		}
	}
	for _, deployment := range c.ModelDeployments {
		if deployment.Provider == ModelRuntimeProvider {
			name := deployment.PublicModelName()
			if _, _, err := c.ResolveSystemOneDeployment(name); err == nil {
				add(name)
			}
		}
	}
	sort.Strings(models)
	return models
}

// normalizeListenerAPIs reads every apis key as the API it names, an alias
// as its API, and refuses a map that names one API twice.
func normalizeListenerAPIs(listeners []Listener) error {
	for index := range listeners {
		listener := &listeners[index]
		if listener.APIs == nil {
			continue
		}
		normalized := make(ListenerAPIs, len(listener.APIs))
		written := make(map[string]string, len(listener.APIs))
		keys := make([]string, 0, len(listener.APIs))
		for key := range listener.APIs {
			keys = append(keys, key)
		}
		sort.Strings(keys)
		for _, key := range keys {
			name := apiregistry.Canonical(key)
			if earlier, ok := written[name]; ok {
				first, second := earlier, key
				if first == name {
					first, second = second, first
				}
				return CheckError(listenerPath(*listener, "apis"), CodeDuplicateAPI,
					fmt.Sprintf("%s and %s name the same API, %s; keep one (%s is an alias of %s)", first, second, name, first, name))
			}
			written[name] = key
			normalized[name] = listener.APIs[key]
		}
		listener.APIs = normalized
	}
	return nil
}

// listenerAPINames are the APIs a listener may name, in registry order.
func listenerAPINames() []string {
	var names []string
	for _, api := range apiregistry.All() {
		if !api.UpstreamOnly {
			names = append(names, string(api.Name))
		}
	}
	return names
}

func listenerPath(listener Listener, rest string) string {
	label := listener.Name
	if label == "" {
		label = "0"
	}
	return "listeners[" + label + "]." + rest
}

// validateListenerAPIs checks each API a listener names against the API
// registry: the API exists, a schema only on a versioned API and one of its
// schemas, the settings the API takes, and exact, distinct model names.
func validateListenerAPIs(cfg *RouterConfig, listener Listener) error {
	if listener.APIs != nil && len(listener.APIs) == 0 {
		return CheckError(listenerPath(listener, "apis"), CodeInvalidValue,
			"names no API; name the APIs the listener serves, or omit apis to serve chat_completions, responses, messages, images and speech")
	}
	names := make([]string, 0, len(listener.APIs))
	for name := range listener.APIs {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		entry := listener.APIs[name]
		path := listenerPath(listener, "apis."+name)
		api, ok := apiregistry.Lookup(name)
		if !ok {
			return CheckError(path, CodeInvalidValue, fmt.Sprintf("api %q is not supported; the apis are %s",
				name, strings.Join(listenerAPINames(), ", ")))
		}
		if api.UpstreamOnly {
			return CheckError(path, CodeInvalidValue,
				fmt.Sprintf("the %s API is upstream-only: name it in providers.models[].api_format, not in listeners[].apis", api.Name))
		}
		if _, err := api.ListenerSchema(entry.Schema); err != nil {
			return CheckError(path+".schema", CodeInvalidValue, err.Error())
		}
		for _, setting := range entry.settingValues() {
			if _, ok := api.Setting(setting); !ok {
				return CheckError(path+"."+setting, CodeInvalidValue,
					fmt.Sprintf("the %s API takes no %s setting", api.Name, setting))
			}
		}
		if entry.Prefix != "" && !listenerAPIPrefix.MatchString(entry.Prefix) {
			return CheckError(path+".prefix", CodeInvalidValue,
				fmt.Sprintf("%q is not a path prefix; write path segments with a leading slash and no trailing slash, as /anthropic", entry.Prefix))
		}
		if limit := entry.MaxDeadlineMs; limit != nil && *limit <= 0 {
			return CheckError(path+".max_deadline_ms", CodeInvalidValue,
				fmt.Sprintf("must be greater than zero, got %d", *limit))
		}
		if profile := entry.VSR; profile != nil && profile.RouterGoal != "" && !slices.Contains(VSRRouterGoals, profile.RouterGoal) {
			return CheckError(path+".vsr.router_goal", CodeInvalidValue,
				fmt.Sprintf("%q is not a router goal; use one of %s", profile.RouterGoal, strings.Join(VSRRouterGoals, ", ")))
		}
		if profile := entry.VSR; profile != nil && profile.Rules != nil {
			if err := validateVSRRules(cfg, path+".vsr.rules", profile.Rules); err != nil {
				return err
			}
		}
		if err := validateListenerAPIModels(path, entry.Models); err != nil {
			return err
		}
		if err := validateUnservedModels(cfg, path+".unserved_models", entry); err != nil {
			return err
		}
		if api.Name == apiregistry.SystemOne {
			if err := validatePublishedSystemOneModels(cfg, path, entry.Models); err != nil {
				return err
			}
		}
	}
	return nil
}

// validateUnservedModels checks that a route policy names the model it routes
// to, that the API accepts that model and that it resolves to an entrypoint,
// so the recipe a routed request takes is known when the config loads.
func validateUnservedModels(cfg *RouterConfig, path string, entry ListenerAPI) error {
	unserved := entry.UnservedModels
	if unserved == nil {
		return nil
	}
	switch unserved.Policy {
	case "", UnservedModelsReject:
		if unserved.RouteTo != "" {
			return CheckError(path+".route_to", CodeInvalidValue, "goes with policy route only")
		}
		return nil
	case UnservedModelsRoute:
	default:
		return CheckError(path+".policy", CodeInvalidValue,
			fmt.Sprintf("%q is not a policy; use reject or route", unserved.Policy))
	}
	routeTo := unserved.RouteTo
	if routeTo == "" {
		return CheckError(path+".route_to", CodeInvalidValue, "is required with policy route")
	}
	if entry.Models != nil && !slices.Contains(entry.Models, routeTo) {
		return CheckError(path+".route_to", CodeInvalidValue,
			fmt.Sprintf("%q is not one of the API's models", routeTo))
	}
	if _, ok := cfg.ResolveEntrypoint(ChatAPI, routeTo); !ok {
		return CheckError(path+".route_to", CodeInvalidValue,
			fmt.Sprintf("%q names no entrypoint", routeTo))
	}
	return nil
}

func validateListenerAPIModels(path string, models []string) error {
	if models != nil && len(models) == 0 {
		return CheckError(path+".models", CodeInvalidValue, "lists no model; omit it to accept every model of the API")
	}
	seen := make(map[string]bool, len(models))
	for index, model := range models {
		if model == "" || strings.TrimSpace(model) != model {
			return CheckError(fmt.Sprintf("%s.models[%d]", path, index), CodeInvalidValue,
				fmt.Sprintf("%q must be a model name without surrounding spaces", model))
		}
		if seen[model] {
			return CheckError(path+".models", CodeInvalidValue, fmt.Sprintf("lists %q twice", model))
		}
		seen[model] = true
	}
	return nil
}

// validatePublishedSystemOneModels checks that every model a systemone API
// names is one a System One request can reach.
func validatePublishedSystemOneModels(cfg *RouterConfig, path string, models []string) error {
	for _, model := range models {
		// A routed entrypoint is not one deployment. A provider alias is
		// checked in validateNativeRoutingConfig, published or not.
		if _, routed := cfg.ResolveEntrypoint(SystemOneAPI, model); routed || cfg.IsSystemOneBackend(model) {
			continue
		}
		name, deployment, err := cfg.ResolveSystemOneDeployment(model)
		if err != nil {
			return CheckError(path+".models", CodeInvalidValue, err.Error())
		}
		if err := deployment.ValidateDecisionInput(name); err != nil {
			return CheckError(path+".models", CodeInvalidValue, err.Error())
		}
	}
	return nil
}
