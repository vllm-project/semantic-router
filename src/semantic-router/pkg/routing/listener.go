package routing

import (
	"context"
	"slices"
)

// ListenerModels are the request models a listener accepts: the exact
// `model` values its clients may send. A session opened with them answers
// any other model with 403 model_not_allowed before routing runs, and lists
// only them on /v1/models. Request-graph hops, which the Router makes
// itself, are not client requests and are not restricted.
type ListenerModels []string

// Allows reports whether model is one of m.
func (m ListenerModels) Allows(model string) bool {
	return slices.Contains(m, model)
}

type listenerModelsKey struct{}

type unservedModelRouteKey struct{}

type apiPathKey struct{}

// WithAPIPath returns ctx whose request paths are read under apiPath, the API
// prefixes of the listener the request arrived on. A path is then read under
// another listener's prefix only when that listener's own entry mounts it.
func WithAPIPath(ctx context.Context, apiPath func(path string) string) context.Context {
	if apiPath == nil {
		return ctx
	}
	return context.WithValue(ctx, apiPathKey{}, apiPath)
}

// APIPathFrom returns the API prefixes ctx reads request paths under.
func APIPathFrom(ctx context.Context) (func(path string) string, bool) {
	if ctx == nil {
		return nil, false
	}
	apiPath, ok := ctx.Value(apiPathKey{}).(func(path string) string)
	return apiPath, ok
}

// WithUnservedModelRoute returns ctx whose client request routes a model its
// listener does not accept or the Router does not serve as route; an empty
// route refuses such a request.
func WithUnservedModelRoute(ctx context.Context, route string) context.Context {
	if route == "" {
		return ctx
	}
	return context.WithValue(ctx, unservedModelRouteKey{}, route)
}

// UnservedModelRouteFrom returns the model ctx routes unserved models as.
func UnservedModelRouteFrom(ctx context.Context) string {
	if ctx == nil {
		return ""
	}
	route, _ := ctx.Value(unservedModelRouteKey{}).(string)
	return route
}

// WithListenerModels returns ctx restricted to models; an empty list
// restricts nothing.
func WithListenerModels(ctx context.Context, models []string) context.Context {
	if len(models) == 0 {
		return ctx
	}
	return context.WithValue(ctx, listenerModelsKey{}, ListenerModels(slices.Clone(models)))
}

// ListenerModelsFrom returns the models ctx is restricted to.
func ListenerModelsFrom(ctx context.Context) (ListenerModels, bool) {
	if ctx == nil {
		return nil, false
	}
	models, ok := ctx.Value(listenerModelsKey{}).(ListenerModels)
	return models, ok
}
