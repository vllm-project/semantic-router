package extproc

import (
	"context"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// A prefix mounts its API on the listener that names it; a request that
// arrives on another listener is not read under it.
func TestAPIPrefixMountsOnlyOnItsListener(t *testing.T) {
	cfg := &config.RouterConfig{APIServer: config.APIServer{Listeners: []config.Listener{
		{Name: "team-a", APIs: config.ListenerAPIs{"openai": {Prefix: "/v1/team-a"}}},
		{Name: "plain", APIs: config.ListenerAPIs{"openai": {}}},
	}}}
	router := &OpenAIRouter{Config: cfg}
	const path = "/v1/team-a/v1/models"

	if got := router.apiRequestTarget(&RequestContext{}, path); got != "/v1/models" {
		t.Fatalf("without a listener the path read %q, want the prefixed listing", got)
	}
	plain := &RequestContext{APIPath: cfg.Listeners[1].APIPath}
	if got := router.apiRequestTarget(plain, path); got != path {
		t.Fatalf("another listener's prefix was mounted: %q", got)
	}
	teamA := &RequestContext{APIPath: cfg.Listeners[0].APIPath}
	if got := router.apiRequestTarget(teamA, path+"?x=1"); got != "/v1/models?x=1" {
		t.Fatalf("its own prefix was not mounted: %q", got)
	}
}

// The routing session takes the listener's prefixes from the request context
// the gateway opens it with.
func TestRoutingSessionReadsTheListenersAPIPath(t *testing.T) {
	plain := config.Listener{APIs: config.ListenerAPIs{"openai": {}}}
	session := (&OpenAIRouter{}).newRoutingSession(routing.WithAPIPath(context.Background(), plain.APIPath), nil)
	if session.ctx.APIPath == nil {
		t.Fatal("the session dropped the listener's API prefixes")
	}
	if got := session.ctx.APIPath("/v1/team-a/v1/models"); got != "/v1/team-a/v1/models" {
		t.Fatalf("the session read %q", got)
	}
}
