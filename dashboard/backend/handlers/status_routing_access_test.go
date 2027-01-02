package handlers

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
)

func routingAccessOf(status SystemStatus) (ServiceStatus, bool) {
	for _, service := range status.Services {
		if service.Name == "Routing access" {
			return service, true
		}
	}
	return ServiceStatus{}, false
}

// A ready Router without Envoy and without a routing URL is healthy: routing
// access is listed as not configured, outside the services the headline
// counts, and records no history.
func TestADeploymentWithoutEnvoyIsNotDegradedForIt(t *testing.T) {
	var ready atomic.Bool
	ready.Store(true)
	router := fakeReadinessRouter(t, &ready)
	status, ok := collectDirectStatus(context.Background(), "", router.URL, "", routingTarget{})
	if !ok || status.Overall != "healthy" {
		t.Fatalf("overall %q (ok=%v), want healthy", status.Overall, ok)
	}
	if access, listed := routingAccessOf(status); listed {
		t.Fatalf("routing access counted as a service: %+v", access)
	}
	if len(status.NotConfigured) != 1 || status.NotConfigured[0].Status != "not_configured" || status.NotConfigured[0].Message == "" {
		t.Fatalf("not configured = %+v", status.NotConfigured)
	}
	for _, observation := range statusObservations(status.Services) {
		if observation.Service == "Routing access" {
			t.Fatal("a check the deployment does not configure was recorded in the history")
		}
	}
}

// A routing URL is checked for reachability: a listener that answers, even
// with 401 to a probe without its key, gives routing access; one that does
// not answer degrades the deployment.
func TestRoutingAccessIsCheckedAtTheRoutingURL(t *testing.T) {
	var ready atomic.Bool
	ready.Store(true)
	router := fakeReadinessRouter(t, &ready)
	listener := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" {
			t.Errorf("probe path %q", r.URL.Path)
		}
		w.WriteHeader(http.StatusUnauthorized)
	}))
	t.Cleanup(listener.Close)

	for _, test := range []struct {
		name, routingURL, overall string
		healthy                   bool
	}{
		{"answering listener", listener.URL, "healthy", true},
		{"silent listener", closedHTTPAddress(t), "degraded", false},
	} {
		status, _ := collectDirectStatus(context.Background(), "", router.URL, "", routingTarget{URL: test.routingURL, Source: "TARGET_ROUTING_URL"})
		access, listed := routingAccessOf(status)
		if !listed || access.Healthy != test.healthy || status.Overall != test.overall || len(status.NotConfigured) != 0 {
			t.Errorf("%s: access %+v listed=%v overall %q", test.name, access, listed, status.Overall)
		}
	}
}

// Status says which address it probed, and where that address came from.
func TestRoutingAccessNamesTheAddressItProbes(t *testing.T) {
	var ready atomic.Bool
	ready.Store(true)
	router := fakeReadinessRouter(t, &ready)
	listener := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
	}))
	t.Cleanup(listener.Close)
	silent := closedHTTPAddress(t)

	for _, test := range []struct {
		url, source, want string
	}{
		{listener.URL, "the Router config's first listener", "Ready at " + listener.URL + " (from the Router config's first listener)"},
		{silent, "TARGET_ROUTING_URL", "Can't reach the Router at " + silent + " (from TARGET_ROUTING_URL)"},
	} {
		status, _ := collectDirectStatus(context.Background(), "", router.URL, "", routingTarget{URL: test.url, Source: test.source})
		if access, _ := routingAccessOf(status); access.Message != test.want {
			t.Errorf("message %q, want %q", access.Message, test.want)
		}
	}
}

// Without TARGET_ROUTING_URL, Status probes the first listener the Router
// config declares: at the loopback when the listener binds every interface,
// and over TLS when the listener serves TLS.
func TestTheRoutingTargetDefaultsToTheRoutersOwnListener(t *testing.T) {
	writeConfig := func(listeners string) string {
		path := filepath.Join(t.TempDir(), "config.yaml")
		if err := os.WriteFile(path, []byte("version: v0.5\nlisteners:\n"+listeners), 0o600); err != nil {
			t.Fatal(err)
		}
		return path
	}
	wildcard := writeConfig("  - name: http\n    address: 0.0.0.0\n    port: 18899\n  - name: second\n    address: 0.0.0.0\n    port: 18900\n")
	bound := writeConfig("  - name: http\n    address: 127.0.0.2\n    port: 8801\n")
	secure := writeConfig("  - name: https\n    address: '::'\n    port: 8443\n    tls:\n      cert_file: cert.pem\n      key_file: key.pem\n")

	for _, test := range []struct {
		name     string
		stack    StackState
		envoyURL string
		want     routingTarget
	}{
		{"wildcard listener", StackState{ConfigPath: wildcard}, "", routingTarget{URL: "http://127.0.0.1:18899", Source: "the Router config's first listener"}},
		{"bound listener", StackState{ConfigPath: bound}, "", routingTarget{URL: "http://127.0.0.2:8801", Source: "the Router config's first listener"}},
		{"TLS listener", StackState{ConfigPath: secure}, "", routingTarget{URL: "https://127.0.0.1:8443", Source: "the Router config's first listener"}},
		{"explicit target", StackState{ConfigPath: wildcard, RoutingURL: "http://127.0.0.1:9000"}, "", routingTarget{URL: "http://127.0.0.1:9000", Source: "TARGET_ROUTING_URL"}},
		{"explicit target before Envoy", StackState{ConfigPath: wildcard, RoutingURL: "http://127.0.0.1:9000"}, "http://router:8898", routingTarget{URL: "http://127.0.0.1:9000", Source: "TARGET_ROUTING_URL"}},
		{"Envoy before the listener", StackState{ConfigPath: wildcard}, "http://router:8898", routingTarget{URL: "http://router:8898", Source: "TARGET_ENVOY_URL"}},
		{"no config", StackState{}, "", routingTarget{}},
		{"unreadable config", StackState{ConfigPath: filepath.Join(t.TempDir(), "missing.yaml")}, "", routingTarget{}},
	} {
		if got := statusRoutingTarget(test.stack, test.envoyURL); got != test.want {
			t.Errorf("%s: target %+v, want %+v", test.name, got, test.want)
		}
	}
}

// In Kubernetes the Dashboard is its own pod: the Router config's listener on
// every interface means nothing on the Dashboard's loopback, so Status checks
// TARGET_ENVOY_URL, the Router's address the operator named, before it.
func TestRoutingAccessUsesTheEnvoyURLBeforeTheConfigListener(t *testing.T) {
	var ready atomic.Bool
	ready.Store(true)
	router := fakeReadinessRouter(t, &ready)
	service := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" {
			t.Errorf("probe path %q", r.URL.Path)
		}
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(service.Close)
	config := filepath.Join(t.TempDir(), "config.yaml")
	if err := os.WriteFile(config, []byte("version: v0.5\nlisteners:\n  - name: internal\n    address: 0.0.0.0\n    port: 8898\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	target := statusRoutingTarget(StackState{ConfigPath: config}, service.URL)
	if target != (routingTarget{URL: service.URL, Source: "TARGET_ENVOY_URL"}) {
		t.Fatalf("target %+v, want the Envoy URL", target)
	}
	status, _ := collectDirectStatus(context.Background(), "", router.URL, "", target)
	access, listed := routingAccessOf(status)
	if !listed || !access.Healthy || status.Overall != "healthy" || access.Message != "Ready at "+service.URL+" (from TARGET_ENVOY_URL)" {
		t.Fatalf("access %+v listed=%v overall %q", access, listed, status.Overall)
	}
}

// A Dashboard beside a standalone Router names the Router's listener as
// TARGET_ENVOY_URL, which answers as Envoy would: Status lists routing access
// there and no Envoy. With Envoy in front (extproc), the same answer is Envoy.
func TestAStandaloneListenerIsNotReportedAsEnvoy(t *testing.T) {
	var ready atomic.Bool
	ready.Store(true)
	router := fakeReadinessRouter(t, &ready)
	listener := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusOK) }))
	t.Cleanup(listener.Close)

	for _, test := range []struct{ gateway, services string }{
		{"standalone", "Routing access,Router,Dashboard"},
		{"extproc", "Routing access,Router,Envoy,Dashboard"},
	} {
		t.Run(test.gateway, func(t *testing.T) {
			t.Setenv("VLLM_SR_GATEWAY", test.gateway)
			target := statusRoutingTarget(StackState{}, listener.URL)
			status, _ := collectDirectStatus(context.Background(), "", router.URL, listener.URL, target)
			var names []string
			for _, service := range status.Services {
				names = append(names, service.Name)
				if !service.Healthy {
					t.Errorf("%s is not healthy: %+v", service.Name, service)
				}
			}
			if strings.Join(names, ",") != test.services || status.Overall != "healthy" {
				t.Fatalf("services = %v, overall %q; want %s and healthy", names, status.Overall, test.services)
			}
		})
	}
}

// The Dashboard container of a `vllm-sr serve` stack checks routing access as
// the host collector does: at TARGET_ROUTING_URL when it is set, where a
// listener that answers 401 is reachable; without Envoy and without an
// address, routing access is not configured and degrades nothing. A stack that
// runs Envoy keeps its Envoy check.
func TestManagedStackRoutingAccessUsesTheRoutingTarget(t *testing.T) {
	keyed := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
	}))
	t.Cleanup(keyed.Close)
	envoy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusOK) }))
	t.Cleanup(envoy.Close)

	for _, test := range []struct {
		name, gateway, routingURL, envoyURL string
		configured, healthy                 bool
		message                             string
		services                            []string
	}{
		{
			name: "standalone, a keyed listener at TARGET_ROUTING_URL", gateway: "standalone", routingURL: keyed.URL,
			configured: true, healthy: true, message: "Ready at " + keyed.URL + " (from TARGET_ROUTING_URL)",
			services: []string{"Routing access", "Router", "Dashboard"},
		},
		{
			name: "standalone, no address", gateway: "standalone",
			services: []string{"Router", "Dashboard"},
		},
		{
			name: "Envoy, a keyed listener at TARGET_ROUTING_URL", gateway: "extproc", routingURL: keyed.URL, envoyURL: envoy.URL,
			configured: true, healthy: true, message: "Ready at " + keyed.URL + " (from TARGET_ROUTING_URL)",
			services: []string{"Routing access", "Router", "Envoy", "Dashboard"},
		},
		{
			name: "standalone, an unreachable TARGET_ROUTING_URL", gateway: "standalone", routingURL: closedHTTPAddress(t),
			configured: true, services: []string{"Routing access", "Router", "Dashboard"},
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Setenv("VLLM_SR_GATEWAY", test.gateway)
			router := answeringRouter(t)
			status := collectManagedStackStatus(context.Background(), "", StackState{RoutingURL: test.routingURL}, router.URL, test.envoyURL)
			var names []string
			for _, service := range status.Services {
				names = append(names, service.Name)
			}
			if strings.Join(names, ",") != strings.Join(test.services, ",") {
				t.Fatalf("services = %v, want %v", names, test.services)
			}
			access, listed := routingAccessOf(status)
			if listed != test.configured {
				t.Fatalf("routing access listed = %v, want %v (not configured: %+v)", listed, test.configured, status.NotConfigured)
			}
			if !test.configured {
				if len(status.NotConfigured) != 1 || status.NotConfigured[0].Status != "not_configured" || status.Overall != "healthy" {
					t.Fatalf("not configured = %+v, overall %q", status.NotConfigured, status.Overall)
				}
				return
			}
			if access.Healthy != test.healthy || (test.message != "" && access.Message != test.message) {
				t.Fatalf("access = %+v", access)
			}
			if want := map[bool]string{true: "healthy", false: "degraded"}[test.healthy]; status.Overall != want {
				t.Fatalf("overall %q, want %q", status.Overall, want)
			}
		})
	}
}
