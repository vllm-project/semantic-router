package main

import (
	"net"
	"net/http"
	"strconv"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func freeLoopbackPort(t *testing.T) int {
	t.Helper()
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	port := listener.Addr().(*net.TCPAddr).Port
	if err := listener.Close(); err != nil {
		t.Fatal(err)
	}
	return port
}

// -metrics-bind keeps the Prometheus listener on one address, such as the
// loopback; without it the listener takes every interface, as before.
func TestTheMetricsListenerBindsTheGivenAddress(t *testing.T) {
	for _, bind := range []string{"127.0.0.1", ""} {
		port := freeLoopbackPort(t)
		server := startMetricsServerIfEnabled(&config.RouterConfig{}, bind, port)
		if server == nil {
			t.Fatalf("bind %q: no metrics server", bind)
		}
		if want := net.JoinHostPort(bind, strconv.Itoa(port)); server.Addr != want {
			t.Errorf("bind %q: listening on %q, want %q", bind, server.Addr, want)
		}
		response, err := http.Get("http://" + net.JoinHostPort("127.0.0.1", strconv.Itoa(port)) + "/metrics")
		if err != nil {
			t.Fatalf("bind %q: %v", bind, err)
		}
		_ = response.Body.Close()
		if response.StatusCode != http.StatusOK {
			t.Errorf("bind %q: /metrics answered %d", bind, response.StatusCode)
		}
		_ = server.Close()
	}
}
