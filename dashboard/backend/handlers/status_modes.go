package handlers

import (
	"context"
	"net"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/vllm-project/semantic-router/dashboard/backend/routerauth"
)

func detectSystemStatus(ctx context.Context, routerAPIURL, envoyURL, configDir string, stack StackState, credentialProvider ...routerauth.CredentialProvider) SystemStatus {
	runtimePath := filepath.Join(configDir, ".vllm-sr", "router-runtime.json")
	if isRunningInContainer() {
		return collectInContainerStatus(ctx, runtimePath, stack, routerAPIURL, envoyURL, credentialProvider...)
	}

	return collectHostStatus(ctx, runtimePath, routerAPIURL, envoyURL, statusRoutingTarget(stack, envoyURL), credentialProvider...)
}

// statusRoutingTarget is where Status checks routing access: TARGET_ROUTING_URL
// when it is set, else TARGET_ENVOY_URL, an address the operator named, else
// the first listener the Router config declares. The listener's address means
// something only when the Dashboard shares the Router's host: in Kubernetes,
// for one, the Dashboard's loopback is its own pod's.
func statusRoutingTarget(stack StackState, envoyURL string) routingTarget {
	if url := strings.TrimSpace(stack.RoutingURL); url != "" {
		return routingTarget{URL: url, Source: "TARGET_ROUTING_URL"}
	}
	if url := strings.TrimSpace(envoyURL); url != "" {
		return routingTarget{URL: url, Source: "TARGET_ENVOY_URL"}
	}
	if strings.TrimSpace(stack.ConfigPath) == "" {
		return routingTarget{}
	}
	facts, err := setupConfigFactsOf(stack.ConfigPath)
	if err != nil {
		return routingTarget{}
	}
	if url := listenerRoutingURL(facts); url != "" {
		return routingTarget{URL: url, Source: "the Router config's first listener"}
	}
	return routingTarget{}
}

// listenerRoutingURL is where the Router's first listener takes requests from
// this host: its address, or the loopback for one that binds every
// interface, at its port, over TLS when it serves TLS.
func listenerRoutingURL(facts setupConfigFacts) string {
	if facts.ListenerPort <= 0 {
		return ""
	}
	host := strings.Trim(strings.TrimSpace(facts.ListenerAddress), "[]")
	switch host {
	case "", "0.0.0.0", "::":
		host = "127.0.0.1"
	}
	scheme := "http"
	if facts.ListenerTLS {
		scheme = "https"
	}
	return scheme + "://" + net.JoinHostPort(host, strconv.Itoa(facts.ListenerPort))
}

func baseSystemStatus() SystemStatus {
	return SystemStatus{
		Overall:        "not_running",
		DeploymentType: "none",
		ServingMode:    servingModeUnknown,
		Services:       []ServiceStatus{},
		Version:        statusVersion(),
	}
}
