package handlers

import (
	"context"
	"crypto/x509"
	"errors"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/dashboard/backend/routerauth"
)

// isRunningInContainer checks if the current process is running inside a Docker container.
// kubernetesNamespaceFile is the service account's namespace in a pod; tests
// point it elsewhere.
var kubernetesNamespaceFile = serviceAccountNamespaceFile

// runningInKubernetes reads the signals a pod gets: the API server's address in
// KUBERNETES_SERVICE_HOST, set in every pod, or its service account's namespace
// file, present when the token is mounted.
func runningInKubernetes() bool {
	if strings.TrimSpace(os.Getenv("KUBERNETES_SERVICE_HOST")) != "" {
		return true
	}
	_, err := os.Stat(kubernetesNamespaceFile)
	return err == nil
}

// containerDeploymentType names how the containerized stack is deployed.
func containerDeploymentType() string {
	if runningInKubernetes() {
		return "kubernetes"
	}
	return "docker"
}

func isRunningInContainer() bool {
	if _, err := os.Stat("/.dockerenv"); err == nil {
		return true
	}
	// Under cgroup v2, /proc/1/cgroup does not name the runtime.
	if runningInKubernetes() {
		return true
	}

	data, err := os.ReadFile("/proc/1/cgroup")
	if err == nil {
		content := string(data)
		if strings.Contains(content, "docker") || strings.Contains(content, "containerd") {
			return true
		}
	}

	return false
}

func boolToStatus(healthy bool) string {
	if healthy {
		return "running"
	}
	return "unknown"
}

func checkRouterManagementHealth(ctx context.Context, url string, credentialProvider ...routerauth.CredentialProvider) bool {
	resp, err := routerManagementGET(ctx, url, 2*time.Second, credentialProvider...)
	if err != nil {
		return false
	}
	defer func() { _ = resp.Body.Close() }()
	return resp.StatusCode >= 200 && resp.StatusCode < 300
}

// checkEnvoyHealth checks if Envoy is running and healthy.
// Returns: (isRunning, isHealthy, message)
// routingURLReachable reports whether the routing URL answers HTTP at all
// below 500: reaching it, not authenticating to it, is what routing access
// checks.
func routingURLReachable(ctx context.Context, url string) bool {
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(url, "/")+"/v1/models", nil)
	if err != nil {
		return false
	}
	resp, err := (&http.Client{Timeout: 2 * time.Second}).Do(request)
	if err != nil {
		// A TLS listener with a certificate this host does not trust still
		// answered at its address.
		var unknownAuthority x509.UnknownAuthorityError
		var invalid x509.CertificateInvalidError
		var hostname x509.HostnameError
		return errors.As(err, &unknownAuthority) || errors.As(err, &invalid) || errors.As(err, &hostname)
	}
	_ = resp.Body.Close()
	return resp.StatusCode < http.StatusInternalServerError
}

func checkEnvoyHealth(ctx context.Context, url string) (bool, bool, string) {
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return false, false, ""
	}
	client := &http.Client{Timeout: 2 * time.Second}
	resp, err := client.Do(request)
	if err != nil {
		return false, false, ""
	}
	defer func() {
		_ = resp.Body.Close()
	}()

	isRunning := true
	if resp.StatusCode >= 200 && resp.StatusCode < 300 {
		return isRunning, true, "Ready"
	}

	return isRunning, false, "Running (upstream not ready)"
}
