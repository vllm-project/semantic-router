package router

import (
	"errors"
	"io"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/vllm-project/semantic-router/dashboard/backend/handlers"
	"github.com/vllm-project/semantic-router/dashboard/backend/routercontract"
)

const maxDynamicEnvoyConfigBytes = 16 << 20

// errRuntimeConfigUnavailable reports a runtime configuration that Playground
// cannot read (missing, unreadable, oversized, or not a regular file).
var errRuntimeConfigUnavailable = errors.New("runtime config is unavailable")

// resolveDynamicEnvoyTarget keeps Dashboard's stable service hostname while
// following the active runtime listener. In standalone mode the Router
// listener also determines the scheme.
func resolveDynamicEnvoyTarget(configuredURL string, data []byte) (*url.URL, error) {
	target, err := parseDynamicEnvoyTarget(configuredURL)
	if err != nil {
		return nil, err
	}
	standalone := strings.TrimSpace(os.Getenv("VLLM_SR_GATEWAY")) == "standalone"
	parseListener := routercontract.ParseFirstListenerEndpoint
	if standalone {
		parseListener = routercontract.ParsePrimaryListenerEndpoint
	}
	listener, ok, err := parseListener(data)
	if err != nil || !ok {
		return nil, errors.New("runtime listener is unavailable")
	}
	port, err := dynamicEnvoyListenerPort(target.Hostname(), listener.Port)
	if err != nil {
		return nil, err
	}
	clone := *target
	clone.Host = net.JoinHostPort(target.Hostname(), strconv.Itoa(port))
	if standalone {
		clone.Scheme = listener.Scheme
	}
	return &clone, nil
}

func parseDynamicEnvoyTarget(configuredURL string) (*url.URL, error) {
	target, err := url.Parse(strings.TrimSpace(configuredURL))
	if err != nil || target.Host == "" || (target.Scheme != "http" && target.Scheme != "https") {
		return nil, errors.New("envoy target URL is invalid")
	}
	return target, nil
}

func readDynamicRuntimeConfig(configPath string) ([]byte, error) {
	// Kubernetes ConfigMap directory mounts (configMap.liveReload) expose the
	// document as a symlink (config.yaml -> ..data/config.yaml -> ..timestamp/
	// config.yaml). Resolve it like the Router's loader does so Playground can
	// read the live configuration, then validate the resolved regular file.
	resolved, err := filepath.EvalSymlinks(configPath)
	if err != nil {
		return nil, errRuntimeConfigUnavailable
	}
	info, err := os.Lstat(resolved)
	if err != nil || !info.Mode().IsRegular() || info.Size() > maxDynamicEnvoyConfigBytes {
		return nil, errRuntimeConfigUnavailable
	}
	file, err := os.Open(resolved)
	if err != nil {
		return nil, errRuntimeConfigUnavailable
	}
	defer func() { _ = file.Close() }()
	openedInfo, err := file.Stat()
	if err != nil || !os.SameFile(info, openedInfo) {
		return nil, errRuntimeConfigUnavailable
	}
	data, err := io.ReadAll(io.LimitReader(file, maxDynamicEnvoyConfigBytes+1))
	if err != nil || len(data) > maxDynamicEnvoyConfigBytes {
		return nil, errRuntimeConfigUnavailable
	}
	return data, nil
}

func dynamicEnvoyListenerPort(hostname string, port int) (int, error) {
	if !isManagedListenerHostname(hostname) {
		if raw := strings.TrimSpace(os.Getenv("VLLM_SR_PORT_OFFSET")); raw != "" {
			offset, parseErr := strconv.Atoi(raw)
			if parseErr != nil || offset < 0 || port+offset > 65535 {
				return 0, errors.New("runtime port offset is invalid")
			}
			port += offset
		}
	}
	return port, nil
}

// isManagedListenerHostname reports whether host is the stack container that
// serves the listeners inside the stack network: Envoy in an extproc stack, the
// Router in a standalone stack. Those listeners keep their configured ports.
func isManagedListenerHostname(host string) bool {
	host = strings.TrimSpace(host)
	return strings.EqualFold(host, handlers.ManagedContainerName("envoy")) ||
		strings.EqualFold(host, handlers.ManagedContainerName("router"))
}
