package router

import (
	"errors"
	"io"
	"net"
	"net/url"
	"os"
	"strconv"
	"strings"

	"github.com/vllm-project/semantic-router/dashboard/backend/handlers"
	"github.com/vllm-project/semantic-router/dashboard/backend/routercontract"
)

const maxDynamicEnvoyConfigBytes = 16 << 20

// resolveDynamicEnvoyTarget keeps Dashboard's stable service hostname while
// following the active runtime listener. In standalone mode the Router
// listener also determines the scheme.
func resolveDynamicEnvoyTarget(configuredURL, configPath string) (*url.URL, error) {
	target, err := parseDynamicEnvoyTarget(configuredURL)
	if err != nil {
		return nil, err
	}
	data, err := readDynamicRuntimeConfig(configPath)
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
	info, err := os.Lstat(configPath)
	if err != nil || info.Mode()&os.ModeSymlink != 0 || !info.Mode().IsRegular() || info.Size() > maxDynamicEnvoyConfigBytes {
		return nil, errors.New("runtime config is unavailable")
	}
	file, err := os.Open(configPath)
	if err != nil {
		return nil, errors.New("runtime config is unavailable")
	}
	defer func() { _ = file.Close() }()
	openedInfo, err := file.Stat()
	if err != nil || !os.SameFile(info, openedInfo) {
		return nil, errors.New("runtime config changed while opening")
	}
	data, err := io.ReadAll(io.LimitReader(file, maxDynamicEnvoyConfigBytes+1))
	if err != nil || len(data) > maxDynamicEnvoyConfigBytes {
		return nil, errors.New("runtime config is unavailable")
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
