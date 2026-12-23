package routercontract

import (
	"os"
	"strconv"
	"strings"

	"gopkg.in/yaml.v3"
)

// ListenerEndpoint is the dashboard-owned view of a router listener.
type ListenerEndpoint struct {
	Address string
	Port    int
	Scheme  string
}

// ReadFirstListenerEndpoint reads the first listener endpoint from the router
// config shapes that the dashboard needs to discover a local model gateway.
func ReadFirstListenerEndpoint(configPath string) (ListenerEndpoint, bool, error) {
	data, err := os.ReadFile(strings.TrimSpace(configPath))
	if err != nil {
		return ListenerEndpoint{}, false, err
	}
	return ParseFirstListenerEndpoint(data)
}

// ParseFirstListenerEndpoint extracts the narrow listener discovery contract
// from already bounded and securely opened runtime config bytes.
func ParseFirstListenerEndpoint(data []byte) (ListenerEndpoint, bool, error) {
	return parseListenerEndpoint(data, false)
}

// ParsePrimaryListenerEndpoint matches standalone Helm deployments: prefer the
// first plaintext listener and fall back to the first listener when all use TLS.
func ParsePrimaryListenerEndpoint(data []byte) (ListenerEndpoint, bool, error) {
	return parseListenerEndpoint(data, true)
}

func parseListenerEndpoint(data []byte, preferPlaintext bool) (ListenerEndpoint, bool, error) {
	var config map[string]any
	if err := yaml.Unmarshal(data, &config); err != nil {
		return ListenerEndpoint{}, false, err
	}
	if endpoint, ok := selectListenerEndpoint(config["listeners"], preferPlaintext); ok {
		return endpoint, true, nil
	}
	apiServer, _ := endpointStringMap(config["api_server"])
	endpoint, ok := selectListenerEndpoint(apiServer["listeners"], preferPlaintext)
	return endpoint, ok, nil
}

func selectListenerEndpoint(value any, preferPlaintext bool) (ListenerEndpoint, bool) {
	entries, _ := value.([]any)
	var firstTLS ListenerEndpoint
	for _, entry := range entries {
		listener, _ := endpointStringMap(entry)
		port, ok := endpointPort(listener["port"])
		if !ok {
			continue
		}
		endpoint := ListenerEndpoint{
			Address: endpointString(listener["address"]),
			Port:    port,
			Scheme:  "http",
		}
		if tls, _ := endpointStringMap(listener["tls"]); len(tls) > 0 {
			endpoint.Scheme = "https"
		}
		if !preferPlaintext || endpoint.Scheme == "http" {
			return endpoint, true
		}
		if firstTLS.Port == 0 {
			firstTLS = endpoint
		}
	}
	return firstTLS, firstTLS.Port != 0
}

func endpointStringMap(value any) (map[string]any, bool) {
	switch typed := value.(type) {
	case map[string]any:
		return typed, true
	case map[any]any:
		normalized := make(map[string]any, len(typed))
		for key, nested := range typed {
			textKey, ok := key.(string)
			if !ok {
				continue
			}
			normalized[textKey] = nested
		}
		return normalized, true
	default:
		return nil, false
	}
}

func endpointString(value any) string {
	text, ok := value.(string)
	if !ok {
		return ""
	}
	return strings.TrimSpace(text)
}

func endpointPort(value any) (int, bool) {
	switch typed := value.(type) {
	case int:
		return validateEndpointPort(typed)
	case int64:
		return validateEndpointPort(int(typed))
	case float64:
		port := int(typed)
		if float64(port) == typed {
			return validateEndpointPort(port)
		}
	case string:
		port, err := strconv.Atoi(strings.TrimSpace(typed))
		if err == nil {
			return validateEndpointPort(port)
		}
	}
	return 0, false
}

func validateEndpointPort(port int) (int, bool) {
	if port >= 1 && port <= 65535 {
		return port, true
	}
	return 0, false
}
