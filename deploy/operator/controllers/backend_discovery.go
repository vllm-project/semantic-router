/*
Copyright 2026 vLLM Semantic Router Contributors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package controllers

import (
	"context"
	"fmt"
	"maps"
	"os"
	"slices"
	"strings"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/log"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
	routerconfig "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// clusterDNSDomain returns the DNS domain of the cluster the Operator runs
// in. Kubernetes renders the search list in /etc/resolv.conf as
// "<namespace>.svc.<cluster-domain>", so the suffix after the first ".svc."
// of any search entry is the cluster domain (e.g. "cluster.local").
// Falls back to "cluster.local" when the file is missing or contains no
// usable search entry.
func clusterDNSDomain() string {
	return clusterDNSDomainFromFile("/etc/resolv.conf")
}

// clusterDNSDomainFromFile is clusterDNSDomain with an injectable path so
// tests can feed synthetic resolv.conf data.
func clusterDNSDomainFromFile(path string) string {
	const fallback = "cluster.local"

	data, err := os.ReadFile(path)
	if err != nil {
		return fallback
	}
	for _, line := range strings.Split(string(data), "\n") {
		line = strings.TrimSpace(line)
		if !strings.HasPrefix(line, "search") {
			continue
		}
		for _, field := range strings.Fields(strings.TrimPrefix(line, "search")) {
			if idx := strings.Index(field, ".svc."); idx >= 0 {
				if domain := field[idx+len(".svc."):]; domain != "" {
					return domain
				}
			}
		}
	}
	return fallback
}

// backendServiceFQDN returns the fully qualified DNS name of an in-cluster
// Service: <name>.<namespace>.svc.<cluster-domain>.
func backendServiceFQDN(name, namespace, domain string) string {
	return fmt.Sprintf("%s.%s.svc.%s", name, namespace, domain)
}

// BackendEndpoint represents a discovered backend endpoint
type BackendEndpoint struct {
	Name     string
	Address  string
	Port     int32
	Protocol string
	Weight   int
}

// DiscoveredProviderModel represents one logical model plus its discovered
// backend bindings and routing metadata.
type DiscoveredProviderModel struct {
	Catalog     string
	Reasoning   *routerconfig.CanonicalReasoning
	BackendRefs []routerconfig.CanonicalBackendRef
	LoRAs       []vllmv1alpha1.LoRAAdapterSpec
}

// discoverKServeBackend discovers backend from KServe InferenceService
// Uses unstructured objects to avoid KServe version dependencies
func discoverKServeBackend(ctx context.Context, c client.Client, namespace string, inferenceServiceName string) (*BackendEndpoint, error) {
	logger := log.FromContext(ctx)

	// Define the GVR for InferenceService
	inferenceServiceGVR := schema.GroupVersionResource{
		Group:    "serving.kserve.io",
		Version:  "v1beta1",
		Resource: "inferenceservices",
	}

	// Get the InferenceService as unstructured
	inferenceService := &unstructured.Unstructured{}
	inferenceService.SetGroupVersionKind(schema.GroupVersionKind{
		Group:   inferenceServiceGVR.Group,
		Version: inferenceServiceGVR.Version,
		Kind:    "InferenceService",
	})

	if err := c.Get(ctx, types.NamespacedName{
		Name:      inferenceServiceName,
		Namespace: namespace,
	}, inferenceService); err != nil {
		logger.Error(err, "Failed to get InferenceService", "name", inferenceServiceName, "namespace", namespace)
		return nil, fmt.Errorf("failed to get InferenceService %s/%s: %w", namespace, inferenceServiceName, err)
	}

	predictorKey := types.NamespacedName{Name: inferenceServiceName + kservePredictorServiceSuffix, Namespace: namespace}
	predictor := &corev1.Service{}
	if err := c.Get(ctx, predictorKey, predictor); err != nil {
		return nil, fmt.Errorf("failed to get KServe predictor Service %s: %w", predictorKey, err)
	}
	port, protocol := kservePredictorPort(predictor)
	if port == 0 {
		return nil, fmt.Errorf("KServe predictor Service %s has no HTTP or HTTPS port", predictorKey)
	}

	// Try to extract URL from status if available
	statusURL, found, err := unstructured.NestedString(inferenceService.Object, "status", "url")
	if err == nil && found && statusURL != "" {
		logger.Info("InferenceService URL", "url", statusURL)
	}

	address := backendServiceFQDN(predictor.Name, predictor.Namespace, clusterDNSDomain())

	endpoint := &BackendEndpoint{
		Address:  address,
		Port:     port,
		Protocol: protocol,
	}

	logger.Info("Discovered KServe backend", "address", address, "port", port, "protocol", protocol)
	return endpoint, nil
}

// kservePredictorPort picks the KServe predictor Service port: the first HTTPS
// port, else the first HTTP port, else the first TCP port whose protocol is
// unknown. Any HTTPS port wins over HTTP, however each protocol was found, so
// a predictor that exposes both keeps using TLS. A port of another declared
// protocol, such as gRPC, or a non-TCP port is never selected. It returns 0
// when no port qualifies.
func kservePredictorPort(service *corev1.Service) (int32, string) {
	var httpPort, fallbackPort int32
	for _, port := range service.Spec.Ports {
		if port.Protocol != "" && port.Protocol != corev1.ProtocolTCP {
			continue
		}
		protocol, _ := kservePortProtocol(port, service.Name)
		switch protocol {
		case "https":
			// Keep using TLS when the predictor exposes both HTTPS and HTTP.
			return port.Port, "https"
		case "http":
			if httpPort == 0 {
				httpPort = port.Port
			}
		case "":
			if fallbackPort == 0 {
				fallbackPort = port.Port
			}
		}
	}
	if httpPort != 0 {
		return httpPort, "http"
	}
	return fallbackPort, "http"
}

// llamaStackServicePort picks the Llama Stack Service port that serves inference traffic. A
// protocol from appProtocol outranks one from the port name, which outranks
// one guessed from a well-known port number, so a port named http wins over a
// metrics port that only looks like HTTPS because it is 8443. Within the same
// kind of evidence HTTPS beats HTTP, and the first TCP port with an unknown
// protocol is the last resort. A port of another declared protocol, such as
// gRPC, or a non-TCP port is never selected. It returns 0 when no port
// qualifies.
func llamaStackServicePort(service *corev1.Service) (int32, string) {
	// Candidates in priority order: declared https, declared http, named https,
	// named http, https by port number, http by port number, unknown. A protocol
	// from appProtocol or the port name outranks one guessed from a well-known
	// port number, so a port named http wins over a metrics port on 8443.
	var candidates [7]int32
	protocols := [7]string{"https", "http", "https", "http", "https", "http", "http"}
	for _, port := range service.Spec.Ports {
		if port.Protocol != "" && port.Protocol != corev1.ProtocolTCP {
			continue
		}
		protocol, declared := kservePortProtocol(port, service.Name)
		rank := -1
		switch protocol {
		case "https":
			rank = 4
		case "http":
			rank = 5
		case "":
			rank = 6
		}
		if rank < 0 {
			continue
		}
		if rank < 6 {
			if declared {
				rank -= 4
			} else if portNamedProtocol(port, service.Name) {
				rank -= 2
			}
		}
		if candidates[rank] == 0 {
			candidates[rank] = port.Port
		}
	}
	for i, port := range candidates {
		if port != 0 {
			return port, protocols[i]
		}
	}
	return 0, "http"
}

// portNamedProtocol reports whether the port name, rather than its number,
// identifies the protocol.
func portNamedProtocol(port corev1.ServicePort, serviceName string) bool {
	if port.Name == serviceName {
		return false
	}
	prefix, _, _ := strings.Cut(port.Name, "-")
	return prefix == "http" || prefix == "https" || prefix == "grpc"
}

// kservePortProtocol returns the protocol of a Service port and whether it is
// declared through appProtocol rather than inferred from the port name or a
// well-known port number.
func kservePortProtocol(port corev1.ServicePort, serviceName string) (string, bool) {
	if protocol := ptr.Deref(port.AppProtocol, ""); protocol != "" {
		return protocol, true
	}
	// KServe uses the Service name for the port when the container declares none.
	if port.Name != serviceName {
		prefix, _, _ := strings.Cut(port.Name, "-")
		switch prefix {
		case "http", "https", "grpc":
			return prefix, false
		}
	}
	switch port.Port {
	case 443, 8443:
		return "https", false
	case 80, 8080:
		return "http", false
	default:
		return "", false
	}
}

// discoverLlamaStackBackend discovers backend from Llama Stack services using labels
func discoverLlamaStackBackend(ctx context.Context, c client.Client, namespace string, discoveryLabels map[string]string) (*BackendEndpoint, error) {
	logger := log.FromContext(ctx)

	// List services matching the labels
	serviceList := &corev1.ServiceList{}
	labelSelector := labels.SelectorFromSet(discoveryLabels)

	err := c.List(ctx, serviceList, &client.ListOptions{
		Namespace:     namespace,
		LabelSelector: labelSelector,
	})
	if err != nil {
		logger.Error(err, "Failed to list services", "namespace", namespace, "labels", discoveryLabels)
		return nil, fmt.Errorf("failed to list services in namespace %s: %w", namespace, err)
	}

	if len(serviceList.Items) == 0 {
		return nil, fmt.Errorf("no services found matching labels %v in namespace %s", discoveryLabels, namespace)
	}

	if len(serviceList.Items) > 1 {
		logger.Info("Multiple services found, using first one", "count", len(serviceList.Items))
	}

	service := serviceList.Items[0]

	// Extract port from service
	if len(service.Spec.Ports) == 0 {
		return nil, fmt.Errorf("service %s has no ports defined", service.Name)
	}

	// Prefer the port that declares HTTP(S) over Spec.Ports order, so a
	// metrics port listed first is not used as the inference endpoint.
	port, protocol := llamaStackServicePort(&service)
	if port == 0 {
		return nil, fmt.Errorf("service %s has no HTTP or HTTPS port", service.Name)
	}
	address := backendServiceFQDN(service.Name, namespace, clusterDNSDomain())

	endpoint := &BackendEndpoint{
		Address:  address,
		Port:     port,
		Protocol: protocol,
	}

	logger.Info("Discovered Llama Stack backend", "address", address, "port", port, "protocol", protocol, "service", service.Name)
	return endpoint, nil
}

// discoverServiceBackend discovers backend from direct service reference
func discoverServiceBackend(ctx context.Context, serviceBackend *vllmv1alpha1.ServiceBackend, defaultNamespace string) (*BackendEndpoint, error) {
	logger := log.FromContext(ctx)

	namespace := serviceBackend.Namespace
	if namespace == "" {
		namespace = defaultNamespace
	}

	address := backendServiceFQDN(serviceBackend.Name, namespace, clusterDNSDomain())

	endpoint := &BackendEndpoint{
		Address:  address,
		Port:     serviceBackend.Port,
		Protocol: "http",
	}

	logger.Info("Configured service backend", "address", address, "port", serviceBackend.Port)
	return endpoint, nil
}

// discoverBackendEndpoint discovers a backend endpoint based on the VLLMEndpointSpec
func discoverBackendEndpoint(ctx context.Context, c client.Client, vllmEndpoint vllmv1alpha1.VLLMEndpointSpec, namespace string) (*BackendEndpoint, error) {
	logger := log.FromContext(ctx)

	var endpoint *BackendEndpoint
	var err error

	switch vllmEndpoint.Backend.Type {
	case "kserve":
		if vllmEndpoint.Backend.InferenceServiceName == "" {
			return nil, fmt.Errorf("inferenceServiceName is required for backend type kserve")
		}
		endpoint, err = discoverKServeBackend(ctx, c, namespace, vllmEndpoint.Backend.InferenceServiceName)

	case "llamastack":
		if len(vllmEndpoint.Backend.DiscoveryLabels) == 0 {
			return nil, fmt.Errorf("discoveryLabels are required for backend type llamastack")
		}
		endpoint, err = discoverLlamaStackBackend(ctx, c, namespace, vllmEndpoint.Backend.DiscoveryLabels)

	case "service":
		if vllmEndpoint.Backend.Service == nil {
			return nil, fmt.Errorf("service configuration is required for backend type service")
		}
		endpoint, err = discoverServiceBackend(ctx, vllmEndpoint.Backend.Service, namespace)

	default:
		return nil, fmt.Errorf("unknown backend type: %s", vllmEndpoint.Backend.Type)
	}

	if err != nil {
		return nil, err
	}

	// Set name and weight from VLLMEndpointSpec
	endpoint.Name = vllmEndpoint.Name
	endpoint.Weight = ptr.Deref(vllmEndpoint.Weight, 1)
	if endpoint.Weight == 0 {
		endpoint.Weight = 1
	}

	logger.Info("Discovered backend endpoint", "name", endpoint.Name, "address", endpoint.Address, "port", endpoint.Port, "weight", endpoint.Weight)
	return endpoint, nil
}

// discoverVLLMBackends discovers Kubernetes backends and returns the backend
// refs plus model metadata used to render canonical providers.models[].backend_refs
// and routing.modelCards.
func discoverVLLMBackends(ctx context.Context, c client.Client, vllmEndpoints []vllmv1alpha1.VLLMEndpointSpec, namespace string) (map[string]DiscoveredProviderModel, error) {
	logger := log.FromContext(ctx)

	if len(vllmEndpoints) == 0 {
		return nil, nil
	}

	models := make(map[string]DiscoveredProviderModel)

	for _, vllmEndpoint := range vllmEndpoints {
		endpoint, err := discoverBackendEndpoint(ctx, c, vllmEndpoint, namespace)
		if err != nil {
			logger.Error(err, "Failed to discover backend endpoint", "name", vllmEndpoint.Name)
			// Continue with other endpoints instead of failing completely
			continue
		}
		if vllmEndpoint.Model == "" {
			continue
		}
		modelConfig, err := mergeDiscoveredProviderModel(models[vllmEndpoint.Model], vllmEndpoint, endpoint)
		if err != nil {
			return nil, err
		}
		models[vllmEndpoint.Model] = modelConfig
	}

	if len(models) == 0 {
		logger.Info("No backend endpoints discovered")
		return nil, nil
	}

	logger.Info("Generated discovered backend refs", "count", len(models))
	return models, nil
}

func mergeDiscoveredProviderModel(
	existing DiscoveredProviderModel,
	spec vllmv1alpha1.VLLMEndpointSpec,
	endpoint *BackendEndpoint,
) (DiscoveredProviderModel, error) {
	catalog, err := mergeDiscoveredCatalog(existing.Catalog, spec.Catalog, spec.Model)
	if err != nil {
		return existing, err
	}
	reasoning, err := mergeDiscoveredReasoning(existing.Reasoning, spec.Reasoning, spec.Model)
	if err != nil {
		return existing, err
	}
	existing.Catalog = catalog
	existing.Reasoning = reasoning
	existing.BackendRefs = append(existing.BackendRefs, routerconfig.CanonicalBackendRef{
		Name:     endpoint.Name,
		Endpoint: fmt.Sprintf("%s:%d", endpoint.Address, endpoint.Port),
		Protocol: endpoint.Protocol,
		Weight:   endpoint.Weight,
		Provider: "vllm",
	})
	existing.LoRAs = mergeDiscoveredLoRAs(existing.LoRAs, spec.LoRAs)
	return existing, nil
}

func mergeDiscoveredCatalog(existing, incoming, model string) (string, error) {
	if existing != "" && incoming != "" && existing != incoming {
		return "", fmt.Errorf("model %q declares conflicting catalog identities %q and %q", model, existing, incoming)
	}
	if existing != "" {
		return existing, nil
	}
	return incoming, nil
}

func mergeDiscoveredReasoning(
	existing *routerconfig.CanonicalReasoning,
	incoming *vllmv1alpha1.ModelReasoningSpec,
	model string,
) (*routerconfig.CanonicalReasoning, error) {
	candidate := canonicalReasoning(incoming)
	if existing != nil && candidate != nil && !sameCanonicalReasoning(existing, candidate) {
		return nil, fmt.Errorf("model %q declares conflicting reasoning behavior", model)
	}
	if existing != nil {
		return existing, nil
	}
	return candidate, nil
}

func canonicalReasoning(spec *vllmv1alpha1.ModelReasoningSpec) *routerconfig.CanonicalReasoning {
	if spec == nil {
		return nil
	}
	return &routerconfig.CanonicalReasoning{
		Family: spec.Family, Type: spec.Type, Parameter: spec.Parameter,
		ActivationParameter: spec.ActivationParameter,
		EffortFlags:         maps.Clone(spec.EffortFlags),
		Levels:              append([]string(nil), spec.Levels...), Default: spec.Default,
		Modes: append([]string(nil), spec.Modes...), DefaultMode: spec.DefaultMode,
		Disabled: spec.Disabled,
	}
}

func sameCanonicalReasoning(left, right *routerconfig.CanonicalReasoning) bool {
	if left == nil || right == nil {
		return left == right
	}
	return sameCanonicalReasoningScalars(left, right) &&
		maps.Equal(left.EffortFlags, right.EffortFlags) &&
		slices.Equal(left.Levels, right.Levels) &&
		slices.Equal(left.Modes, right.Modes)
}

func sameCanonicalReasoningScalars(left, right *routerconfig.CanonicalReasoning) bool {
	return left.Family == right.Family &&
		left.Type == right.Type &&
		left.Parameter == right.Parameter &&
		left.ActivationParameter == right.ActivationParameter &&
		left.Default == right.Default &&
		left.DefaultMode == right.DefaultMode &&
		left.Disabled == right.Disabled
}

func mergeDiscoveredLoRAs(existing []vllmv1alpha1.LoRAAdapterSpec, incoming []vllmv1alpha1.LoRAAdapterSpec) []vllmv1alpha1.LoRAAdapterSpec {
	if len(incoming) == 0 {
		return existing
	}

	merged := append([]vllmv1alpha1.LoRAAdapterSpec(nil), existing...)
	seen := make(map[string]struct{}, len(merged))
	for _, adapter := range merged {
		seen[adapter.Name] = struct{}{}
	}
	for _, adapter := range incoming {
		if _, ok := seen[adapter.Name]; ok {
			continue
		}
		merged = append(merged, adapter)
		seen[adapter.Name] = struct{}{}
	}
	return merged
}
