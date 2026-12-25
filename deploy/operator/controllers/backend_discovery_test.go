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
	"os"
	"path/filepath"
	"slices"
	"testing"

	"gopkg.in/yaml.v3"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
	routerconfig "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func TestGenerateConfigYAMLUsesKServePredictorService(t *testing.T) {
	for _, tc := range []struct {
		name                 string
		inferenceServiceName string
		ports                []corev1.ServicePort
		wantEndpoint         string
		wantProtocol         string
	}{
		{
			name: "standard HTTP Service",
			ports: []corev1.ServicePort{{
				Name: "inference-model-predictor", Protocol: corev1.ProtocolTCP, Port: 80,
				TargetPort: intstr.FromInt32(8080),
			}},
			wantEndpoint: "inference-model-predictor.test.svc.cluster.local:80",
			wantProtocol: "http",
		},
		{
			name:                 "standard HTTP Service for an InferenceService named https-model",
			inferenceServiceName: "https-model",
			ports: []corev1.ServicePort{{
				Name: "https-model-predictor", Protocol: corev1.ProtocolTCP, Port: 80,
				TargetPort: intstr.FromInt32(8080),
			}},
			wantEndpoint: "https-model-predictor.test.svc.cluster.local:80",
			wantProtocol: "http",
		},
		{
			name:                 "standard HTTP Service for an InferenceService named grpc-model",
			inferenceServiceName: "grpc-model",
			ports: []corev1.ServicePort{{
				Name: "grpc-model-predictor", Protocol: corev1.ProtocolTCP, Port: 80,
				TargetPort: intstr.FromInt32(8080),
			}},
			wantEndpoint: "grpc-model-predictor.test.svc.cluster.local:80",
			wantProtocol: "http",
		},
		{
			name: "legacy TLS port alongside HTTP",
			ports: []corev1.ServicePort{
				{Name: "http", Port: 80},
				{Name: "tls", Port: 8443},
			},
			wantEndpoint: "inference-model-predictor.test.svc.cluster.local:8443",
			wantProtocol: "https",
		},
		{
			name:         "TLS on a custom named port",
			ports:        []corev1.ServicePort{{Name: "https-inference", Port: 9443}},
			wantEndpoint: "inference-model-predictor.test.svc.cluster.local:9443",
			wantProtocol: "https",
		},
		{
			name:         "declared HTTPS on a custom Service port",
			ports:        []corev1.ServicePort{{Name: "predictor", AppProtocol: ptr.To("https"), Port: 4443}},
			wantEndpoint: "inference-model-predictor.test.svc.cluster.local:4443",
			wantProtocol: "https",
		},
		{
			name:         "declared HTTP on a conventional TLS port",
			ports:        []corev1.ServicePort{{Name: "https", AppProtocol: ptr.To("http"), Port: 8443}},
			wantEndpoint: "inference-model-predictor.test.svc.cluster.local:8443",
			wantProtocol: "http",
		},
		{
			name: "HTTPS named port keeps TLS over a declared HTTP port",
			ports: []corev1.ServicePort{
				{Name: "http", Protocol: corev1.ProtocolTCP, Port: 80, AppProtocol: ptr.To("http")},
				{Name: "https", Protocol: corev1.ProtocolTCP, Port: 8443},
			},
			wantEndpoint: "inference-model-predictor.test.svc.cluster.local:8443",
			wantProtocol: "https",
		},
		{
			name: "HTTP after other protocols",
			ports: []corev1.ServicePort{
				{Name: "dns", Protocol: corev1.ProtocolUDP, Port: 443},
				{Name: "grpc", AppProtocol: ptr.To("kubernetes.io/h2c"), Port: 8443},
				{Name: "predictor", Port: 8181},
			},
			wantEndpoint: "inference-model-predictor.test.svc.cluster.local:8181",
			wantProtocol: "http",
		},
		{
			name:  "no HTTP port",
			ports: []corev1.ServicePort{{Name: "grpc", AppProtocol: ptr.To("kubernetes.io/h2c"), Port: 80}},
		},
		{name: "predictor Service only in another namespace"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			name := tc.inferenceServiceName
			if name == "" {
				name = "inference-model"
			}
			testKServePredictorConfig(t, name, tc.ports, tc.wantEndpoint, tc.wantProtocol)
		})
	}
}

func testKServePredictorConfig(t *testing.T, inferenceServiceName string, ports []corev1.ServicePort, wantEndpoint, wantProtocol string) {
	t.Helper()

	isvc := &unstructured.Unstructured{Object: map[string]interface{}{
		"apiVersion": "serving.kserve.io/v1beta1",
		"kind":       "InferenceService",
		"metadata":   map[string]interface{}{"name": inferenceServiceName, "namespace": "test"},
		"status":     map[string]interface{}{"url": "https://inference-model.example.test"},
	}}
	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{Name: "test-router", Namespace: "test"},
		Spec: vllmv1alpha1.SemanticRouterSpec{VLLMEndpoints: []vllmv1alpha1.VLLMEndpointSpec{{
			Name: "predictor", Model: "inference-model",
			Backend: vllmv1alpha1.VLLMBackend{Type: "kserve", InferenceServiceName: isvc.GetName()},
		}}},
	}
	predictorName := inferenceServiceName + "-predictor"
	otherNamespacePredictor := &corev1.Service{
		ObjectMeta: metav1.ObjectMeta{Name: predictorName, Namespace: "other"},
		Spec:       corev1.ServiceSpec{Ports: []corev1.ServicePort{{Name: "https", Port: 443}}},
	}
	clientBuilder := fake.NewClientBuilder().WithObjects(isvc, otherNamespacePredictor)
	if ports != nil {
		clientBuilder.WithObjects(&corev1.Service{
			ObjectMeta: metav1.ObjectMeta{Name: predictorName, Namespace: "test"},
			Spec:       corev1.ServiceSpec{Ports: ports},
		})
	}
	r := &SemanticRouterReconciler{Client: clientBuilder.Build()}
	configYAML, err := r.generateConfigYAML(t.Context(), sr)
	if err != nil {
		t.Fatal(err)
	}
	var config routerconfig.CanonicalConfig
	if err := yaml.Unmarshal([]byte(configYAML), &config); err != nil {
		t.Fatal(err)
	}
	models := config.Providers.Models
	if wantEndpoint == "" {
		if len(models) != 0 {
			t.Fatalf("expected discovery to omit the model, got %+v", models)
		}
		return
	}
	if len(models) != 1 || len(models[0].BackendRefs) != 1 {
		t.Fatalf("expected one discovered backend, got %+v", models)
	}
	ref := models[0].BackendRefs[0]
	if ref.Endpoint != wantEndpoint || ref.Protocol != wantProtocol {
		t.Errorf("expected %s://%s, got %s://%s", wantProtocol, wantEndpoint, ref.Protocol, ref.Endpoint)
	}
}

func TestClusterDNSDomainDefaultsToClusterLocal(t *testing.T) {
	// A missing resolv.conf (or one without usable search entries) must fall
	// back to the default Kubernetes cluster domain.
	got := clusterDNSDomainFromFile(filepath.Join(t.TempDir(), "resolv.conf"))
	if got != "cluster.local" {
		t.Fatalf("expected default cluster domain %q, got %q", "cluster.local", got)
	}
}

func TestClusterDNSDomainFromSearchEntry(t *testing.T) {
	// Kubernetes renders search entries as "<namespace>.svc.<cluster-domain>";
	// the operator must pick the custom domain, not assume cluster.local.
	file := filepath.Join(t.TempDir(), "resolv.conf")
	contents := "nameserver 10.96.0.10\nsearch custom-ns.svc.my.corp my.corp\noptions ndots:5\n"
	if err := os.WriteFile(file, []byte(contents), 0o644); err != nil {
		t.Fatalf("failed to write resolv.conf fixture: %v", err)
	}
	if got := clusterDNSDomainFromFile(file); got != "my.corp" {
		t.Fatalf("expected custom domain %q, got %q", "my.corp", got)
	}
}

func TestBackendServiceFQDNIncludesSvcLabel(t *testing.T) {
	// Regression test: generated backend addresses must keep the ".svc." DNS
	// label for both the default and custom cluster domains.
	testCases := []struct {
		name      string
		service   string
		namespace string
		domain    string
		want      string
	}{
		{
			name:      "default domain",
			service:   "qwen3-svc",
			namespace: "default",
			domain:    "cluster.local",
			want:      "qwen3-svc.default.svc.cluster.local",
		},
		{
			name:      "custom domain",
			service:   "model-server",
			namespace: "custom-ns",
			domain:    "my.corp",
			want:      "model-server.custom-ns.svc.my.corp",
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			if got := backendServiceFQDN(tc.service, tc.namespace, tc.domain); got != tc.want {
				t.Fatalf("backendServiceFQDN(%q, %q, %q) = %q, want %q",
					tc.service, tc.namespace, tc.domain, got, tc.want)
			}
		})
	}
}

func TestDiscoverLlamaStackBackendSelectsInferencePort(t *testing.T) {
	metrics := corev1.ServicePort{Name: "metrics", Protocol: corev1.ProtocolTCP, Port: 9090}
	httpPort := corev1.ServicePort{Name: "http", Protocol: corev1.ProtocolTCP, Port: 8321, AppProtocol: ptr.To("http")}
	tests := map[string]struct {
		ports        []corev1.ServicePort
		wantPort     int32
		wantProtocol string
	}{
		"metrics port listed first": {ports: []corev1.ServicePort{metrics, httpPort}, wantPort: 8321, wantProtocol: "http"},
		"http port listed first":    {ports: []corev1.ServicePort{httpPort, metrics}, wantPort: 8321, wantProtocol: "http"},
		"http port only":            {ports: []corev1.ServicePort{httpPort}, wantPort: 8321, wantProtocol: "http"},
		"http named port without appProtocol": {
			ports:        []corev1.ServicePort{metrics, {Name: "http-api", Port: 8321}},
			wantPort:     8321,
			wantProtocol: "http",
		},
		"https port preferred": {
			ports:        []corev1.ServicePort{metrics, {Name: "http", Port: 8321}, {Name: "https", Port: 8443}},
			wantPort:     8443,
			wantProtocol: "https",
		},
		"appProtocol http beats https inferred from the port name": {
			ports:        []corev1.ServicePort{metrics, httpPort, {Name: "https", Port: 8443}},
			wantPort:     8321,
			wantProtocol: "http",
		},
		"udp port skipped": {
			ports:        []corev1.ServicePort{{Name: "dns", Protocol: corev1.ProtocolUDP, Port: 53}, {Name: "api", Port: 8321}},
			wantPort:     8321,
			wantProtocol: "http",
		},
		"unnamed single port": {ports: []corev1.ServicePort{{Port: 8321}}, wantPort: 8321, wantProtocol: "http"},
		"named http beats https inferred from 8443": {
			ports:        []corev1.ServicePort{{Name: "http", Port: 8321}, {Name: "metrics", Port: 8443}},
			wantPort:     8321,
			wantProtocol: "http",
		},
		"named http beats https inferred from 8443 listed first": {
			ports:        []corev1.ServicePort{{Name: "metrics", Port: 8443}, {Name: "http", Port: 8321}},
			wantPort:     8321,
			wantProtocol: "http",
		},
		"declared http beats https inferred from 8443": {
			ports:        []corev1.ServicePort{httpPort, {Name: "metrics", Port: 8443}},
			wantPort:     8321,
			wantProtocol: "http",
		},
		"declared http beats https inferred from 8443 listed first": {
			ports:        []corev1.ServicePort{{Name: "metrics", Port: 8443}, httpPort},
			wantPort:     8321,
			wantProtocol: "http",
		},
		"declared https beats declared http": {
			ports:        []corev1.ServicePort{httpPort, {Name: "api", Port: 9443, AppProtocol: ptr.To("https")}},
			wantPort:     9443,
			wantProtocol: "https",
		},
		"inferred https used when nothing is declared": {
			ports:        []corev1.ServicePort{metrics, {Name: "api", Port: 8443}},
			wantPort:     8443,
			wantProtocol: "https",
		},
	}
	for name, tc := range tests {
		t.Run(name, func(t *testing.T) {
			service := &corev1.Service{
				ObjectMeta: metav1.ObjectMeta{Name: "llama-stack", Namespace: "models", Labels: map[string]string{"app": "llama-stack-fixture"}},
				Spec:       corev1.ServiceSpec{Ports: tc.ports},
			}
			c := fake.NewClientBuilder().WithObjects(service).Build()
			endpoint, err := discoverLlamaStackBackend(t.Context(), c, "models", map[string]string{"app": "llama-stack-fixture"})
			if err != nil {
				t.Fatal(err)
			}
			if endpoint.Port != tc.wantPort || endpoint.Protocol != tc.wantProtocol {
				t.Errorf("expected %s port %d, got %s port %d", tc.wantProtocol, tc.wantPort, endpoint.Protocol, endpoint.Port)
			}
		})
	}
}

func TestDiscoverLlamaStackBackendIgnoresPortOrder(t *testing.T) {
	declaredHTTP := ptr.To("http")
	tests := map[string]struct {
		ports    []corev1.ServicePort
		wantPort int32
	}{
		"default port beats a guess from the port number": {
			ports:    []corev1.ServicePort{{Name: "api", Port: 8321}, {Name: "admin", Port: 8080}},
			wantPort: 8321,
		},
		"default port beats a metrics port on 8080": {
			ports:    []corev1.ServicePort{{Name: "api", Port: 8321}, {Name: "metrics", Port: 8080}},
			wantPort: 8321,
		},
		"only the metrics port declares http": {
			ports:    []corev1.ServicePort{{Name: "http", Port: 8321}, {Name: "metrics", Port: 9090, AppProtocol: declaredHTTP}},
			wantPort: 8321,
		},
		"both ports declare http": {
			ports:    []corev1.ServicePort{{Name: "http", Port: 8321, AppProtocol: declaredHTTP}, {Name: "metrics", Port: 9090, AppProtocol: declaredHTTP}},
			wantPort: 8321,
		},
		"metrics port named with a protocol prefix": {
			ports:    []corev1.ServicePort{{Name: "api", Port: 5000}, {Name: "http-metrics", Port: 9090, AppProtocol: declaredHTTP}},
			wantPort: 5000,
		},
		"declared http beats the default port": {
			ports:    []corev1.ServicePort{{Name: "admin", Port: 8321}, {Name: "api", Port: 5000, AppProtocol: declaredHTTP}},
			wantPort: 5000,
		},
	}
	for name, tc := range tests {
		reversed := slices.Clone(tc.ports)
		slices.Reverse(reversed)
		for order, ports := range map[string][]corev1.ServicePort{"listed": tc.ports, "reversed": reversed} {
			t.Run(name+"/"+order, func(t *testing.T) {
				port, protocol := llamaStackServicePort(&corev1.Service{
					ObjectMeta: metav1.ObjectMeta{Name: "llama-stack"},
					Spec:       corev1.ServiceSpec{Ports: ports},
				})
				if port != tc.wantPort || protocol != "http" {
					t.Errorf("expected http port %d, got %s port %d", tc.wantPort, protocol, port)
				}
			})
		}
	}
}

func TestLlamaStackServicePortUsesMetricsPortAsLastResort(t *testing.T) {
	port, protocol := llamaStackServicePort(&corev1.Service{
		ObjectMeta: metav1.ObjectMeta{Name: "llama-stack"},
		Spec:       corev1.ServiceSpec{Ports: []corev1.ServicePort{{Name: "metrics", Port: 9090}}},
	})
	if port != 9090 || protocol != "http" {
		t.Errorf("expected http port 9090, got %s port %d", protocol, port)
	}
}

func TestDiscoverLlamaStackBackendRejectsServiceWithoutTCPPort(t *testing.T) {
	service := &corev1.Service{
		ObjectMeta: metav1.ObjectMeta{Name: "llama-stack", Namespace: "models", Labels: map[string]string{"app": "llama-stack-fixture"}},
		Spec:       corev1.ServiceSpec{Ports: []corev1.ServicePort{{Name: "dns", Protocol: corev1.ProtocolUDP, Port: 53}}},
	}
	c := fake.NewClientBuilder().WithObjects(service).Build()
	if _, err := discoverLlamaStackBackend(t.Context(), c, "models", map[string]string{"app": "llama-stack-fixture"}); err == nil {
		t.Fatal("expected an error for a Service without a TCP port")
	}
}
