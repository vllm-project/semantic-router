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
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/client-go/kubernetes/scheme"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
	routerconfig "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func TestDiscoverVLLMBackendsAggregatesFailures(t *testing.T) {
	s := backendDiscoveryTestScheme(t)
	r := &SemanticRouterReconciler{Client: fake.NewClientBuilder().WithScheme(s).Build()}

	models, err := discoverVLLMBackends(context.Background(), r.Client, []vllmv1alpha1.VLLMEndpointSpec{
		{
			Name:  "missing-kserve",
			Model: "llama-3",
			Backend: vllmv1alpha1.VLLMBackend{
				Type:                 "kserve",
				InferenceServiceName: "missing-isvc",
			},
		},
		{
			Name:  "missing-llamastack",
			Model: "llama-3",
			Backend: vllmv1alpha1.VLLMBackend{
				Type:            "llamastack",
				DiscoveryLabels: map[string]string{"app": "llama-stack"},
			},
		},
	}, "default")
	if models != nil {
		t.Fatalf("failed discovery returned models: %#v", models)
	}

	var discoveryErr *backendDiscoveryError
	if !errors.As(err, &discoveryErr) {
		t.Fatalf("discoverVLLMBackends() error = %v, want backendDiscoveryError", err)
	}
	if len(discoveryErr.Failures) != 2 {
		t.Fatalf("discovery failures = %#v, want two failures", discoveryErr.Failures)
	}
	for _, name := range []string{"missing-kserve", "missing-llamastack"} {
		if !strings.Contains(err.Error(), name) {
			t.Fatalf("discovery error %q does not name %q", err, name)
		}
	}
}

func TestDiscoverVLLMBackendsRejectsPartialFailure(t *testing.T) {
	s := backendDiscoveryTestScheme(t)
	r := &SemanticRouterReconciler{Client: fake.NewClientBuilder().WithScheme(s).Build()}

	models, err := discoverVLLMBackends(context.Background(), r.Client, []vllmv1alpha1.VLLMEndpointSpec{
		{
			Name:  "available-service",
			Model: "available-model",
			Backend: vllmv1alpha1.VLLMBackend{
				Type: "service",
				Service: &vllmv1alpha1.ServiceBackend{
					Name: "model-service",
					Port: 8000,
				},
			},
		},
		{
			Name:  "missing-kserve",
			Model: "missing-model",
			Backend: vllmv1alpha1.VLLMBackend{
				Type:                 "kserve",
				InferenceServiceName: "missing-isvc",
			},
		},
	}, "default")
	if models != nil {
		t.Fatalf("partial failure returned models: %#v", models)
	}
	var discoveryErr *backendDiscoveryError
	if !errors.As(err, &discoveryErr) {
		t.Fatalf("discoverVLLMBackends() error = %v, want backendDiscoveryError", err)
	}
}

func TestReconcileConfigMapPreservesLastGoodConfigOnDiscoveryFailure(t *testing.T) {
	s := backendDiscoveryTestScheme(t)
	sr := backendDiscoveryTestRouter()
	previous := &corev1.ConfigMap{
		ObjectMeta: metav1.ObjectMeta{Name: "router-config", Namespace: "default"},
		Data: map[string]string{
			"config.yaml":   "previous-config",
			"tools_db.json": "[]",
		},
	}
	r := &SemanticRouterReconciler{
		Client: fake.NewClientBuilder().WithScheme(s).WithObjects(sr, previous).Build(),
		Scheme: s,
	}

	if err := r.reconcileConfigMap(context.Background(), sr); err == nil {
		t.Fatal("reconcileConfigMap() succeeded despite a missing discovered backend")
	}

	got := &corev1.ConfigMap{}
	if err := r.Get(context.Background(), client.ObjectKeyFromObject(previous), got); err != nil {
		t.Fatal(err)
	}
	if got.Data["config.yaml"] != "previous-config" || got.Data["tools_db.json"] != "[]" {
		t.Fatalf("previous ConfigMap was changed: %#v", got.Data)
	}
}

func TestReconcileConfigMapRecoversWhenKServeAppears(t *testing.T) {
	s := backendDiscoveryTestScheme(t)
	sr := backendDiscoveryTestRouter()
	r := &SemanticRouterReconciler{
		Client: fake.NewClientBuilder().WithScheme(s).WithObjects(sr).Build(),
		Scheme: s,
	}
	ctx := context.Background()

	if err := r.reconcileConfigMap(ctx, sr); err == nil {
		t.Fatal("initial reconcileConfigMap() succeeded without the KServe resource")
	}

	inferenceService := &unstructured.Unstructured{}
	inferenceService.SetGroupVersionKind(schema.GroupVersionKind{
		Group: "serving.kserve.io", Version: "v1beta1", Kind: "InferenceService",
	})
	inferenceService.SetName("missing-isvc")
	inferenceService.SetNamespace("default")
	if err := r.Create(ctx, inferenceService); err != nil {
		t.Fatal(err)
	}
	predictor := &corev1.Service{
		ObjectMeta: metav1.ObjectMeta{Name: "missing-isvc-predictor", Namespace: "default"},
		Spec:       corev1.ServiceSpec{Ports: []corev1.ServicePort{{Name: "http", Port: 80}}},
	}
	if err := r.Create(ctx, predictor); err != nil {
		t.Fatal(err)
	}

	if err := r.reconcileConfigMap(ctx, sr); err != nil {
		t.Fatalf("reconcileConfigMap() after dependency recovery failed: %v", err)
	}
	cm := &corev1.ConfigMap{}
	if err := r.Get(ctx, client.ObjectKey{Name: "router-config", Namespace: "default"}, cm); err != nil {
		t.Fatal(err)
	}
	parsed, err := routerconfig.ParseYAMLBytes([]byte(cm.Data["config.yaml"]))
	if err != nil {
		t.Fatalf("recovered config is not valid Router config: %v", err)
	}
	if parsed.DefaultModel != "llama-3" || len(parsed.GetEndpointsForModel("llama-3")) != 1 {
		t.Fatalf("recovered config default=%q endpoints=%#v", parsed.DefaultModel, parsed.GetEndpointsForModel("llama-3"))
	}
}

func TestBackendDiscoveryStatusIsReportedAndCleared(t *testing.T) {
	s := backendDiscoveryTestScheme(t)
	sr := backendDiscoveryTestRouter()
	r := &SemanticRouterReconciler{
		Client: fake.NewClientBuilder().WithScheme(s).WithObjects(sr).WithStatusSubresource(sr).Build(),
		Scheme: s,
	}
	discoveryErr := &backendDiscoveryError{Failures: []backendDiscoveryFailure{{
		EndpointName: "missing-kserve",
		Dependency:   "InferenceService default/missing-isvc",
		Err:          errors.New("not found"),
	}}}

	if err := r.updateBackendDiscoveryStatus(context.Background(), sr, discoveryErr); err != nil {
		t.Fatal(err)
	}
	got := &vllmv1alpha1.SemanticRouter{}
	if err := r.Get(context.Background(), client.ObjectKeyFromObject(sr), got); err != nil {
		t.Fatal(err)
	}
	condition := meta.FindStatusCondition(got.Status.Conditions, typeDegradedSemanticRouter)
	if condition == nil || condition.Status != metav1.ConditionTrue || condition.Reason != "BackendDiscoveryFailed" ||
		!strings.Contains(condition.Message, "InferenceService default/missing-isvc") || got.Status.Phase != "Degraded" {
		t.Fatalf("unexpected degraded status: %+v", got.Status)
	}

	deployment := &appsv1.Deployment{
		ObjectMeta: metav1.ObjectMeta{Name: sr.Name, Namespace: sr.Namespace},
		Status:     appsv1.DeploymentStatus{Replicas: 1, ReadyReplicas: 1},
	}
	if err := r.Create(context.Background(), deployment); err != nil {
		t.Fatal(err)
	}
	base := got.DeepCopy()
	if err := r.updateStatus(context.Background(), got, base); err != nil {
		t.Fatal(err)
	}
	if err := r.Get(context.Background(), client.ObjectKeyFromObject(sr), got); err != nil {
		t.Fatal(err)
	}
	if meta.FindStatusCondition(got.Status.Conditions, typeDegradedSemanticRouter) != nil {
		t.Fatalf("degraded condition survived successful status update: %+v", got.Status)
	}
}

func TestBackendDiscoveryStatusIgnoresStaleGeneration(t *testing.T) {
	s := backendDiscoveryTestScheme(t)
	sr := backendDiscoveryTestRouter()
	sr.Generation = 1
	r := &SemanticRouterReconciler{
		Client: fake.NewClientBuilder().WithScheme(s).WithObjects(sr).WithStatusSubresource(sr).Build(),
		Scheme: s,
	}
	current := &vllmv1alpha1.SemanticRouter{}
	if err := r.Get(context.Background(), client.ObjectKeyFromObject(sr), current); err != nil {
		t.Fatal(err)
	}
	current.Generation = 2
	if err := r.Update(context.Background(), current); err != nil {
		t.Fatal(err)
	}

	discoveryErr := &backendDiscoveryError{Failures: []backendDiscoveryFailure{{
		EndpointName: "missing-kserve",
		Dependency:   "InferenceService default/missing-isvc",
		Err:          errors.New("not found"),
	}}}
	if err := r.updateBackendDiscoveryStatus(context.Background(), sr, discoveryErr); err != nil {
		t.Fatal(err)
	}

	got := &vllmv1alpha1.SemanticRouter{}
	if err := r.Get(context.Background(), client.ObjectKeyFromObject(sr), got); err != nil {
		t.Fatal(err)
	}
	if len(got.Status.Conditions) != 0 || got.Status.ObservedGeneration != 0 || got.Status.Phase != "" {
		t.Fatalf("stale discovery result changed newer status: %+v", got.Status)
	}
}

func backendDiscoveryTestScheme(t *testing.T) *runtime.Scheme {
	t.Helper()
	s := runtime.NewScheme()
	if err := scheme.AddToScheme(s); err != nil {
		t.Fatal(err)
	}
	if err := vllmv1alpha1.AddToScheme(s); err != nil {
		t.Fatal(err)
	}
	return s
}

func backendDiscoveryTestRouter() *vllmv1alpha1.SemanticRouter {
	return &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{Name: "router", Namespace: "default"},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			VLLMEndpoints: []vllmv1alpha1.VLLMEndpointSpec{{
				Name:  "missing-kserve",
				Model: "llama-3",
				Backend: vllmv1alpha1.VLLMBackend{
					Type:                 "kserve",
					InferenceServiceName: "missing-isvc",
				},
			}},
		},
	}
}

func TestGenerateConfigYAMLUsesKServePredictorService(t *testing.T) {
	for _, tc := range []struct {
		name                 string
		inferenceServiceName string
		ports                []corev1.ServicePort
		wantEndpoint         string
		wantProtocol         string
		wantErr              bool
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
			name:    "no HTTP port",
			ports:   []corev1.ServicePort{{Name: "grpc", AppProtocol: ptr.To("kubernetes.io/h2c"), Port: 80}},
			wantErr: true,
		},
		{name: "predictor Service only in another namespace", wantErr: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			name := tc.inferenceServiceName
			if name == "" {
				name = "inference-model"
			}
			testKServePredictorConfig(t, name, tc.ports, tc.wantEndpoint, tc.wantProtocol, tc.wantErr)
		})
	}
}

func testKServePredictorConfig(t *testing.T, inferenceServiceName string, ports []corev1.ServicePort, wantEndpoint, wantProtocol string, wantErr bool) {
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
	if wantErr {
		if err == nil {
			t.Fatal("expected config generation to fail for an unavailable KServe predictor")
		}
		return
	}
	if err != nil {
		t.Fatal(err)
	}
	var config routerconfig.CanonicalConfig
	if err := yaml.Unmarshal([]byte(configYAML), &config); err != nil {
		t.Fatal(err)
	}
	models := config.Providers.Models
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
