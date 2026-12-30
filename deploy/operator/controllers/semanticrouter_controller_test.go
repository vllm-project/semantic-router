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
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
	appsv1 "k8s.io/api/apps/v1"
	autoscalingv2 "k8s.io/api/autoscaling/v2"
	corev1 "k8s.io/api/core/v1"
	networkingv1 "k8s.io/api/networking/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/client-go/kubernetes/scheme"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"
	"sigs.k8s.io/controller-runtime/pkg/reconcile"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
	routerconfig "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func TestGenerateConfigYAMLIncludesBackendTargetAndLoRACatalog(t *testing.T) {
	s := runtime.NewScheme()
	_ = scheme.AddToScheme(s)
	_ = vllmv1alpha1.AddToScheme(s)

	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "test-router",
			Namespace: "default",
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			VLLMEndpoints: []vllmv1alpha1.VLLMEndpointSpec{
				{
					Name:  "qwen3-primary",
					Model: "qwen3-32b",
					Reasoning: &vllmv1alpha1.ModelReasoningSpec{
						Family: "qwen3",
					},
					LoRAs: []vllmv1alpha1.LoRAAdapterSpec{
						{
							Name:        "computer-science-expert",
							Description: "Adapter for advanced computer science prompts",
						},
					},
					Backend: vllmv1alpha1.VLLMBackend{
						Type: "service",
						Service: &vllmv1alpha1.ServiceBackend{
							Name: "qwen3-svc",
							Port: 8000,
						},
					},
					Weight: ptr.To(100),
				},
			},
		},
	}

	cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr).Build()
	r := &SemanticRouterReconciler{
		Client: cl,
		Scheme: s,
	}

	configYAML, err := r.generateConfigYAML(context.Background(), sr)
	if err != nil {
		t.Fatalf("generateConfigYAML failed: %v", err)
	}

	var parsed routerconfig.CanonicalConfig
	if err := yaml.Unmarshal([]byte(configYAML), &parsed); err != nil {
		t.Fatalf("failed to parse generated YAML: %v", err)
	}

	if len(parsed.Providers.Models) != 1 {
		t.Fatalf("expected one generated provider model, got %#v", parsed.Providers.Models)
	}
	assertGeneratedBackendTarget(t, parsed)

	modelCard := parsed.Providers.Models[0]
	if len(modelCard.LoRAs) != 1 {
		t.Fatalf("expected one generated LoRA adapter, got %#v", modelCard.LoRAs)
	}
	lora := modelCard.LoRAs[0]
	if lora.Name != "computer-science-expert" {
		t.Fatalf("unexpected LoRA name: %#v", lora)
	}
	if lora.Description != "Adapter for advanced computer science prompts" {
		t.Fatalf("unexpected LoRA description: %#v", lora)
	}
}

func assertGeneratedBackendTarget(t *testing.T, parsed routerconfig.CanonicalConfig) {
	t.Helper()

	if len(parsed.Providers.Models) != 1 {
		t.Fatalf("expected one generated provider model, got %#v", parsed.Providers.Models)
	}
	providerModel := parsed.Providers.Models[0]
	if providerModel.Name != "qwen3-32b" {
		t.Fatalf("unexpected provider model name: %#v", providerModel)
	}
	if len(providerModel.BackendRefs) != 1 {
		t.Fatalf("expected one generated backend ref, got %#v", providerModel.BackendRefs)
	}
	backendRef := providerModel.BackendRefs[0]
	if backendRef.Name != "qwen3-primary" ||
		backendRef.Endpoint != "qwen3-svc.default.svc.cluster.local:8000" ||
		backendRef.Protocol != "http" || backendRef.Weight != 100 || backendRef.Provider != "vllm" {
		t.Fatalf("unexpected generated backend ref: %#v", backendRef)
	}
	if providerModel.Reasoning == nil || providerModel.Reasoning.Family != "qwen3" {
		t.Fatalf("unexpected generated reasoning: %#v", providerModel.Reasoning)
	}
}

func TestReconcileSemanticRouter(t *testing.T) {
	// Register the vllm scheme
	s := runtime.NewScheme()
	_ = scheme.AddToScheme(s)
	_ = vllmv1alpha1.AddToScheme(s)

	// Create a SemanticRouter object
	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "test-router",
			Namespace: "default",
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Replicas: func() *int32 { i := int32(2); return &i }(),
		},
	}

	// Create a fake client
	cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr).WithStatusSubresource(sr).Build()

	// Create the reconciler
	r := &SemanticRouterReconciler{
		Client: cl,
		Scheme: s,
	}

	// Test reconciliation
	req := reconcile.Request{
		NamespacedName: types.NamespacedName{
			Name:      "test-router",
			Namespace: "default",
		},
	}

	// First reconcile should add finalizer
	_, err := r.Reconcile(context.Background(), req)
	if err != nil {
		t.Fatalf("reconcile failed: %v", err)
	}

	// Verify finalizer was added
	updatedSR := &vllmv1alpha1.SemanticRouter{}
	err = cl.Get(context.Background(), req.NamespacedName, updatedSR)
	if err != nil {
		t.Fatalf("failed to get updated SemanticRouter: %v", err)
	}

	found := false
	for _, f := range updatedSR.Finalizers {
		if f == SemanticRouterFinalizer {
			found = true
			break
		}
	}
	if !found {
		t.Error("finalizer was not added")
	}
}

func TestGeneratePVC(t *testing.T) {
	s := runtime.NewScheme()
	_ = vllmv1alpha1.AddToScheme(s)

	r := &SemanticRouterReconciler{
		Scheme: s,
	}

	tests := []struct {
		name    string
		sr      *vllmv1alpha1.SemanticRouter
		wantErr bool
	}{
		{
			name: "valid size",
			sr: &vllmv1alpha1.SemanticRouter{
				ObjectMeta: metav1.ObjectMeta{
					Name:      "test",
					Namespace: "default",
				},
				Spec: vllmv1alpha1.SemanticRouterSpec{
					Persistence: vllmv1alpha1.PersistenceSpec{
						Size: "10Gi",
					},
				},
			},
			wantErr: false,
		},
		{
			name: "invalid size",
			sr: &vllmv1alpha1.SemanticRouter{
				ObjectMeta: metav1.ObjectMeta{
					Name:      "test",
					Namespace: "default",
				},
				Spec: vllmv1alpha1.SemanticRouterSpec{
					Persistence: vllmv1alpha1.PersistenceSpec{
						Size: "invalid",
					},
				},
			},
			wantErr: true,
		},
		{
			name: "empty size uses default",
			sr: &vllmv1alpha1.SemanticRouter{
				ObjectMeta: metav1.ObjectMeta{
					Name:      "test",
					Namespace: "default",
				},
				Spec: vllmv1alpha1.SemanticRouterSpec{
					Persistence: vllmv1alpha1.PersistenceSpec{
						Size: "",
					},
				},
			},
			wantErr: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			pvc, err := r.generatePVC(tt.sr)
			if (err != nil) != tt.wantErr {
				t.Errorf("generatePVC() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			if !tt.wantErr && pvc == nil {
				t.Error("generatePVC() returned nil PVC")
			}
		})
	}
}

func TestGenerateDeployment(t *testing.T) {
	s := runtime.NewScheme()
	_ = vllmv1alpha1.AddToScheme(s)

	r := &SemanticRouterReconciler{
		Scheme: s,
	}

	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "test",
			Namespace: "default",
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Replicas: func() *int32 { i := int32(3); return &i }(),
		},
	}

	deployment := r.generateDeployment(sr, "standalone")

	if deployment == nil {
		t.Fatal("generateDeployment() returned nil")
	}

	if *deployment.Spec.Replicas != 3 {
		t.Errorf("expected 3 replicas, got %d", *deployment.Spec.Replicas)
	}

	if deployment.Name != "test" {
		t.Errorf("expected name 'test', got '%s'", deployment.Name)
	}

	if deployment.Namespace != "default" {
		t.Errorf("expected namespace 'default', got '%s'", deployment.Namespace)
	}

	// The Router starts directly and has no supervisor-directory dependency,
	// so the Operator must not inject the obsolete setup-dirs initContainer.
	// Helm renders the same runtime requirement without an initContainer.
	for _, initContainer := range deployment.Spec.Template.Spec.InitContainers {
		if initContainer.Name == "setup-dirs" {
			t.Errorf("unexpected setup-dirs initContainer in rendered PodSpec")
		}
	}
}

func TestGetPodSecurityContext(t *testing.T) {
	s := runtime.NewScheme()
	_ = vllmv1alpha1.AddToScheme(s)

	tests := []struct {
		name        string
		isOpenShift bool
		sr          *vllmv1alpha1.SemanticRouter
		wantUser    bool
	}{
		{
			name:        "OpenShift platform",
			isOpenShift: true,
			sr: &vllmv1alpha1.SemanticRouter{
				Spec: vllmv1alpha1.SemanticRouterSpec{},
			},
			wantUser: false, // OpenShift should not set runAsUser
		},
		{
			name:        "Standard Kubernetes",
			isOpenShift: false,
			sr: &vllmv1alpha1.SemanticRouter{
				Spec: vllmv1alpha1.SemanticRouterSpec{},
			},
			wantUser: true, // Standard K8s should set runAsUser
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := &SemanticRouterReconciler{
				Scheme:      s,
				isOpenShift: &tt.isOpenShift,
			}

			psc := r.getPodSecurityContext(tt.sr)
			if psc == nil {
				t.Fatal("getPodSecurityContext() returned nil")
			}

			hasUser := psc.RunAsUser != nil
			if hasUser != tt.wantUser {
				t.Errorf("expected runAsUser set=%v, got=%v", tt.wantUser, hasUser)
			}

			if tt.wantUser && *psc.RunAsUser != DefaultRunAsUser {
				t.Errorf("expected runAsUser=%d, got=%d", DefaultRunAsUser, *psc.RunAsUser)
			}
		})
	}
}

func TestUpdateStatus(t *testing.T) {
	s := runtime.NewScheme()
	_ = scheme.AddToScheme(s)
	_ = vllmv1alpha1.AddToScheme(s)

	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "test",
			Namespace: "default",
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{},
	}

	// Test when deployment doesn't exist
	cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr).WithStatusSubresource(sr).Build()
	r := &SemanticRouterReconciler{
		Client: cl,
		Scheme: s,
	}

	err := r.updateStatus(context.Background(), sr, sr.DeepCopy())
	if err != nil {
		t.Fatalf("updateStatus() failed when deployment not found: %v", err)
	}

	// Refetch to check status was updated
	updatedSR := &vllmv1alpha1.SemanticRouter{}
	err = cl.Get(context.Background(), types.NamespacedName{Name: "test", Namespace: "default"}, updatedSR)
	if err != nil {
		t.Fatalf("failed to get updated SemanticRouter: %v", err)
	}

	if updatedSR.Status.Phase != "Pending" {
		t.Errorf("expected phase 'Pending', got '%s'", updatedSR.Status.Phase)
	}

	// Test when deployment exists
	deployment := &appsv1.Deployment{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "test",
			Namespace: "default",
		},
		Status: appsv1.DeploymentStatus{
			Replicas:          2,
			ReadyReplicas:     2,
			UpdatedReplicas:   2,
			AvailableReplicas: 2,
		},
	}

	cl = fake.NewClientBuilder().WithScheme(s).WithObjects(sr, deployment).WithStatusSubresource(sr).Build()
	r = &SemanticRouterReconciler{
		Client: cl,
		Scheme: s,
	}

	err = r.updateStatus(context.Background(), sr, sr.DeepCopy())
	if err != nil {
		t.Fatalf("updateStatus() failed: %v", err)
	}

	// Refetch to check status was updated
	updatedSR2 := &vllmv1alpha1.SemanticRouter{}
	err = cl.Get(context.Background(), types.NamespacedName{Name: "test", Namespace: "default"}, updatedSR2)
	if err != nil {
		t.Fatalf("failed to get updated SemanticRouter: %v", err)
	}

	if updatedSR2.Status.Phase != "Running" {
		t.Errorf("expected phase 'Running', got '%s'", updatedSR2.Status.Phase)
	}

	if updatedSR2.Status.ReadyReplicas != 2 {
		t.Errorf("expected 2 ready replicas, got %d", updatedSR2.Status.ReadyReplicas)
	}
}

func TestUpdateStatusClearsStaleProgressingOnZeroReady(t *testing.T) {
	s := runtime.NewScheme()
	_ = scheme.AddToScheme(s)
	_ = vllmv1alpha1.AddToScheme(s)

	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "test",
			Namespace: "default",
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{},
	}
	deployment := &appsv1.Deployment{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "test",
			Namespace: "default",
		},
		Status: appsv1.DeploymentStatus{
			Replicas:          3,
			ReadyReplicas:     1,
			UpdatedReplicas:   3,
			AvailableReplicas: 3,
		},
	}

	cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr, deployment).WithStatusSubresource(sr, deployment).Build()
	r := &SemanticRouterReconciler{Client: cl, Scheme: s}
	key := types.NamespacedName{Name: "test", Namespace: "default"}

	getSR := func(t *testing.T) *vllmv1alpha1.SemanticRouter {
		t.Helper()
		got := &vllmv1alpha1.SemanticRouter{}
		if err := cl.Get(context.Background(), key, got); err != nil {
			t.Fatalf("get SemanticRouter: %v", err)
		}
		return got
	}
	patchDeploymentReady := func(t *testing.T, ready int32) {
		t.Helper()
		current := &appsv1.Deployment{}
		if err := cl.Get(context.Background(), key, current); err != nil {
			t.Fatalf("get Deployment: %v", err)
		}
		patched := current.DeepCopy()
		patched.Status.ReadyReplicas = ready
		if err := cl.Status().Patch(context.Background(), patched, client.MergeFrom(current)); err != nil {
			t.Fatalf("patch Deployment readyReplicas=%d: %v", ready, err)
		}
	}
	runUpdateStatus := func(t *testing.T) *vllmv1alpha1.SemanticRouter {
		t.Helper()
		current := getSR(t)
		if err := r.updateStatus(context.Background(), current, current.DeepCopy()); err != nil {
			t.Fatalf("updateStatus: %v", err)
		}
		return getSR(t)
	}
	conditionMessages := func(conditions []metav1.Condition) []string {
		msgs := make([]string, 0, len(conditions))
		for _, c := range conditions {
			msgs = append(msgs, c.Type+":"+c.Message)
		}
		return msgs
	}

	// Seed: 1/3 ready leaves Progressing=True with the partial count.
	partial := runUpdateStatus(t)
	if partial.Status.Phase != "Progressing" {
		t.Fatalf("1/3 seed: phase=%q, want Progressing", partial.Status.Phase)
	}
	progressing := meta.FindStatusCondition(partial.Status.Conditions, typeProgressingSemanticRouter)
	if progressing == nil || progressing.Status != metav1.ConditionTrue {
		t.Fatalf("1/3 seed: missing Progressing=True: %+v", partial.Status.Conditions)
	}
	if progressing.Message != "1/3 replicas ready" {
		t.Fatalf("1/3 seed: Progressing message=%q, want %q", progressing.Message, "1/3 replicas ready")
	}

	t.Run("partial_to_zero_clears_stale_progressing", func(t *testing.T) {
		patchDeploymentReady(t, 0)
		got := runUpdateStatus(t)

		if got.Status.ReadyReplicas != 0 {
			t.Errorf("ReadyReplicas=%d, want 0", got.Status.ReadyReplicas)
		}
		if got.Status.Phase != "Pending" {
			t.Errorf("Phase=%q, want Pending", got.Status.Phase)
		}
		available := meta.FindStatusCondition(got.Status.Conditions, typeAvailableSemanticRouter)
		if available == nil || available.Status != metav1.ConditionFalse || available.Message != "No replicas are ready" {
			t.Errorf("Available condition: %+v", available)
		}
		if meta.FindStatusCondition(got.Status.Conditions, typeProgressingSemanticRouter) != nil {
			t.Errorf("Progressing should be removed at 0 ready, got conditions %v", conditionMessages(got.Status.Conditions))
		}
		for _, msg := range conditionMessages(got.Status.Conditions) {
			if strings.Contains(msg, "1/3 replicas ready") {
				t.Errorf("stale partial-ready count survived in condition %q", msg)
			}
		}
	})

	t.Run("partial_to_all_ready_clears_progressing", func(t *testing.T) {
		// Re-seed 1/3 so this case does not depend on the zero-ready branch.
		patchDeploymentReady(t, 1)
		if seed := runUpdateStatus(t); meta.FindStatusCondition(seed.Status.Conditions, typeProgressingSemanticRouter) == nil {
			t.Fatal("re-seed 1/3 did not restore Progressing")
		}

		patchDeploymentReady(t, 3)
		got := runUpdateStatus(t)

		if got.Status.ReadyReplicas != 3 {
			t.Errorf("ReadyReplicas=%d, want 3", got.Status.ReadyReplicas)
		}
		if got.Status.Phase != "Running" {
			t.Errorf("Phase=%q, want Running", got.Status.Phase)
		}
		available := meta.FindStatusCondition(got.Status.Conditions, typeAvailableSemanticRouter)
		if available == nil || available.Status != metav1.ConditionTrue || available.Reason != "AllReplicasReady" {
			t.Errorf("Available condition: %+v", available)
		}
		if meta.FindStatusCondition(got.Status.Conditions, typeProgressingSemanticRouter) != nil {
			t.Errorf("Progressing should be removed when all replicas are ready, got %v", conditionMessages(got.Status.Conditions))
		}
	})

	t.Run("zero_to_partial_sets_progressing", func(t *testing.T) {
		patchDeploymentReady(t, 0)
		if seed := runUpdateStatus(t); seed.Status.Phase != "Pending" {
			t.Fatalf("zero seed: phase=%q, want Pending", seed.Status.Phase)
		}

		patchDeploymentReady(t, 1)
		got := runUpdateStatus(t)

		if got.Status.Phase != "Progressing" {
			t.Errorf("Phase=%q, want Progressing", got.Status.Phase)
		}
		progressing := meta.FindStatusCondition(got.Status.Conditions, typeProgressingSemanticRouter)
		if progressing == nil || progressing.Status != metav1.ConditionTrue {
			t.Fatalf("expected Progressing=True after 0->1/3, got %v", conditionMessages(got.Status.Conditions))
		}
		if progressing.Message != "1/3 replicas ready" {
			t.Errorf("Progressing message=%q, want %q", progressing.Message, "1/3 replicas ready")
		}
	})
}

func TestUpdateStatusClearsStaleProgressingOnDeploymentNotFound(t *testing.T) {
	s := runtime.NewScheme()
	_ = scheme.AddToScheme(s)
	_ = vllmv1alpha1.AddToScheme(s)
	key := types.NamespacedName{Name: "test", Namespace: "default"}

	assertNoProgressing := func(t *testing.T, got *vllmv1alpha1.SemanticRouter) {
		t.Helper()
		if got.Status.Phase != "Pending" {
			t.Errorf("Phase=%q, want Pending", got.Status.Phase)
		}
		available := meta.FindStatusCondition(got.Status.Conditions, typeAvailableSemanticRouter)
		if available == nil || available.Status != metav1.ConditionFalse || available.Reason != "DeploymentNotFound" {
			t.Errorf("Available condition: %+v", available)
		}
		if p := meta.FindStatusCondition(got.Status.Conditions, typeProgressingSemanticRouter); p != nil {
			t.Errorf("Progressing should be removed when the Deployment is missing, got %+v", p)
		}
	}

	t.Run("initial_reconciling_cleared", func(t *testing.T) {
		sr := &vllmv1alpha1.SemanticRouter{
			ObjectMeta: metav1.ObjectMeta{Name: "test", Namespace: "default"},
		}
		meta.SetStatusCondition(&sr.Status.Conditions, metav1.Condition{
			Type:    typeProgressingSemanticRouter,
			Status:  metav1.ConditionTrue,
			Reason:  "Reconciling",
			Message: "Starting reconciliation",
		})
		cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr).WithStatusSubresource(sr).Build()
		r := &SemanticRouterReconciler{Client: cl, Scheme: s}

		current := &vllmv1alpha1.SemanticRouter{}
		if err := cl.Get(context.Background(), key, current); err != nil {
			t.Fatalf("get SemanticRouter: %v", err)
		}
		if err := r.updateStatus(context.Background(), current, current.DeepCopy()); err != nil {
			t.Fatalf("updateStatus: %v", err)
		}
		got := &vllmv1alpha1.SemanticRouter{}
		if err := cl.Get(context.Background(), key, got); err != nil {
			t.Fatalf("get SemanticRouter: %v", err)
		}
		assertNoProgressing(t, got)
	})

	t.Run("deleted_mid_rollout_clears_partial_count", func(t *testing.T) {
		sr := &vllmv1alpha1.SemanticRouter{
			ObjectMeta: metav1.ObjectMeta{Name: "test", Namespace: "default"},
		}
		deployment := &appsv1.Deployment{
			ObjectMeta: metav1.ObjectMeta{Name: "test", Namespace: "default"},
			Status:     appsv1.DeploymentStatus{Replicas: 3, ReadyReplicas: 1},
		}
		cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr, deployment).WithStatusSubresource(sr, deployment).Build()
		r := &SemanticRouterReconciler{Client: cl, Scheme: s}

		run := func(t *testing.T) *vllmv1alpha1.SemanticRouter {
			t.Helper()
			current := &vllmv1alpha1.SemanticRouter{}
			if err := cl.Get(context.Background(), key, current); err != nil {
				t.Fatalf("get SemanticRouter: %v", err)
			}
			if err := r.updateStatus(context.Background(), current, current.DeepCopy()); err != nil {
				t.Fatalf("updateStatus: %v", err)
			}
			got := &vllmv1alpha1.SemanticRouter{}
			if err := cl.Get(context.Background(), key, got); err != nil {
				t.Fatalf("get SemanticRouter: %v", err)
			}
			return got
		}

		seed := run(t)
		if p := meta.FindStatusCondition(seed.Status.Conditions, typeProgressingSemanticRouter); p == nil || p.Message != "1/3 replicas ready" {
			t.Fatalf("1/3 seed: Progressing=%+v", p)
		}
		if err := cl.Delete(context.Background(), deployment); err != nil {
			t.Fatalf("delete Deployment: %v", err)
		}
		got := run(t)
		assertNoProgressing(t, got)
		for _, c := range got.Status.Conditions {
			if strings.Contains(c.Message, "1/3 replicas ready") {
				t.Errorf("stale partial-ready count survived in condition %s: %q", c.Type, c.Message)
			}
		}
	})
}

func TestUpdateStatusAvailableFollowsMinimumReadyReplicas(t *testing.T) {
	s := runtime.NewScheme()
	_ = scheme.AddToScheme(s)
	_ = vllmv1alpha1.AddToScheme(s)
	key := types.NamespacedName{Name: "test", Namespace: "default"}

	type step struct {
		replicas, ready int32
		status          metav1.ConditionStatus
		reason          string
		// rollout marks a step where every existing Pod is ready but fewer
		// than spec.replicas exist, so the rollout check reports Progressing.
		rollout bool
	}
	rollingUpdate := func(maxUnavailable intstr.IntOrString) appsv1.DeploymentStrategy {
		return appsv1.DeploymentStrategy{
			Type:          appsv1.RollingUpdateDeploymentStrategyType,
			RollingUpdate: &appsv1.RollingUpdateDeployment{MaxUnavailable: &maxUnavailable},
		}
	}
	rollingUpdateWithSurge := func(maxUnavailable, maxSurge intstr.IntOrString) appsv1.DeploymentStrategy {
		return appsv1.DeploymentStrategy{
			Type: appsv1.RollingUpdateDeploymentStrategyType,
			RollingUpdate: &appsv1.RollingUpdateDeployment{
				MaxUnavailable: &maxUnavailable,
				MaxSurge:       &maxSurge,
			},
		}
	}
	tests := []struct {
		name     string
		desired  int32
		strategy appsv1.DeploymentStrategy
		steps    []step
	}{
		{
			// Default strategy, 3 replicas: maxUnavailable 25% rounds down to 0.
			name:    "capacity_drop_clears_all_replicas_ready",
			desired: 3,
			steps: []step{
				{replicas: 3, ready: 3, status: metav1.ConditionTrue, reason: "AllReplicasReady"},
				{replicas: 3, ready: 1, status: metav1.ConditionFalse, reason: "MinimumReplicasUnavailable"},
				{replicas: 3, ready: 3, status: metav1.ConditionTrue, reason: "AllReplicasReady"},
			},
		},
		{
			// Every remaining Pod is ready, but only one of the three desired
			// still exists. status.replicas equals readyReplicas here, so this
			// must not take the "all Pods ready" shortcut.
			name:    "lost_pods_all_remaining_ready",
			desired: 3,
			steps: []step{
				{replicas: 3, ready: 3, status: metav1.ConditionTrue, reason: "AllReplicasReady"},
				{replicas: 1, ready: 1, status: metav1.ConditionFalse, reason: "MinimumReplicasUnavailable", rollout: true},
				{replicas: 2, ready: 2, status: metav1.ConditionFalse, reason: "MinimumReplicasUnavailable", rollout: true},
				{replicas: 3, ready: 3, status: metav1.ConditionTrue, reason: "AllReplicasReady"},
			},
		},
		{
			// The same loss stays Available while it is within maxUnavailable:
			// 25% of 4 allows one Pod to be gone.
			name:    "lost_pods_within_max_unavailable_keeps_available",
			desired: 4,
			steps: []step{
				{replicas: 4, ready: 4, status: metav1.ConditionTrue, reason: "AllReplicasReady"},
				{replicas: 3, ready: 3, status: metav1.ConditionTrue, reason: "MinimumReplicasAvailable", rollout: true},
				{replicas: 2, ready: 2, status: metav1.ConditionFalse, reason: "MinimumReplicasUnavailable", rollout: true},
			},
		},
		{
			// maxSurge adds a fourth pod while the desired three stay ready.
			name:    "surge_rollout_keeps_available",
			desired: 3,
			steps: []step{
				{replicas: 3, ready: 3, status: metav1.ConditionTrue, reason: "AllReplicasReady"},
				{replicas: 4, ready: 3, status: metav1.ConditionTrue, reason: "AllReplicasReady"},
				{replicas: 4, ready: 4, status: metav1.ConditionTrue, reason: "AllReplicasReady"},
				{replicas: 3, ready: 3, status: metav1.ConditionTrue, reason: "AllReplicasReady"},
			},
		},
		{
			// Default 25% of 4 allows one unavailable replica during a rollout.
			name:    "rollout_within_max_unavailable_keeps_available",
			desired: 4,
			steps: []step{
				{replicas: 4, ready: 4, status: metav1.ConditionTrue, reason: "AllReplicasReady"},
				{replicas: 5, ready: 3, status: metav1.ConditionTrue, reason: "MinimumReplicasAvailable"},
				{replicas: 5, ready: 2, status: metav1.ConditionFalse, reason: "MinimumReplicasUnavailable"},
			},
		},
		{
			name:     "explicit_max_unavailable_zero",
			desired:  4,
			strategy: rollingUpdate(intstr.FromInt32(0)),
			steps: []step{
				{replicas: 4, ready: 4, status: metav1.ConditionTrue, reason: "AllReplicasReady"},
				{replicas: 4, ready: 3, status: metav1.ConditionFalse, reason: "MinimumReplicasUnavailable"},
			},
		},
		{
			// maxSurge 0 and maxUnavailable 25%: 25% of 3 rounds down to 0,
			// so ResolveFenceposts sets maxUnavailable to 1 and 2/3 stays Available.
			name:     "max_surge_zero_applies_fencepost",
			desired:  3,
			strategy: rollingUpdateWithSurge(intstr.FromString("25%"), intstr.FromInt32(0)),
			steps: []step{
				{replicas: 3, ready: 3, status: metav1.ConditionTrue, reason: "AllReplicasReady"},
				{replicas: 3, ready: 2, status: metav1.ConditionTrue, reason: "MinimumReplicasAvailable"},
				{replicas: 3, ready: 1, status: metav1.ConditionFalse, reason: "MinimumReplicasUnavailable"},
			},
		},
		{
			name:     "recreate_has_no_unavailable_budget",
			desired:  3,
			strategy: appsv1.DeploymentStrategy{Type: appsv1.RecreateDeploymentStrategyType},
			steps: []step{
				{replicas: 3, ready: 3, status: metav1.ConditionTrue, reason: "AllReplicasReady"},
				{replicas: 3, ready: 2, status: metav1.ConditionFalse, reason: "MinimumReplicasUnavailable"},
			},
		},
		{
			// A stale "No replicas are ready" must not outlive recovery to the floor.
			name:    "zero_to_minimum_sets_available",
			desired: 4,
			steps: []step{
				{replicas: 4, ready: 0, status: metav1.ConditionFalse, reason: "Pending"},
				{replicas: 4, ready: 3, status: metav1.ConditionTrue, reason: "MinimumReplicasAvailable"},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			desired := tt.desired
			sr := &vllmv1alpha1.SemanticRouter{ObjectMeta: metav1.ObjectMeta{Name: "test", Namespace: "default"}}
			deployment := &appsv1.Deployment{
				ObjectMeta: metav1.ObjectMeta{Name: "test", Namespace: "default"},
				Spec:       appsv1.DeploymentSpec{Replicas: &desired, Strategy: tt.strategy},
			}
			cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr, deployment).WithStatusSubresource(sr, deployment).Build()
			r := &SemanticRouterReconciler{Client: cl, Scheme: s}

			for i, st := range tt.steps {
				current := &appsv1.Deployment{}
				if err := cl.Get(context.Background(), key, current); err != nil {
					t.Fatalf("step %d: get Deployment: %v", i, err)
				}
				patched := current.DeepCopy()
				patched.Status.Replicas = st.replicas
				patched.Status.ReadyReplicas = st.ready
				// Report a settled rollout, so that Progressing below comes
				// from the replica counts and not from missing fixture fields.
				patched.Status.UpdatedReplicas = st.replicas
				patched.Status.AvailableReplicas = st.ready
				if err := cl.Status().Patch(context.Background(), patched, client.MergeFrom(current)); err != nil {
					t.Fatalf("step %d: patch Deployment status: %v", i, err)
				}

				got := &vllmv1alpha1.SemanticRouter{}
				if err := cl.Get(context.Background(), key, got); err != nil {
					t.Fatalf("step %d: get SemanticRouter: %v", i, err)
				}
				if err := r.updateStatus(context.Background(), got, got.DeepCopy()); err != nil {
					t.Fatalf("step %d: updateStatus: %v", i, err)
				}
				if err := cl.Get(context.Background(), key, got); err != nil {
					t.Fatalf("step %d: get SemanticRouter: %v", i, err)
				}

				available := meta.FindStatusCondition(got.Status.Conditions, typeAvailableSemanticRouter)
				if available == nil || available.Status != st.status || available.Reason != st.reason {
					t.Fatalf("step %d (%d/%d ready, desired %d): Available=%+v, want %s/%s",
						i, st.ready, st.replicas, desired, available, st.status, st.reason)
				}
				if st.ready < desired && available.Message == "All replicas are ready" {
					t.Errorf("step %d: Available still claims all replicas ready at %d/%d", i, st.ready, desired)
				}
				if got.Status.ReadyReplicas != st.ready || got.Status.Replicas != st.replicas {
					t.Errorf("step %d: status replicas=%d ready=%d, want %d/%d",
						i, got.Status.Replicas, got.Status.ReadyReplicas, st.replicas, st.ready)
				}
				// Partial readiness keeps reporting Progressing with the pod count,
				// and so does a Deployment that has fewer Pods than it asks for.
				progressing := meta.FindStatusCondition(got.Status.Conditions, typeProgressingSemanticRouter)
				if st.rollout {
					if got.Status.Phase != "Progressing" || progressing == nil || progressing.Status != metav1.ConditionTrue {
						t.Errorf("step %d: phase=%q Progressing=%+v, want Progressing=True", i, got.Status.Phase, progressing)
					}
				} else if st.ready > 0 && st.ready < st.replicas {
					if got.Status.Phase != "Progressing" || progressing == nil || progressing.Status != metav1.ConditionTrue {
						t.Errorf("step %d: phase=%q Progressing=%+v, want Progressing=True", i, got.Status.Phase, progressing)
					}
				} else if progressing != nil {
					t.Errorf("step %d: unexpected Progressing condition %+v", i, progressing)
				}
			}
		})
	}
}

func TestDeploymentMaxUnavailableFenceposts(t *testing.T) {
	desired := int32(3)
	desiredFour := int32(4)
	maxSurgeZero := intstr.FromInt32(0)
	maxUnavailableZero := intstr.FromInt32(0)
	maxUnavailable25 := intstr.FromString("25%")

	tests := []struct {
		name       string
		desired    int32
		deployment *appsv1.Deployment
		want       int
	}{
		{
			name:       "zero_replicas",
			desired:    0,
			deployment: &appsv1.Deployment{},
			want:       0,
		},
		{
			name:    "nil_strategy_defaults_keep_surge",
			desired: 3,
			deployment: &appsv1.Deployment{
				Spec: appsv1.DeploymentSpec{Replicas: &desired},
			},
			// 25% of 3: unavailable rounds down to 0, surge rounds up to 1.
			want: 0,
		},
		{
			name:    "max_surge_zero_and_unavailable_25_percent",
			desired: 3,
			deployment: &appsv1.Deployment{
				Spec: appsv1.DeploymentSpec{
					Replicas: &desired,
					Strategy: appsv1.DeploymentStrategy{
						Type: appsv1.RollingUpdateDeploymentStrategyType,
						RollingUpdate: &appsv1.RollingUpdateDeployment{
							MaxSurge:       &maxSurgeZero,
							MaxUnavailable: &maxUnavailable25,
						},
					},
				},
			},
			want: 1,
		},
		{
			name:    "recreate",
			desired: 3,
			deployment: &appsv1.Deployment{
				Spec: appsv1.DeploymentSpec{
					Replicas: &desired,
					Strategy: appsv1.DeploymentStrategy{Type: appsv1.RecreateDeploymentStrategyType},
				},
			},
			want: 0,
		},
		{
			name:    "explicit_unavailable_zero_with_default_surge",
			desired: 4,
			deployment: &appsv1.Deployment{
				Spec: appsv1.DeploymentSpec{
					Replicas: &desiredFour,
					Strategy: appsv1.DeploymentStrategy{
						Type: appsv1.RollingUpdateDeploymentStrategyType,
						RollingUpdate: &appsv1.RollingUpdateDeployment{
							MaxUnavailable: &maxUnavailableZero,
						},
					},
				},
			},
			want: 0,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := deploymentMaxUnavailable(tt.deployment, tt.desired); got != tt.want {
				t.Fatalf("deploymentMaxUnavailable() = %d, want %d", got, tt.want)
			}
		})
	}
}

func TestUpdateStatusPreservesReconcileDerivedFields(t *testing.T) {
	s := runtime.NewScheme()
	_ = scheme.AddToScheme(s)
	_ = vllmv1alpha1.AddToScheme(s)

	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:       "test",
			Namespace:  "default",
			Generation: 3,
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{},
	}

	deployment := &appsv1.Deployment{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "test",
			Namespace: "default",
		},
		Status: appsv1.DeploymentStatus{
			Replicas:      1,
			ReadyReplicas: 1,
		},
	}

	cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr, deployment).WithStatusSubresource(sr).Build()
	r := &SemanticRouterReconciler{Client: cl, Scheme: s}

	baseSR := sr.DeepCopy()

	sr.Status.GatewayMode = "standalone"
	sr.Status.OpenShiftFeatures = &vllmv1alpha1.OpenShiftFeaturesStatus{
		RoutesEnabled: true,
		RouteHostname: "sr.apps.example.com",
	}

	if err := r.updateStatus(context.Background(), sr, baseSR); err != nil {
		t.Fatalf("updateStatus() failed: %v", err)
	}

	got := &vllmv1alpha1.SemanticRouter{}
	if err := cl.Get(context.Background(), types.NamespacedName{Name: "test", Namespace: "default"}, got); err != nil {
		t.Fatalf("failed to get updated SemanticRouter: %v", err)
	}

	if got.Status.GatewayMode != "standalone" {
		t.Errorf("GatewayMode: want %q, got %q", "standalone", got.Status.GatewayMode)
	}

	if got.Status.OpenShiftFeatures == nil {
		t.Fatal("OpenShiftFeatures: want non-nil, got nil")
	}
	if !got.Status.OpenShiftFeatures.RoutesEnabled {
		t.Error("OpenShiftFeatures.RoutesEnabled: want true, got false")
	}
	if got.Status.OpenShiftFeatures.RouteHostname != "sr.apps.example.com" {
		t.Errorf("OpenShiftFeatures.RouteHostname: want %q, got %q", "sr.apps.example.com", got.Status.OpenShiftFeatures.RouteHostname)
	}

	if got.Status.ObservedGeneration != 3 {
		t.Errorf("ObservedGeneration: want 3, got %d", got.Status.ObservedGeneration)
	}
}

func TestFinalizeSemanticRouter(t *testing.T) {
	s := runtime.NewScheme()
	_ = scheme.AddToScheme(s)
	_ = vllmv1alpha1.AddToScheme(s)

	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "test",
			Namespace: "default",
			UID:       "router-uid",
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Persistence: vllmv1alpha1.PersistenceSpec{
				Enabled: ptr.To(true),
			},
		},
	}
	owner := metav1.NewControllerRef(sr, vllmv1alpha1.GroupVersion.WithKind("SemanticRouter"))
	previousOwner := *owner
	previousOwner.UID = "previous-router-uid"

	for _, tc := range []struct {
		name          string
		owner         *metav1.OwnerReference
		existingClaim string
		wantDeleted   bool
	}{
		{name: "controlled", owner: owner, wantDeleted: true},
		{name: "unmanaged"},
		{name: "controlled by a previous Router with the same name", owner: &previousOwner},
		{name: "explicit existing claim", owner: owner, existingClaim: "test-models"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			router := sr.DeepCopy()
			router.Spec.Persistence.ExistingClaim = tc.existingClaim
			pvc := &corev1.PersistentVolumeClaim{
				ObjectMeta: metav1.ObjectMeta{Name: "test-models", Namespace: router.Namespace, UID: "pvc-uid"},
			}
			if tc.owner != nil {
				pvc.OwnerReferences = []metav1.OwnerReference{*tc.owner}
			}
			cl := fake.NewClientBuilder().WithScheme(s).WithObjects(router, pvc).Build()
			r := &SemanticRouterReconciler{Client: cl, Scheme: s}
			if err := r.finalizeSemanticRouter(t.Context(), router); err != nil {
				t.Fatalf("finalizeSemanticRouter() failed: %v", err)
			}
			got := &corev1.PersistentVolumeClaim{}
			err := cl.Get(t.Context(), client.ObjectKeyFromObject(pvc), got)
			if tc.wantDeleted {
				if !apierrors.IsNotFound(err) {
					t.Fatalf("expected PVC to be deleted, got %v", err)
				}
				return
			}
			if err != nil || got.UID != pvc.UID {
				t.Fatalf("expected original PVC %q to be kept, got UID %q, err=%v", pvc.UID, got.UID, err)
			}
		})
	}
}

func TestFinalizeSemanticRouterPreservesPVCOnStaleRead(t *testing.T) {
	s := runtime.NewScheme()
	_ = scheme.AddToScheme(s)
	_ = vllmv1alpha1.AddToScheme(s)
	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{Name: "test", Namespace: "default", UID: "router-uid"},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Persistence: vllmv1alpha1.PersistenceSpec{Enabled: ptr.To(true)},
		},
	}
	stale := &corev1.PersistentVolumeClaim{
		ObjectMeta: metav1.ObjectMeta{Name: "test-models", Namespace: sr.Namespace, UID: "claim-uid", ResourceVersion: "1"},
	}
	if err := controllerutil.SetControllerReference(sr, stale, s); err != nil {
		t.Fatal(err)
	}

	for _, tc := range []struct {
		name string
		uid  types.UID
	}{
		{name: "replaced", uid: "replacement-uid"},
		{name: "ownership changed", uid: stale.UID},
		{name: "already deleted"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			current := stale.DeepCopy()
			current.UID, current.ResourceVersion = tc.uid, "2"
			current.OwnerReferences = nil
			builder := fake.NewClientBuilder().WithScheme(s)
			if tc.uid != "" {
				builder.WithObjects(current)
			}
			api := builder.Build()
			cached := interceptor.NewClient(api, interceptor.Funcs{
				Get: func(ctx context.Context, c client.WithWatch, key client.ObjectKey, obj client.Object, opts ...client.GetOption) error {
					if claim, ok := obj.(*corev1.PersistentVolumeClaim); ok {
						stale.DeepCopyInto(claim)
						return nil
					}
					return c.Get(ctx, key, obj, opts...)
				},
				Delete: func(ctx context.Context, c client.WithWatch, obj client.Object, opts ...client.DeleteOption) error {
					// The fake client enforces only the resource-version precondition.
					p := (&client.DeleteOptions{}).ApplyOptions(opts).Preconditions
					if p == nil || p.UID == nil || *p.UID != stale.UID || p.ResourceVersion == nil || *p.ResourceVersion != stale.ResourceVersion {
						t.Errorf("delete must use the cached UID and resource version as preconditions, got %+v", p)
					}
					return c.Delete(ctx, obj, opts...)
				},
			})
			r := &SemanticRouterReconciler{Client: cached, Scheme: s}
			err := r.finalizeSemanticRouter(t.Context(), sr)
			if tc.uid == "" {
				if err != nil {
					t.Fatalf("expected idempotent cleanup after deletion, got %v", err)
				}
				return
			}
			if !apierrors.IsConflict(err) {
				t.Fatalf("finalizeSemanticRouter() error = %v, want a Conflict", err)
			}
			got := &corev1.PersistentVolumeClaim{}
			if err := api.Get(t.Context(), client.ObjectKeyFromObject(current), got); err != nil {
				t.Fatalf("expected current PVC to be kept, got %v", err)
			}
			if got.UID != current.UID || got.ResourceVersion != current.ResourceVersion {
				t.Fatalf("PVC identity = %s @ %s, want %s @ %s", got.UID, got.ResourceVersion, current.UID, current.ResourceVersion)
			}
		})
	}
}

func TestParseQuantity(t *testing.T) {
	r := &SemanticRouterReconciler{}

	tests := []struct {
		name    string
		input   string
		wantErr bool
	}{
		{"valid Gi", "10Gi", false},
		{"valid Mi", "500Mi", false},
		{"valid G", "5G", false},
		{"invalid", "invalid", true},
		{"empty", "", true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := r.parseQuantity(tt.input)
			if (err != nil) != tt.wantErr {
				t.Errorf("parseQuantity(%q) error = %v, wantErr %v", tt.input, err, tt.wantErr)
			}
		})
	}
}

func TestGenerateService(t *testing.T) {
	s := runtime.NewScheme()
	_ = vllmv1alpha1.AddToScheme(s)

	r := &SemanticRouterReconciler{
		Scheme: s,
	}

	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "test",
			Namespace: "default",
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{},
	}

	svc := r.generateService(sr, "gateway-integration")

	if svc == nil {
		t.Fatal("generateService() returned nil")
	}

	if svc.Name != "test" {
		t.Errorf("expected name 'test', got '%s'", svc.Name)
	}

	if svc.Namespace != "default" {
		t.Errorf("expected namespace 'default', got '%s'", svc.Namespace)
	}

	if len(svc.Spec.Ports) != 3 {
		t.Errorf("expected 3 ports, got %d", len(svc.Spec.Ports))
	}
}

func TestGenerateHPA(t *testing.T) {
	s := runtime.NewScheme()
	_ = vllmv1alpha1.AddToScheme(s)

	r := &SemanticRouterReconciler{
		Scheme: s,
	}

	minReplicas := int32(2)
	maxReplicas := int32(10)
	cpuTarget := int32(80)

	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "test",
			Namespace: "default",
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Autoscaling: vllmv1alpha1.AutoscalingSpec{
				MinReplicas:                    &minReplicas,
				MaxReplicas:                    &maxReplicas,
				TargetCPUUtilizationPercentage: &cpuTarget,
			},
		},
	}

	hpa := r.generateHPA(sr)

	if hpa == nil {
		t.Fatal("generateHPA() returned nil")
	}

	if hpa.Name != "test" {
		t.Errorf("expected name 'test', got '%s'", hpa.Name)
	}

	if *hpa.Spec.MinReplicas != 2 {
		t.Errorf("expected minReplicas 2, got %d", *hpa.Spec.MinReplicas)
	}

	if hpa.Spec.MaxReplicas != 10 {
		t.Errorf("expected maxReplicas 10, got %d", hpa.Spec.MaxReplicas)
	}
}

func TestGenerateIngress(t *testing.T) {
	s := runtime.NewScheme()
	_ = vllmv1alpha1.AddToScheme(s)

	r := &SemanticRouterReconciler{
		Scheme: s,
	}

	pathType := string(networkingv1.PathTypePrefix)

	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "test",
			Namespace: "default",
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Ingress: vllmv1alpha1.IngressSpec{
				Hosts: []vllmv1alpha1.IngressHost{
					{
						Host: "example.com",
						Paths: []vllmv1alpha1.IngressPath{
							{
								Path:     "/",
								PathType: pathType,
							},
						},
					},
				},
			},
		},
	}

	ing := r.generateIngress(sr, GatewayModeStandalone)

	if ing == nil {
		t.Fatal("generateIngress() returned nil")
	}

	if ing.Name != "test" {
		t.Errorf("expected name 'test', got '%s'", ing.Name)
	}

	if len(ing.Spec.Rules) != 1 {
		t.Errorf("expected 1 rule, got %d", len(ing.Spec.Rules))
	}

	if ing.Spec.Rules[0].Host != "example.com" {
		t.Errorf("expected host 'example.com', got '%s'", ing.Spec.Rules[0].Host)
	}

	// servicePort is optional: an omitted port must target the Router's
	// inference listener instead of serialising an empty backend port the API
	// server rejects (#4414).
	if got := ing.Spec.Rules[0].HTTP.Paths[0].Backend.Service.Port.Number; got != DefaultListenerPort {
		t.Errorf("omitted servicePort: backend port = %d, want %d", got, DefaultListenerPort)
	}
}

func TestGenerateIngressOmittedServicePortFollowsGatewayMode(t *testing.T) {
	s := runtime.NewScheme()
	_ = vllmv1alpha1.AddToScheme(s)

	r := &SemanticRouterReconciler{
		Scheme: s,
	}

	tests := []struct {
		name        string
		mode        string
		apiPort     int32
		servicePort int32
		setPort     bool
		wantPort    int32
	}{
		{name: "standalone omitted port targets the listener", mode: GatewayModeStandalone, apiPort: 9000, wantPort: DefaultListenerPort},
		{name: "standalone explicit port wins", mode: GatewayModeStandalone, servicePort: 9090, setPort: true, wantPort: 9090},
		{name: "gateway omitted port follows custom api port", mode: GatewayModeIntegration, apiPort: 9000, wantPort: 9000},
		{name: "gateway omitted port defaults to DefaultAPIPort", mode: GatewayModeIntegration, wantPort: DefaultAPIPort},
		{name: "gateway explicit port wins over api port", mode: GatewayModeIntegration, apiPort: 9000, servicePort: 9090, setPort: true, wantPort: 9090},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			path := vllmv1alpha1.IngressPath{Path: "/", PathType: "Prefix"}
			if tt.setPort {
				path.ServicePort = tt.servicePort
			}
			sr := &vllmv1alpha1.SemanticRouter{
				ObjectMeta: metav1.ObjectMeta{Name: "test", Namespace: "default"},
				Spec: vllmv1alpha1.SemanticRouterSpec{
					Service: vllmv1alpha1.ServiceSpec{
						API: vllmv1alpha1.PortSpec{Port: tt.apiPort},
					},
					Ingress: vllmv1alpha1.IngressSpec{
						Hosts: []vllmv1alpha1.IngressHost{
							{Host: "example.com", Paths: []vllmv1alpha1.IngressPath{path}},
						},
					},
				},
			}

			ing := r.generateIngress(sr, tt.mode)
			if ing == nil {
				t.Fatal("generateIngress() returned nil")
			}
			got := ing.Spec.Rules[0].HTTP.Paths[0].Backend.Service.Port.Number
			if got != tt.wantPort {
				t.Errorf("backend port = %d, want %d", got, tt.wantPort)
			}
		})
	}
}

func TestResolveIngressPathType(t *testing.T) {
	tests := []struct {
		name     string
		pathType string
		want     networkingv1.PathType
	}{
		{name: "omitted defaults to Prefix", pathType: "", want: networkingv1.PathTypePrefix},
		{name: "Prefix passes through", pathType: "Prefix", want: networkingv1.PathTypePrefix},
		{name: "Exact passes through", pathType: "Exact", want: networkingv1.PathTypeExact},
		{
			name:     "ImplementationSpecific is preserved",
			pathType: "ImplementationSpecific",
			want:     networkingv1.PathTypeImplementationSpecific,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := resolveIngressPathType(tt.pathType, networkingv1.PathTypePrefix); got != tt.want {
				t.Errorf("resolveIngressPathType(%q) = %q, want %q", tt.pathType, got, tt.want)
			}
		})
	}
}

func TestGenerateIngressPreservesConfiguredPathType(t *testing.T) {
	s := runtime.NewScheme()
	_ = vllmv1alpha1.AddToScheme(s)

	r := &SemanticRouterReconciler{
		Scheme: s,
	}

	tests := []struct {
		name     string
		pathType string
		want     networkingv1.PathType
	}{
		{name: "omitted defaults to Prefix", pathType: "", want: networkingv1.PathTypePrefix},
		{name: "Prefix passes through", pathType: "Prefix", want: networkingv1.PathTypePrefix},
		{name: "Exact passes through", pathType: "Exact", want: networkingv1.PathTypeExact},
		{
			name:     "ImplementationSpecific is preserved",
			pathType: "ImplementationSpecific",
			want:     networkingv1.PathTypeImplementationSpecific,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			sr := &vllmv1alpha1.SemanticRouter{
				ObjectMeta: metav1.ObjectMeta{Name: "test", Namespace: "default"},
				Spec: vllmv1alpha1.SemanticRouterSpec{
					Ingress: vllmv1alpha1.IngressSpec{
						Hosts: []vllmv1alpha1.IngressHost{
							{
								Host: "example.com",
								Paths: []vllmv1alpha1.IngressPath{
									{Path: "/help(/|$)(.*)", PathType: tt.pathType},
								},
							},
						},
					},
				},
			}

			ing := r.generateIngress(sr, GatewayModeStandalone)
			if ing == nil {
				t.Fatal("generateIngress() returned nil")
			}

			if len(ing.Spec.Rules) != 1 || len(ing.Spec.Rules[0].HTTP.Paths) != 1 {
				t.Fatalf("expected 1 rule with 1 path, got %d rule(s)", len(ing.Spec.Rules))
			}

			got := ing.Spec.Rules[0].HTTP.Paths[0].PathType
			if got == nil {
				t.Fatal("generated path has no pathType")
			}
			if *got != tt.want {
				t.Errorf("generated pathType = %q, want %q", *got, tt.want)
			}
			// The path and its controller-specific regex must survive
			// generation untouched (#8811).
			if path := ing.Spec.Rules[0].HTTP.Paths[0].Path; path != "/help(/|$)(.*)" {
				t.Errorf("generated path = %q, want %q", path, "/help(/|$)(.*)")
			}
		})
	}
}

func TestGenerateContainers(t *testing.T) {
	s := runtime.NewScheme()
	_ = vllmv1alpha1.AddToScheme(s)

	r := &SemanticRouterReconciler{
		Scheme: s,
	}

	tests := []struct {
		name          string
		sr            *vllmv1alpha1.SemanticRouter
		expectedImage string
	}{
		{
			name: "default image",
			sr: &vllmv1alpha1.SemanticRouter{
				Spec: vllmv1alpha1.SemanticRouterSpec{},
			},
			expectedImage: DefaultImage,
		},
		{
			name: "custom image",
			sr: &vllmv1alpha1.SemanticRouter{
				Spec: vllmv1alpha1.SemanticRouterSpec{
					Image: vllmv1alpha1.ImageSpec{
						Repository: "custom-image",
						Tag:        "v1.0",
					},
				},
			},
			expectedImage: "custom-image:v1.0",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			containers := r.generateContainers(tt.sr, "gateway-integration")

			if len(containers) != 1 {
				t.Fatalf("expected 1 container, got %d", len(containers))
			}

			if containers[0].Image != tt.expectedImage {
				t.Errorf("expected image '%s', got '%s'", tt.expectedImage, containers[0].Image)
			}

			if containers[0].Name != "semantic-router" {
				t.Errorf("expected container name 'semantic-router', got '%s'", containers[0].Name)
			}
		})
	}
}

func TestGenerateVolumes(t *testing.T) {
	s := runtime.NewScheme()
	_ = vllmv1alpha1.AddToScheme(s)

	r := &SemanticRouterReconciler{
		Scheme: s,
	}

	tests := []struct {
		name           string
		sr             *vllmv1alpha1.SemanticRouter
		expectedVolume int
	}{
		{
			name: "config and cache volumes",
			sr: &vllmv1alpha1.SemanticRouter{
				Spec: vllmv1alpha1.SemanticRouterSpec{},
			},
			expectedVolume: 6, // config-volume + cache-volume + router-workdir + var-run + var-log + models-volume (emptyDir)
		},
		{
			name: "config, cache and PVC volumes",
			sr: &vllmv1alpha1.SemanticRouter{
				Spec: vllmv1alpha1.SemanticRouterSpec{
					Persistence: vllmv1alpha1.PersistenceSpec{
						Enabled: func() *bool { b := true; return &b }(),
					},
				},
			},
			expectedVolume: 6, // config-volume + cache-volume + router-workdir + var-run + var-log + models-volume
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			volumes := r.generateVolumes(tt.sr)

			if len(volumes) != tt.expectedVolume {
				t.Errorf("expected %d volumes, got %d", tt.expectedVolume, len(volumes))
			}

			// All configs should have config-volume
			hasConfig := false
			for _, vol := range volumes {
				if vol.Name == "config-volume" {
					hasConfig = true
					break
				}
			}
			if !hasConfig {
				t.Error("expected config-volume not found")
			}
		})
	}
}

func TestReconcileService(t *testing.T) {
	s := runtime.NewScheme()
	_ = scheme.AddToScheme(s)
	_ = vllmv1alpha1.AddToScheme(s)

	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "test",
			Namespace: "default",
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{},
	}

	cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr).Build()
	r := &SemanticRouterReconciler{
		Client: cl,
		Scheme: s,
	}

	// Test service creation
	err := r.reconcileService(context.Background(), sr, "gateway-integration")
	if err != nil {
		t.Fatalf("reconcileService() failed: %v", err)
	}

	// Verify service was created
	svc := &corev1.Service{}
	err = cl.Get(context.Background(), types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, svc)
	if err != nil {
		t.Fatalf("service not found: %v", err)
	}

	if len(svc.Spec.Ports) != 3 {
		t.Errorf("expected 3 ports, got %d", len(svc.Spec.Ports))
	}
}

func TestReconcileHPA(t *testing.T) {
	s := runtime.NewScheme()
	_ = scheme.AddToScheme(s)
	_ = vllmv1alpha1.AddToScheme(s)

	minReplicas := int32(2)
	maxReplicas := int32(10)
	cpuTarget := int32(80)

	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "test",
			Namespace: "default",
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Autoscaling: vllmv1alpha1.AutoscalingSpec{
				Enabled:                        func() *bool { b := true; return &b }(),
				MinReplicas:                    &minReplicas,
				MaxReplicas:                    &maxReplicas,
				TargetCPUUtilizationPercentage: &cpuTarget,
			},
		},
	}

	cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr).Build()
	r := &SemanticRouterReconciler{
		Client: cl,
		Scheme: s,
	}

	// Test HPA creation
	err := r.reconcileHPA(context.Background(), sr)
	if err != nil {
		t.Fatalf("reconcileHPA() failed: %v", err)
	}

	// Verify HPA was created
	hpa := &autoscalingv2.HorizontalPodAutoscaler{}
	err = cl.Get(context.Background(), types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, hpa)
	if err != nil {
		t.Fatalf("HPA not found: %v", err)
	}

	if *hpa.Spec.MinReplicas != 2 {
		t.Errorf("expected minReplicas 2, got %d", *hpa.Spec.MinReplicas)
	}

	if hpa.Spec.MaxReplicas != 10 {
		t.Errorf("expected maxReplicas 10, got %d", hpa.Spec.MaxReplicas)
	}
}

func TestReconcileHPADisabledOnlyDeletesOwnedHPA(t *testing.T) {
	tests := []struct {
		name        string
		owned       bool
		wantDeleted bool
	}{
		{name: "foreign HPA with the same name is left alone", owned: false, wantDeleted: false},
		{name: "HPA controlled by the SemanticRouter is deleted", owned: true, wantDeleted: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := runtime.NewScheme()
			_ = scheme.AddToScheme(s)
			_ = vllmv1alpha1.AddToScheme(s)

			sr := &vllmv1alpha1.SemanticRouter{
				ObjectMeta: metav1.ObjectMeta{
					Name:      "test",
					Namespace: "default",
					UID:       types.UID("sr-uid"),
				},
				Spec: vllmv1alpha1.SemanticRouterSpec{
					Autoscaling: vllmv1alpha1.AutoscalingSpec{
						Enabled: ptr.To(false),
					},
				},
			}

			existing := &autoscalingv2.HorizontalPodAutoscaler{
				ObjectMeta: metav1.ObjectMeta{
					Name:      sr.Name,
					Namespace: sr.Namespace,
				},
				Spec: autoscalingv2.HorizontalPodAutoscalerSpec{
					ScaleTargetRef: autoscalingv2.CrossVersionObjectReference{
						APIVersion: "apps/v1",
						Kind:       "Deployment",
						Name:       "other-app",
					},
					MaxReplicas: 3,
				},
			}
			if tt.owned {
				if err := controllerutil.SetControllerReference(sr, existing, s); err != nil {
					t.Fatalf("SetControllerReference() failed: %v", err)
				}
			}

			cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr, existing).Build()
			r := &SemanticRouterReconciler{
				Client: cl,
				Scheme: s,
			}

			if err := r.reconcileHPA(context.Background(), sr); err != nil {
				t.Fatalf("reconcileHPA() failed: %v", err)
			}

			got := &autoscalingv2.HorizontalPodAutoscaler{}
			err := cl.Get(context.Background(), types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, got)
			if tt.wantDeleted {
				if !apierrors.IsNotFound(err) {
					t.Fatalf("expected owned HPA to be deleted, got err=%v", err)
				}
				return
			}
			if err != nil {
				t.Fatalf("expected foreign HPA to be kept, got err=%v", err)
			}
			if got.Spec.ScaleTargetRef.Name != "other-app" {
				t.Errorf("foreign HPA was modified: scaleTargetRef.name=%q", got.Spec.ScaleTargetRef.Name)
			}
		})
	}
}

// staleHPAClient returns a fixed (stale) copy of the HPA on Get, the way an
// informer cache can lag behind the API server.
type staleHPAClient struct {
	client.Client
	stale *autoscalingv2.HorizontalPodAutoscaler
}

func (c *staleHPAClient) Get(ctx context.Context, key client.ObjectKey, obj client.Object, opts ...client.GetOption) error {
	if hpa, ok := obj.(*autoscalingv2.HorizontalPodAutoscaler); ok {
		c.stale.DeepCopyInto(hpa)
		return nil
	}
	return c.Client.Get(ctx, key, obj, opts...)
}

func TestReconcileHPADisabledStaleReadKeepsReplacementHPA(t *testing.T) {
	s := runtime.NewScheme()
	_ = scheme.AddToScheme(s)
	_ = vllmv1alpha1.AddToScheme(s)

	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "test",
			Namespace: "default",
			UID:       types.UID("sr-uid"),
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Autoscaling: vllmv1alpha1.AutoscalingSpec{
				Enabled: ptr.To(false),
			},
		},
	}

	// The cluster now holds a foreign HPA that replaced ours under the same name.
	replacement := &autoscalingv2.HorizontalPodAutoscaler{
		ObjectMeta: metav1.ObjectMeta{
			Name:      sr.Name,
			Namespace: sr.Namespace,
			UID:       types.UID("foreign-hpa-uid"),
		},
		Spec: autoscalingv2.HorizontalPodAutoscalerSpec{
			ScaleTargetRef: autoscalingv2.CrossVersionObjectReference{
				APIVersion: "apps/v1",
				Kind:       "Deployment",
				Name:       "other-app",
			},
			MaxReplicas: 3,
		},
	}
	fakeClient := fake.NewClientBuilder().WithScheme(s).WithObjects(sr, replacement).Build()

	// The cache still returns the old HPA that the SemanticRouter controlled.
	stale := &autoscalingv2.HorizontalPodAutoscaler{
		ObjectMeta: metav1.ObjectMeta{
			Name:            sr.Name,
			Namespace:       sr.Namespace,
			UID:             types.UID("old-owned-hpa-uid"),
			ResourceVersion: "1",
		},
	}
	if err := controllerutil.SetControllerReference(sr, stale, s); err != nil {
		t.Fatalf("SetControllerReference() failed: %v", err)
	}

	r := &SemanticRouterReconciler{
		Client: &staleHPAClient{Client: fakeClient, stale: stale},
		Scheme: s,
	}

	err := r.reconcileHPA(context.Background(), sr)
	if !apierrors.IsConflict(err) {
		t.Fatalf("reconcileHPA() error = %v, want a Conflict so the reconcile is retried", err)
	}

	got := &autoscalingv2.HorizontalPodAutoscaler{}
	if err := fakeClient.Get(context.Background(), types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, got); err != nil {
		t.Fatalf("expected the replacement HPA to be kept, got err=%v", err)
	}
	if got.UID != replacement.UID {
		t.Errorf("HPA UID = %q, want the replacement %q", got.UID, replacement.UID)
	}
}

func TestReconcileIngress(t *testing.T) {
	s := runtime.NewScheme()
	_ = scheme.AddToScheme(s)
	_ = vllmv1alpha1.AddToScheme(s)

	pathType := string(networkingv1.PathTypePrefix)

	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "test",
			Namespace: "default",
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Ingress: vllmv1alpha1.IngressSpec{
				Enabled: func() *bool { b := true; return &b }(),
				Hosts: []vllmv1alpha1.IngressHost{
					{
						Host: "example.com",
						Paths: []vllmv1alpha1.IngressPath{
							{
								Path:     "/",
								PathType: pathType,
							},
						},
					},
				},
			},
		},
	}

	cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr).Build()
	r := &SemanticRouterReconciler{
		Client: cl,
		Scheme: s,
	}

	// Test ingress creation
	err := r.reconcileIngress(context.Background(), sr, GatewayModeStandalone)
	if err != nil {
		t.Fatalf("reconcileIngress() failed: %v", err)
	}

	// Verify ingress was created
	ing := &networkingv1.Ingress{}
	err = cl.Get(context.Background(), types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, ing)
	if err != nil {
		t.Fatalf("ingress not found: %v", err)
	}

	if len(ing.Spec.Rules) != 1 {
		t.Errorf("expected 1 rule, got %d", len(ing.Spec.Rules))
	}

	if ing.Spec.Rules[0].Host != "example.com" {
		t.Errorf("expected host 'example.com', got '%s'", ing.Spec.Rules[0].Host)
	}
}

func TestReconcileIngressPreservesConfiguredPathType(t *testing.T) {
	s := runtime.NewScheme()
	_ = scheme.AddToScheme(s)
	_ = vllmv1alpha1.AddToScheme(s)

	tests := []struct {
		name     string
		pathType string
		want     networkingv1.PathType
	}{
		{name: "omitted defaults to Prefix", pathType: "", want: networkingv1.PathTypePrefix},
		{name: "Prefix passes through", pathType: "Prefix", want: networkingv1.PathTypePrefix},
		{name: "Exact passes through", pathType: "Exact", want: networkingv1.PathTypeExact},
		{
			name:     "ImplementationSpecific is preserved",
			pathType: "ImplementationSpecific",
			want:     networkingv1.PathTypeImplementationSpecific,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			sr := &vllmv1alpha1.SemanticRouter{
				ObjectMeta: metav1.ObjectMeta{
					Name:      "test",
					Namespace: "default",
				},
				Spec: vllmv1alpha1.SemanticRouterSpec{
					Ingress: vllmv1alpha1.IngressSpec{
						Enabled: func() *bool { b := true; return &b }(),
						Hosts: []vllmv1alpha1.IngressHost{
							{
								Host: "example.com",
								Paths: []vllmv1alpha1.IngressPath{
									{
										Path:     "/help(/|$)(.*)",
										PathType: tt.pathType,
									},
								},
							},
						},
					},
				},
			}

			cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr).Build()
			r := &SemanticRouterReconciler{
				Client: cl,
				Scheme: s,
			}

			if err := r.reconcileIngress(context.Background(), sr, GatewayModeStandalone); err != nil {
				t.Fatalf("reconcileIngress() failed: %v", err)
			}

			ing := &networkingv1.Ingress{}
			err := cl.Get(context.Background(), types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, ing)
			if err != nil {
				t.Fatalf("ingress not found: %v", err)
			}

			if len(ing.Spec.Rules) != 1 || len(ing.Spec.Rules[0].HTTP.Paths) != 1 {
				t.Fatalf("expected 1 rule with 1 path, got %d rule(s)", len(ing.Spec.Rules))
			}

			got := ing.Spec.Rules[0].HTTP.Paths[0].PathType
			if got == nil {
				t.Fatal("reconciled path has no pathType")
			}
			if *got != tt.want {
				t.Errorf("reconciled pathType = %q, want %q", *got, tt.want)
			}
			if path := ing.Spec.Rules[0].HTTP.Paths[0].Path; path != "/help(/|$)(.*)" {
				t.Errorf("reconciled path = %q, want %q", path, "/help(/|$)(.*)")
			}
		})
	}
}

func TestReconcileServiceAccount(t *testing.T) {
	s := runtime.NewScheme()
	_ = scheme.AddToScheme(s)
	_ = vllmv1alpha1.AddToScheme(s)

	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "test",
			Namespace: "default",
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			ServiceAccount: vllmv1alpha1.ServiceAccountSpec{
				Create: func() *bool { b := true; return &b }(),
			},
		},
	}

	cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr).Build()
	r := &SemanticRouterReconciler{
		Client: cl,
		Scheme: s,
	}

	// Test service account creation
	err := r.reconcileServiceAccount(context.Background(), sr)
	if err != nil {
		t.Fatalf("reconcileServiceAccount() failed: %v", err)
	}

	// Verify service account was created
	sa := &corev1.ServiceAccount{}
	err = cl.Get(context.Background(), types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, sa)
	if err != nil {
		t.Fatalf("service account not found: %v", err)
	}

	if sa.Name != "test" {
		t.Errorf("expected name 'test', got '%s'", sa.Name)
	}
}

func TestReconcileConfigMap(t *testing.T) {
	s := runtime.NewScheme()
	_ = scheme.AddToScheme(s)
	_ = vllmv1alpha1.AddToScheme(s)

	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "test",
			Namespace: "default",
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{},
	}

	cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr).Build()
	r := &SemanticRouterReconciler{
		Client: cl,
		Scheme: s,
	}

	// Test configmap creation
	err := r.reconcileConfigMap(context.Background(), sr)
	if err != nil {
		t.Fatalf("reconcileConfigMap() failed: %v", err)
	}

	// Verify configmap was created
	cm := &corev1.ConfigMap{}
	err = cl.Get(context.Background(), types.NamespacedName{Name: sr.Name + "-config", Namespace: sr.Namespace}, cm)
	if err != nil {
		t.Fatalf("configmap not found: %v", err)
	}

	if _, ok := cm.Data["config.yaml"]; !ok {
		t.Error("expected config.yaml key in configmap")
	}

	if _, ok := cm.Data["tools_db.json"]; !ok {
		t.Error("expected tools_db.json key in configmap")
	}
}

func TestGetContainerSecurityContext(t *testing.T) {
	s := runtime.NewScheme()
	_ = vllmv1alpha1.AddToScheme(s)

	tests := []struct {
		name        string
		isOpenShift bool
		sr          *vllmv1alpha1.SemanticRouter
		wantUser    bool
	}{
		{
			name:        "OpenShift platform",
			isOpenShift: true,
			sr:          &vllmv1alpha1.SemanticRouter{Spec: vllmv1alpha1.SemanticRouterSpec{}},
			wantUser:    false,
		},
		{
			name:        "Standard Kubernetes",
			isOpenShift: false,
			sr:          &vllmv1alpha1.SemanticRouter{Spec: vllmv1alpha1.SemanticRouterSpec{}},
			wantUser:    true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := &SemanticRouterReconciler{
				Scheme:      s,
				isOpenShift: &tt.isOpenShift,
			}

			sc := r.getContainerSecurityContext(tt.sr)
			if sc == nil {
				t.Fatal("getContainerSecurityContext() returned nil")
			}

			hasUser := sc.RunAsUser != nil
			if hasUser != tt.wantUser {
				t.Errorf("expected runAsUser set=%v, got=%v", tt.wantUser, hasUser)
			}

			// All platforms should drop ALL capabilities
			if sc.Capabilities == nil || len(sc.Capabilities.Drop) == 0 {
				t.Error("expected capabilities to drop ALL")
			}

			// All platforms should not allow privilege escalation
			if sc.AllowPrivilegeEscalation == nil || *sc.AllowPrivilegeEscalation {
				t.Error("expected allowPrivilegeEscalation to be false")
			}
		})
	}
}
