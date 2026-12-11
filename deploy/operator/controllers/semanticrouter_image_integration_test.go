//go:build integration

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
	"os"
	"path/filepath"
	"strings"
	"testing"

	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes/scheme"
	"k8s.io/utils/ptr"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/envtest"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
)

// Run with -tags=integration and KUBEBUILDER_ASSETS pointing to setup-envtest's
// Kubernetes binaries.
// envtest provides real CRD admission and persisted reconciliation objects; it
// does not run workload controllers, kubelets, or registry pulls.
func TestRouterImageAdmissionAndReconciliation(t *testing.T) {
	if os.Getenv("KUBEBUILDER_ASSETS") == "" {
		t.Fatal("set KUBEBUILDER_ASSETS to run the API-server integration test")
	}
	env := &envtest.Environment{CRDDirectoryPaths: []string{filepath.Join("..", "config", "crd", "bases")}, ErrorIfCRDPathMissing: true}
	cfg, startErr := env.Start()
	if startErr != nil {
		t.Fatal(startErr)
	}
	t.Cleanup(func() {
		if err := env.Stop(); err != nil {
			t.Error(err)
		}
	})
	s := runtime.NewScheme()
	if err := scheme.AddToScheme(s); err != nil {
		t.Fatal(err)
	}
	if err := vllmv1alpha1.AddToScheme(s); err != nil {
		t.Fatal(err)
	}
	cl, clientErr := client.New(cfg, client.Options{Scheme: s})
	if clientErr != nil {
		t.Fatal(clientErr)
	}
	ctx := context.Background()
	ns := &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{GenerateName: "router-image-"}}
	if err := cl.Create(ctx, ns); err != nil {
		t.Fatal(err)
	}
	const repo = "registry.example.invalid:5000/router"
	digest := "@sha256:" + strings.Repeat("a", 64)
	for _, tc := range []struct {
		name, repository string
		tag              *string
		want             string
	}{
		{"digest-default", repo + digest, nil, repo + digest},
		{"tag-digest-default", repo + ":v1" + digest, nil, repo + ":v1" + digest},
		{"digest-empty", repo + digest, ptr.To(""), repo + digest},
		{"ordinary-tag", repo, ptr.To("v1"), repo + ":v1"},
		{"ordinary-default", repo, nil, repo + ":latest"},
		{"ordinary-empty", repo, ptr.To(""), repo},
	} {
		t.Run(tc.name, func(t *testing.T) {
			image := map[string]interface{}{"repository": tc.repository, "pullPolicy": "Never"}
			if tc.tag != nil {
				image["tag"] = *tc.tag
			}
			// Unstructured creation preserves explicit empty tag, unlike omitempty on
			// the typed ImageSpec. Omitted tags must be defaulted by the API server.
			obj := &unstructured.Unstructured{Object: map[string]interface{}{
				"apiVersion": "vllm.ai/v1alpha1", "kind": "SemanticRouter",
				"metadata": map[string]interface{}{"name": tc.name, "namespace": ns.Name},
				"spec":     map[string]interface{}{"image": image, "persistence": map[string]interface{}{"enabled": false}},
			}}
			if err := cl.Create(ctx, obj); err != nil {
				t.Fatal(err)
			}
			key := types.NamespacedName{Name: tc.name, Namespace: ns.Name}
			r := &SemanticRouterReconciler{Client: cl, Scheme: s}
			// The first reconcile initializes status and requeues; the next runs the
			// normal owned-resource reconciliation, including Deployment creation.
			for range 2 {
				if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil {
					t.Fatal(err)
				}
			}
			sr := &vllmv1alpha1.SemanticRouter{}
			if err := cl.Get(ctx, key, sr); err != nil {
				t.Fatal(err)
			}
			wantTag := "latest"
			if tc.tag != nil {
				wantTag = *tc.tag
			}
			if sr.Spec.Image.Tag != wantTag {
				t.Fatalf("admitted tag = %q, want %q", sr.Spec.Image.Tag, wantTag)
			}
			deployment := &appsv1.Deployment{}
			if err := cl.Get(ctx, key, deployment); err != nil {
				t.Fatal(err)
			}
			got := deployment.Spec.Template.Spec.Containers[0].Image
			t.Logf("admitted tag=%q deployment image=%s", sr.Spec.Image.Tag, got)
			if got != tc.want {
				t.Fatalf("image = %q, want %q", got, tc.want)
			}
			// Reconcile the persisted Deployment once more to cover its update path.
			if _, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key}); err != nil {
				t.Fatal(err)
			}
			if err := cl.Get(ctx, key, deployment); err != nil {
				t.Fatal(err)
			}
			if got := deployment.Spec.Template.Spec.Containers[0].Image; got != tc.want {
				t.Fatalf("updated image = %q, want %q", got, tc.want)
			}
		})
	}
}
