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
	"maps"
	"testing"

	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	networkingv1 "k8s.io/api/networking/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/kubernetes/scheme"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
)

const (
	// otherActorAnnotation is a key the SemanticRouter never names, written by
	// someone other than the Operator.
	otherActorAnnotation = "example.com/owner"
	// restartedAtAnnotation is the key kubectl rollout restart writes on the
	// pod template.
	restartedAtAnnotation = "kubectl.kubernetes.io/restartedAt"
)

func TestMergeManagedAnnotations(t *testing.T) {
	cases := []struct {
		name    string
		current map[string]string
		desired map[string]string
		record  string
		want    map[string]string
	}{
		{
			name:    "another actor's key is kept",
			current: map[string]string{otherActorAnnotation: "platform"},
			desired: map[string]string{"team": "ml"},
			want:    map[string]string{otherActorAnnotation: "platform", "team": "ml"},
		},
		{
			name:    "a desired key takes the desired value",
			current: map[string]string{"team": "old"},
			desired: map[string]string{"team": "ml"},
			record:  "team",
			want:    map[string]string{"team": "ml"},
		},
		{
			name:    "a recorded key that is no longer desired is removed",
			current: map[string]string{"team": "ml", "tier": "gold", otherActorAnnotation: "platform"},
			desired: map[string]string{"team": "ml"},
			record:  "team,tier",
			want:    map[string]string{"team": "ml", otherActorAnnotation: "platform"},
		},
		{
			name:    "without a record every current key is kept",
			current: map[string]string{"tier": "gold"},
			want:    map[string]string{"tier": "gold"},
		},
		{
			name: "nothing current and nothing desired",
			want: map[string]string{},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			current, desired := maps.Clone(tc.current), maps.Clone(tc.desired)
			got := mergeManagedAnnotations(tc.current, tc.desired, tc.record)
			if !maps.Equal(got, tc.want) {
				t.Errorf("merged annotations = %v, want %v", got, tc.want)
			}
			if !maps.Equal(tc.current, current) || !maps.Equal(tc.desired, desired) {
				t.Errorf("the merge changed its arguments: current %v, desired %v", tc.current, tc.desired)
			}
		})
	}
}

func TestRecordManagedAnnotations(t *testing.T) {
	const recordKey = "example.com/record"
	current := map[string]string{otherActorAnnotation: "platform", recordKey: "stale"}

	got := recordManagedAnnotations(current, recordKey, map[string]string{"tier": "gold", "team": "ml"})
	want := map[string]string{otherActorAnnotation: "platform", recordKey: "team,tier"}
	if !maps.Equal(got, want) {
		t.Errorf("recorded annotations = %v, want %v", got, want)
	}

	got = recordManagedAnnotations(current, recordKey, nil)
	want = map[string]string{otherActorAnnotation: "platform"}
	if !maps.Equal(got, want) {
		t.Errorf("with nothing to record the annotations = %v, want %v", got, want)
	}
	if current[recordKey] != "stale" {
		t.Errorf("recording changed its argument: %v", current)
	}
}

func managedAnnotationsTestReconciler(t *testing.T, sr *vllmv1alpha1.SemanticRouter) *SemanticRouterReconciler {
	t.Helper()
	s := runtime.NewScheme()
	if err := scheme.AddToScheme(s); err != nil {
		t.Fatal(err)
	}
	if err := vllmv1alpha1.AddToScheme(s); err != nil {
		t.Fatal(err)
	}
	return &SemanticRouterReconciler{Client: fake.NewClientBuilder().WithScheme(s).WithObjects(sr).Build(), Scheme: s}
}

// getOwned reads the object the SemanticRouter's reconcile created under the
// SemanticRouter's name.
func getOwned[T client.Object](t *testing.T, r *SemanticRouterReconciler, sr *vllmv1alpha1.SemanticRouter, obj T) T {
	t.Helper()
	if err := r.Get(context.Background(), client.ObjectKeyFromObject(sr), obj); err != nil {
		t.Fatalf("get %T: %v", obj, err)
	}
	return obj
}

// A platform controller that annotates every ServiceAccount is notified when
// its key disappears and writes it again, and the Operator is notified of that
// write. Replacing the annotations with the SemanticRouter's had the two undo
// each other without end.
func TestServiceAccountKeepsAnnotationsOfOtherActors(t *testing.T) {
	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{Name: "router", Namespace: "default"},
		Spec: vllmv1alpha1.SemanticRouterSpec{ServiceAccount: vllmv1alpha1.ServiceAccountSpec{
			Create:      ptr.To(true),
			Annotations: map[string]string{"team": "ml", "tier": "gold"},
		}},
	}
	r := managedAnnotationsTestReconciler(t, sr)
	ctx := context.Background()
	reconcile := func() *corev1.ServiceAccount {
		t.Helper()
		if err := r.reconcileServiceAccount(ctx, sr); err != nil {
			t.Fatalf("reconcileServiceAccount: %v", err)
		}
		return getOwned(t, r, sr, &corev1.ServiceAccount{})
	}

	sa := reconcile()
	want := map[string]string{"team": "ml", "tier": "gold", managedAnnotationsAnnotation: "team,tier"}
	if !maps.Equal(sa.Annotations, want) {
		t.Errorf("created ServiceAccount annotations = %v, want %v", sa.Annotations, want)
	}
	if len(sr.Spec.ServiceAccount.Annotations) != 2 {
		t.Fatalf("reconciliation changed the SemanticRouter's annotations: %v", sr.Spec.ServiceAccount.Annotations)
	}

	sa.Annotations[otherActorAnnotation] = "platform"
	if err := r.Update(ctx, sa); err != nil {
		t.Fatal(err)
	}
	annotated := getOwned(t, r, sr, &corev1.ServiceAccount{})
	sa = reconcile()
	if sa.Annotations[otherActorAnnotation] != "platform" {
		t.Errorf("reconcile removed another actor's annotation: %v", sa.Annotations)
	}
	if sa.ResourceVersion != annotated.ResourceVersion {
		t.Error("reconcile wrote a ServiceAccount whose own annotations had not changed")
	}

	sr.Spec.ServiceAccount.Annotations = map[string]string{"team": "data"}
	sa = reconcile()
	want = map[string]string{"team": "data", otherActorAnnotation: "platform", managedAnnotationsAnnotation: "team"}
	if !maps.Equal(sa.Annotations, want) {
		t.Errorf("after the SemanticRouter changed one key and dropped another, annotations = %v, want %v", sa.Annotations, want)
	}

	sr.Spec.ServiceAccount.Annotations = nil
	sa = reconcile()
	want = map[string]string{otherActorAnnotation: "platform"}
	if !maps.Equal(sa.Annotations, want) {
		t.Errorf("after the SemanticRouter dropped its annotations, annotations = %v, want %v", sa.Annotations, want)
	}
}

// kubectl rollout restart writes the restart time on the pod template. The
// write reaches the Operator as a Deployment change, and the reconcile that
// followed replaced the pod annotations with the SemanticRouter's, which put
// the previous template back and undid the restart.
func TestRolloutRestartSurvivesReconcile(t *testing.T) {
	r, sr := deploymentConfigTestRouter(t)
	ctx := context.Background()

	created := reconcileDeploymentConfigTest(t, r, sr, GatewayModeStandalone)
	if got, want := created.Annotations[managedPodAnnotationsAnnotation], "example.com/owner,"+deploymentConfigChecksumAnnotation; got != want {
		t.Errorf("Deployment records pod annotations %q, want %q", got, want)
	}
	if len(created.Spec.Template.Annotations) != 2 {
		t.Fatalf("pod template annotations = %v, want only the SemanticRouter's and the checksum", created.Spec.Template.Annotations)
	}

	created.Spec.Template.Annotations[restartedAtAnnotation] = "2026-11-30T06:00:00Z"
	if err := r.Update(ctx, created); err != nil {
		t.Fatal(err)
	}
	restarted := getOwned(t, r, sr, &appsv1.Deployment{})
	reconciled := reconcileDeploymentConfigTest(t, r, sr, GatewayModeStandalone)
	if reconciled.Spec.Template.Annotations[restartedAtAnnotation] == "" {
		t.Fatalf("reconcile undid the rollout restart: %v", reconciled.Spec.Template.Annotations)
	}
	if reconciled.ResourceVersion != restarted.ResourceVersion {
		t.Error("reconcile wrote a Deployment whose own fields had not changed")
	}

	sr.Spec.PodAnnotations = map[string]string{"example.com/team": "ml"}
	reconciled = reconcileDeploymentConfigTest(t, r, sr, GatewayModeStandalone)
	want := map[string]string{
		"example.com/team":                 "ml",
		restartedAtAnnotation:              "2026-11-30T06:00:00Z",
		deploymentConfigChecksumAnnotation: created.Spec.Template.Annotations[deploymentConfigChecksumAnnotation],
	}
	if !maps.Equal(reconciled.Spec.Template.Annotations, want) {
		t.Errorf("after the SemanticRouter replaced its pod annotation, pod template annotations = %v, want %v",
			reconciled.Spec.Template.Annotations, want)
	}
}

// A Deployment from an Operator that kept no record gets one on the first
// reconcile. That write must leave the pod template as it is: a changed
// template would restart every Router when the Operator is upgraded.
func TestRecordingPodAnnotationsLeavesThePodTemplate(t *testing.T) {
	r, sr := deploymentConfigTestRouter(t)
	ctx := context.Background()

	deployment := reconcileDeploymentConfigTest(t, r, sr, GatewayModeStandalone)
	deployment.Annotations = map[string]string{"deployment.kubernetes.io/revision": "1"}
	if err := r.Update(ctx, deployment); err != nil {
		t.Fatal(err)
	}
	before := getOwned(t, r, sr, &appsv1.Deployment{})

	after := reconcileDeploymentConfigTest(t, r, sr, GatewayModeStandalone)
	if after.Annotations[managedPodAnnotationsAnnotation] == "" {
		t.Errorf("reconcile recorded no pod annotations: %v", after.Annotations)
	}
	if after.Annotations["deployment.kubernetes.io/revision"] != "1" {
		t.Errorf("reconcile removed a Deployment annotation of another actor: %v", after.Annotations)
	}
	if !maps.Equal(after.Spec.Template.Annotations, before.Spec.Template.Annotations) {
		t.Errorf("recording changed the pod template annotations from %v to %v",
			before.Spec.Template.Annotations, after.Spec.Template.Annotations)
	}
}

// An Ingress controller reads its settings from the annotations. They were set
// when the Ingress was created and never again, so a change to
// spec.ingress.annotations took effect only once the Ingress was deleted.
func TestIngressAnnotationsFollowTheSemanticRouter(t *testing.T) {
	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{Name: "router", Namespace: "default"},
		Spec: vllmv1alpha1.SemanticRouterSpec{Ingress: vllmv1alpha1.IngressSpec{
			Enabled:     ptr.To(true),
			Annotations: map[string]string{"example.com/timeout": "30", "example.com/rewrite": "/"},
			Hosts: []vllmv1alpha1.IngressHost{{
				Host:  "router.example.com",
				Paths: []vllmv1alpha1.IngressPath{{Path: "/", PathType: string(networkingv1.PathTypePrefix)}},
			}},
		}},
	}
	r := managedAnnotationsTestReconciler(t, sr)
	ctx := context.Background()
	reconcile := func() *networkingv1.Ingress {
		t.Helper()
		if err := r.reconcileIngress(ctx, sr, GatewayModeStandalone); err != nil {
			t.Fatalf("reconcileIngress: %v", err)
		}
		return getOwned(t, r, sr, &networkingv1.Ingress{})
	}

	ing := reconcile()
	want := map[string]string{
		"example.com/timeout":        "30",
		"example.com/rewrite":        "/",
		managedAnnotationsAnnotation: "example.com/rewrite,example.com/timeout",
	}
	if !maps.Equal(ing.Annotations, want) {
		t.Errorf("created Ingress annotations = %v, want %v", ing.Annotations, want)
	}

	ing.Annotations[otherActorAnnotation] = "platform"
	if err := r.Update(ctx, ing); err != nil {
		t.Fatal(err)
	}
	annotated := getOwned(t, r, sr, &networkingv1.Ingress{})
	if ing = reconcile(); ing.ResourceVersion != annotated.ResourceVersion {
		t.Error("reconcile wrote an Ingress whose own fields had not changed")
	}

	sr.Spec.Ingress.Annotations = map[string]string{"example.com/timeout": "60"}
	ing = reconcile()
	want = map[string]string{
		"example.com/timeout":        "60",
		otherActorAnnotation:         "platform",
		managedAnnotationsAnnotation: "example.com/timeout",
	}
	if !maps.Equal(ing.Annotations, want) {
		t.Errorf("after the SemanticRouter changed one key and dropped another, annotations = %v, want %v", ing.Annotations, want)
	}
}

// An Ingress from an Operator that kept no record still takes a changed value.
// A key the SemanticRouter dropped before the record existed stays, because
// nothing tells it from another actor's.
func TestIngressWithoutARecordTakesChangedAnnotations(t *testing.T) {
	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{Name: "router", Namespace: "default"},
		Spec: vllmv1alpha1.SemanticRouterSpec{Ingress: vllmv1alpha1.IngressSpec{
			Enabled:     ptr.To(true),
			Annotations: map[string]string{"example.com/timeout": "60"},
		}},
	}
	r := managedAnnotationsTestReconciler(t, sr)
	ctx := context.Background()
	existing := &networkingv1.Ingress{ObjectMeta: metav1.ObjectMeta{
		Name:        sr.Name,
		Namespace:   sr.Namespace,
		Annotations: map[string]string{"example.com/timeout": "30", "example.com/rewrite": "/"},
	}}
	if err := r.Create(ctx, existing); err != nil {
		t.Fatal(err)
	}

	if err := r.reconcileIngress(ctx, sr, GatewayModeStandalone); err != nil {
		t.Fatalf("reconcileIngress: %v", err)
	}
	ing := getOwned(t, r, sr, &networkingv1.Ingress{})
	want := map[string]string{
		"example.com/timeout":        "60",
		"example.com/rewrite":        "/",
		managedAnnotationsAnnotation: "example.com/timeout",
	}
	if !maps.Equal(ing.Annotations, want) {
		t.Errorf("Ingress annotations = %v, want %v", ing.Annotations, want)
	}
}
