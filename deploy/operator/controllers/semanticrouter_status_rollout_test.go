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
	"testing"

	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes/scheme"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
)

func TestDeploymentRolloutState(t *testing.T) {
	one := int32(1)
	tests := []struct {
		name       string
		deployment appsv1.Deployment
		want       *deploymentRollout
	}{
		{
			name: "complete",
			deployment: appsv1.Deployment{
				ObjectMeta: metav1.ObjectMeta{Generation: 2},
				Spec:       appsv1.DeploymentSpec{Replicas: &one},
				Status: appsv1.DeploymentStatus{
					ObservedGeneration: 2, Replicas: 1, ReadyReplicas: 1, UpdatedReplicas: 1, AvailableReplicas: 1,
				},
			},
		},
		{
			name: "spec_not_observed",
			deployment: appsv1.Deployment{
				ObjectMeta: metav1.ObjectMeta{Generation: 3},
				Spec:       appsv1.DeploymentSpec{Replicas: &one},
				Status: appsv1.DeploymentStatus{
					ObservedGeneration: 2, Replicas: 1, ReadyReplicas: 1, UpdatedReplicas: 1, AvailableReplicas: 1,
				},
			},
			want: &deploymentRollout{
				status:  metav1.ConditionTrue,
				reason:  "RolloutInProgress",
				message: "Waiting for the Deployment controller to observe the latest spec",
			},
		},
		{
			name: "new_replica_blocked",
			deployment: appsv1.Deployment{
				ObjectMeta: metav1.ObjectMeta{Generation: 2},
				Spec:       appsv1.DeploymentSpec{Replicas: &one},
				Status: appsv1.DeploymentStatus{
					ObservedGeneration: 2, Replicas: 1, ReadyReplicas: 1, UpdatedReplicas: 0, AvailableReplicas: 1,
				},
			},
			want: &deploymentRollout{
				status:  metav1.ConditionTrue,
				reason:  "RolloutInProgress",
				message: "0 out of 1 new replicas have been updated",
			},
		},
		{
			name: "old_replica_terminating",
			deployment: appsv1.Deployment{
				ObjectMeta: metav1.ObjectMeta{Generation: 2},
				Spec:       appsv1.DeploymentSpec{Replicas: &one},
				Status: appsv1.DeploymentStatus{
					ObservedGeneration: 2, Replicas: 2, ReadyReplicas: 2, UpdatedReplicas: 1, AvailableReplicas: 2,
				},
			},
			want: &deploymentRollout{
				status:  metav1.ConditionTrue,
				reason:  "RolloutInProgress",
				message: "1 old replicas are pending termination",
			},
		},
		{
			name: "updated_replica_not_available",
			deployment: appsv1.Deployment{
				ObjectMeta: metav1.ObjectMeta{Generation: 2},
				Spec:       appsv1.DeploymentSpec{Replicas: &one},
				Status: appsv1.DeploymentStatus{
					ObservedGeneration: 2, Replicas: 1, ReadyReplicas: 1, UpdatedReplicas: 1, AvailableReplicas: 0,
				},
			},
			want: &deploymentRollout{
				status:  metav1.ConditionTrue,
				reason:  "RolloutInProgress",
				message: "0 of 1 updated replicas are available",
			},
		},
		{
			name: "progress_deadline_exceeded",
			deployment: appsv1.Deployment{
				ObjectMeta: metav1.ObjectMeta{Generation: 2},
				Spec:       appsv1.DeploymentSpec{Replicas: &one},
				Status: appsv1.DeploymentStatus{
					ObservedGeneration: 2, Replicas: 1, ReadyReplicas: 1, UpdatedReplicas: 0, AvailableReplicas: 1,
					Conditions: []appsv1.DeploymentCondition{{
						Type:    appsv1.DeploymentProgressing,
						Status:  corev1.ConditionFalse,
						Reason:  "ProgressDeadlineExceeded",
						Message: `ReplicaSet "router-new" has timed out progressing.`,
					}},
				},
			},
			want: &deploymentRollout{
				status:  metav1.ConditionFalse,
				reason:  "ProgressDeadlineExceeded",
				message: `ReplicaSet "router-new" has timed out progressing.`,
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := deploymentRolloutState(&tt.deployment)
			if (got == nil) != (tt.want == nil) || (got != nil && *got != *tt.want) {
				t.Fatalf("deploymentRolloutState() = %+v, want %+v", got, tt.want)
			}
		})
	}
}

// A single-replica Router whose image update is blocked (for example by a Pod
// quota) keeps its old Pod ready. The status must not report the new
// generation as Running until the Deployment has rolled it out.
func TestUpdateStatusReportsBlockedRollout(t *testing.T) {
	s := runtime.NewScheme()
	_ = scheme.AddToScheme(s)
	_ = vllmv1alpha1.AddToScheme(s)
	key := types.NamespacedName{Name: "test", Namespace: "default"}
	one := int32(1)

	sr := &vllmv1alpha1.SemanticRouter{ObjectMeta: metav1.ObjectMeta{Name: "test", Namespace: "default"}}
	deployment := &appsv1.Deployment{
		ObjectMeta: metav1.ObjectMeta{Name: "test", Namespace: "default"},
		Spec:       appsv1.DeploymentSpec{Replicas: &one},
		Status: appsv1.DeploymentStatus{
			Replicas: 1, ReadyReplicas: 1, UpdatedReplicas: 0, AvailableReplicas: 1,
		},
	}
	cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr, deployment).WithStatusSubresource(sr, deployment).Build()
	r := &SemanticRouterReconciler{Client: cl, Scheme: s}

	runUpdateStatus := func(t *testing.T) *vllmv1alpha1.SemanticRouter {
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

	blocked := runUpdateStatus(t)
	if blocked.Status.Phase != "Progressing" {
		t.Errorf("blocked rollout: phase=%q, want Progressing", blocked.Status.Phase)
	}
	available := meta.FindStatusCondition(blocked.Status.Conditions, typeAvailableSemanticRouter)
	if available == nil || available.Status != metav1.ConditionTrue {
		t.Errorf("blocked rollout: the old revision still serves, want Available=True, got %+v", available)
	}
	progressing := meta.FindStatusCondition(blocked.Status.Conditions, typeProgressingSemanticRouter)
	if progressing == nil || progressing.Status != metav1.ConditionTrue || progressing.Reason != "RolloutInProgress" ||
		progressing.Message != "0 out of 1 new replicas have been updated" {
		t.Errorf("blocked rollout: Progressing=%+v, want True/RolloutInProgress", progressing)
	}

	// The quota is raised and the Deployment finishes the rollout.
	current := &appsv1.Deployment{}
	if err := cl.Get(context.Background(), key, current); err != nil {
		t.Fatalf("get Deployment: %v", err)
	}
	patched := current.DeepCopy()
	patched.Status.UpdatedReplicas = 1
	if err := cl.Status().Patch(context.Background(), patched, client.MergeFrom(current)); err != nil {
		t.Fatalf("patch Deployment status: %v", err)
	}

	done := runUpdateStatus(t)
	if done.Status.Phase != "Running" {
		t.Errorf("completed rollout: phase=%q, want Running", done.Status.Phase)
	}
	if c := meta.FindStatusCondition(done.Status.Conditions, typeProgressingSemanticRouter); c != nil {
		t.Errorf("completed rollout: stale Progressing condition %+v", c)
	}
	available = meta.FindStatusCondition(done.Status.Conditions, typeAvailableSemanticRouter)
	if available == nil || available.Status != metav1.ConditionTrue || available.Reason != "AllReplicasReady" {
		t.Errorf("completed rollout: Available=%+v, want True/AllReplicasReady", available)
	}
}

// A rollout past its progress deadline must say so whatever the number of
// ready replicas, including a first rollout whose Pod never starts.
func TestUpdateStatusReportsProgressDeadlineWithoutAllReplicasReady(t *testing.T) {
	deadline := appsv1.DeploymentCondition{
		Type:    appsv1.DeploymentProgressing,
		Status:  corev1.ConditionFalse,
		Reason:  "ProgressDeadlineExceeded",
		Message: `ReplicaSet "test-1" has timed out progressing.`,
	}
	tests := []struct {
		name          string
		replicas      int32
		ready         int32
		wantPhase     string
		wantAvailable metav1.ConditionStatus
	}{
		{name: "no_replica_ready", replicas: 1, ready: 0, wantPhase: "Pending", wantAvailable: metav1.ConditionFalse},
		{name: "some_replicas_ready", replicas: 2, ready: 1, wantPhase: "Progressing"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := runtime.NewScheme()
			_ = scheme.AddToScheme(s)
			_ = vllmv1alpha1.AddToScheme(s)
			key := types.NamespacedName{Name: "test", Namespace: "default"}

			sr := &vllmv1alpha1.SemanticRouter{ObjectMeta: metav1.ObjectMeta{Name: "test", Namespace: "default"}}
			deployment := &appsv1.Deployment{
				ObjectMeta: metav1.ObjectMeta{Name: "test", Namespace: "default"},
				Spec:       appsv1.DeploymentSpec{Replicas: &tt.replicas},
				Status: appsv1.DeploymentStatus{
					Replicas: tt.replicas, ReadyReplicas: tt.ready, UpdatedReplicas: tt.replicas, AvailableReplicas: tt.ready,
					Conditions: []appsv1.DeploymentCondition{deadline},
				},
			}
			cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr, deployment).WithStatusSubresource(sr, deployment).Build()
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

			if got.Status.Phase != tt.wantPhase {
				t.Errorf("phase=%q, want %q", got.Status.Phase, tt.wantPhase)
			}
			progressing := meta.FindStatusCondition(got.Status.Conditions, typeProgressingSemanticRouter)
			if progressing == nil || progressing.Status != metav1.ConditionFalse ||
				progressing.Reason != "ProgressDeadlineExceeded" || progressing.Message != deadline.Message {
				t.Errorf("Progressing=%+v, want False/ProgressDeadlineExceeded", progressing)
			}
			if tt.wantAvailable != "" {
				available := meta.FindStatusCondition(got.Status.Conditions, typeAvailableSemanticRouter)
				if available == nil || available.Status != tt.wantAvailable {
					t.Errorf("Available=%+v, want %s", available, tt.wantAvailable)
				}
			}
		})
	}
}

// A deadline the Deployment reported before its latest spec change belongs to
// the previous revision, so it must not be reported for the new one.
func TestUpdateStatusIgnoresDeadlineOfUnobservedSpec(t *testing.T) {
	tests := []struct {
		name            string
		replicas        int32
		ready           int32
		wantProgressing *metav1.Condition
	}{
		{name: "no_replica_ready", replicas: 1, ready: 0},
		{name: "some_replicas_ready", replicas: 2, ready: 1, wantProgressing: &metav1.Condition{
			Status: metav1.ConditionTrue, Reason: "Progressing", Message: "1/2 replicas ready",
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := runtime.NewScheme()
			_ = scheme.AddToScheme(s)
			_ = vllmv1alpha1.AddToScheme(s)
			key := types.NamespacedName{Name: "test", Namespace: "default"}

			sr := &vllmv1alpha1.SemanticRouter{ObjectMeta: metav1.ObjectMeta{Name: "test", Namespace: "default"}}
			deployment := &appsv1.Deployment{
				ObjectMeta: metav1.ObjectMeta{Name: "test", Namespace: "default", Generation: 3},
				Spec:       appsv1.DeploymentSpec{Replicas: &tt.replicas},
				Status: appsv1.DeploymentStatus{
					ObservedGeneration: 2,
					Replicas:           tt.replicas, ReadyReplicas: tt.ready, UpdatedReplicas: tt.replicas, AvailableReplicas: tt.ready,
					Conditions: []appsv1.DeploymentCondition{{
						Type:    appsv1.DeploymentProgressing,
						Status:  corev1.ConditionFalse,
						Reason:  "ProgressDeadlineExceeded",
						Message: `ReplicaSet "test-1" has timed out progressing.`,
					}},
				},
			}
			cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr, deployment).WithStatusSubresource(sr, deployment).Build()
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

			progressing := meta.FindStatusCondition(got.Status.Conditions, typeProgressingSemanticRouter)
			if tt.wantProgressing == nil {
				if progressing != nil {
					t.Errorf("Progressing=%+v, want none", progressing)
				}
				return
			}
			if progressing == nil || progressing.Status != tt.wantProgressing.Status ||
				progressing.Reason != tt.wantProgressing.Reason || progressing.Message != tt.wantProgressing.Message {
				t.Errorf("Progressing=%+v, want %s/%s %q", progressing,
					tt.wantProgressing.Status, tt.wantProgressing.Reason, tt.wantProgressing.Message)
			}
		})
	}
}
