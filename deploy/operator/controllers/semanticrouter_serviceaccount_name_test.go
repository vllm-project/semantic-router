package controllers

import (
	"context"
	"path/filepath"
	"testing"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/kubernetes/scheme"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
)

// The pod template and the ServiceAccount reconcile each worked out the
// ServiceAccount's name, and only the reconcile looked at create. A CR with
// create false and no name got pods that name a ServiceAccount after the
// SemanticRouter, which nothing creates, and the ReplicaSet could not create
// them. Each shape goes through the CRD's defaults, as it does on a cluster.
// The pods must name the ServiceAccount the operator creates, the one the CR
// names, or none, which is the namespace's default.
func TestPodsNameAServiceAccountThatExists(t *testing.T) {
	structural := loadSemanticRouterStructural(t, filepath.Join("..", "config", "crd", "bases", "vllm.ai_semanticrouters.yaml"))
	cases := []struct {
		name string
		// serviceAccount is what the CR wrote, nil when it left the object out.
		serviceAccount map[string]interface{}
		// wantPods is the ServiceAccount the pod template names.
		wantPods string
		// wantCreated is the ServiceAccount the operator creates, if any.
		wantCreated string
	}{
		{name: "omitted", wantPods: "router", wantCreated: "router"},
		{
			name:           "create",
			serviceAccount: map[string]interface{}{"create": true},
			wantPods:       "router",
			wantCreated:    "router",
		},
		{
			name:           "create with a name",
			serviceAccount: map[string]interface{}{"create": true, "name": "custom"},
			wantPods:       "custom",
			wantCreated:    "custom",
		},
		{
			name:           "no create with a name",
			serviceAccount: map[string]interface{}{"create": false, "name": "existing"},
			wantPods:       "existing",
		},
		{
			name:           "no create without a name",
			serviceAccount: map[string]interface{}{"create": false},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			spec := map[string]interface{}{}
			if tc.serviceAccount != nil {
				spec["serviceAccount"] = tc.serviceAccount
			}
			sr := admitSemanticRouter(t, structural, spec)

			s := runtime.NewScheme()
			_ = scheme.AddToScheme(s)
			_ = vllmv1alpha1.AddToScheme(s)
			cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr).Build()
			r := &SemanticRouterReconciler{Client: cl, Scheme: s}
			ctx := context.Background()

			if err := r.reconcileServiceAccount(ctx, sr); err != nil {
				t.Fatalf("reconcileServiceAccount: %v", err)
			}
			list := &corev1.ServiceAccountList{}
			if err := cl.List(ctx, list, client.InNamespace(sr.Namespace)); err != nil {
				t.Fatalf("list ServiceAccounts: %v", err)
			}
			var created []string
			for _, sa := range list.Items {
				created = append(created, sa.Name)
			}
			switch {
			case tc.wantCreated == "" && len(created) != 0:
				t.Errorf("operator created ServiceAccounts %v, want none", created)
			case tc.wantCreated != "" && (len(created) != 1 || created[0] != tc.wantCreated):
				t.Errorf("operator created ServiceAccounts %v, want [%s]", created, tc.wantCreated)
			}

			pods := r.generateDeployment(sr, GatewayModeStandalone).Spec.Template.Spec.ServiceAccountName
			if pods != tc.wantPods {
				t.Errorf("pods name ServiceAccount %q, want %q", pods, tc.wantPods)
			}
		})
	}
}

// A CR that omits serviceAccount reaches the reconciler with create unset when
// the installed CRD is from before the object defaulted to {}. Nothing is
// created then, so the pods name nothing either.
func TestPodsNameNoServiceAccountWhenCreateIsUnset(t *testing.T) {
	sr := &vllmv1alpha1.SemanticRouter{ObjectMeta: metav1.ObjectMeta{Name: "router", Namespace: "default"}}
	if createsServiceAccount(sr) {
		t.Fatal("an unset create must not create a ServiceAccount")
	}
	if name := serviceAccountName(sr); name != "" {
		t.Errorf("pods name ServiceAccount %q, want none", name)
	}
}
