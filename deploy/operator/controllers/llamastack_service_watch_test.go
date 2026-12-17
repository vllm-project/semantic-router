package controllers

import (
	"testing"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/util/workqueue"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/event"
	"sigs.k8s.io/controller-runtime/pkg/handler"
	"sigs.k8s.io/controller-runtime/pkg/reconcile"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
)

func llamaStackBackend(discoveryLabels map[string]string) vllmv1alpha1.VLLMBackend {
	return vllmv1alpha1.VLLMBackend{Type: "llamastack", DiscoveryLabels: discoveryLabels}
}

func newLlamaStackWatchRouter(namespace, name string, backends ...vllmv1alpha1.VLLMBackend) *vllmv1alpha1.SemanticRouter {
	router := &vllmv1alpha1.SemanticRouter{ObjectMeta: metav1.ObjectMeta{Namespace: namespace, Name: name}}
	for _, backend := range backends {
		router.Spec.VLLMEndpoints = append(router.Spec.VLLMEndpoints, vllmv1alpha1.VLLMEndpointSpec{Backend: backend})
	}
	return router
}

func newLlamaStackWatchReconciler(t *testing.T, objects ...client.Object) *SemanticRouterReconciler {
	t.Helper()
	s := runtime.NewScheme()
	if err := vllmv1alpha1.AddToScheme(s); err != nil {
		t.Fatal(err)
	}
	return &SemanticRouterReconciler{Client: fake.NewClientBuilder().WithScheme(s).WithObjects(objects...).Build()}
}

func newLlamaStackService(serviceLabels map[string]string, port int32) *corev1.Service {
	return &corev1.Service{
		ObjectMeta: metav1.ObjectMeta{Name: "llama-stack-fixture", Namespace: "models", Labels: serviceLabels},
		Spec:       corev1.ServiceSpec{Ports: []corev1.ServicePort{{Name: "http", Port: port}}},
	}
}

func TestLlamaStackServiceRequestsSelectingRouters(t *testing.T) {
	selector := map[string]string{"app": "llama-stack-fixture"}
	first := newLlamaStackWatchRouter("models", "first", llamaStackBackend(selector))
	mixed := newLlamaStackWatchRouter("models", "mixed",
		vllmv1alpha1.VLLMBackend{Type: "kserve", InferenceServiceName: "model"},
		llamaStackBackend(selector),
	)
	r := newLlamaStackWatchReconciler(t, first, mixed,
		newLlamaStackWatchRouter("other", "cross-namespace", llamaStackBackend(selector)),
		newLlamaStackWatchRouter("models", "other-labels", llamaStackBackend(map[string]string{"app": "other"})),
		newLlamaStackWatchRouter("models", "more-labels", llamaStackBackend(map[string]string{"app": "llama-stack-fixture", "tier": "gold"})),
		newLlamaStackWatchRouter("models", "kserve-only", vllmv1alpha1.VLLMBackend{Type: "kserve", InferenceServiceName: "llama-stack-fixture"}),
		newLlamaStackWatchRouter("models", "explicit-service", vllmv1alpha1.VLLMBackend{
			Type:    "service",
			Service: &vllmv1alpha1.ServiceBackend{Name: "llama-stack-fixture", Port: 8000},
		}),
	)

	service := newLlamaStackService(map[string]string{"app": "llama-stack-fixture", "version": "v1"}, 8000)
	requests := r.routersForLlamaStackService(t.Context(), service)
	if len(requests) != 2 {
		t.Fatalf("expected two selecting SemanticRouters, got %v", requests)
	}
	matched := map[client.ObjectKey]bool{}
	for _, request := range requests {
		matched[request.NamespacedName] = true
	}
	if !matched[client.ObjectKeyFromObject(first)] || !matched[client.ObjectKeyFromObject(mixed)] {
		t.Fatalf("expected requests for first and mixed, got %v", requests)
	}
}

func TestLlamaStackServiceWithoutLabelsRequestsNothing(t *testing.T) {
	r := newLlamaStackWatchReconciler(t,
		newLlamaStackWatchRouter("models", "first", llamaStackBackend(map[string]string{"app": "llama-stack-fixture"})),
	)
	if requests := r.routersForLlamaStackService(t.Context(), newLlamaStackService(nil, 8000)); len(requests) != 0 {
		t.Fatalf("expected no requests for an unlabeled Service, got %v", requests)
	}
}

func TestLlamaStackServiceUpdateEnqueuesSelectingRouter(t *testing.T) {
	selector := map[string]string{"app": "llama-stack-fixture"}
	router := newLlamaStackWatchRouter("models", "llama-stack-port", llamaStackBackend(selector))
	r := newLlamaStackWatchReconciler(t, router)
	eventHandler := handler.EnqueueRequestsFromMapFunc(r.routersForLlamaStackService)

	for name, update := range map[string]struct{ oldService, newService *corev1.Service }{
		"port change":   {newLlamaStackService(selector, 8000), newLlamaStackService(selector, 8001)},
		"labels change": {newLlamaStackService(selector, 8000), newLlamaStackService(map[string]string{"app": "renamed"}, 8000)},
	} {
		t.Run(name, func(t *testing.T) {
			queue := workqueue.NewTypedRateLimitingQueue(workqueue.DefaultTypedControllerRateLimiter[reconcile.Request]())
			defer queue.ShutDown()

			eventHandler.Update(t.Context(), event.UpdateEvent{ObjectOld: update.oldService, ObjectNew: update.newService}, queue)

			if queue.Len() != 1 {
				t.Fatalf("expected one queued request, got %d", queue.Len())
			}
			request, _ := queue.Get()
			if request.NamespacedName != client.ObjectKeyFromObject(router) {
				t.Fatalf("expected a request for %v, got %v", client.ObjectKeyFromObject(router), request)
			}
		})
	}
}
