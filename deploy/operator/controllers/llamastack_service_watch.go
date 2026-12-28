package controllers

import (
	"context"

	"k8s.io/apimachinery/pkg/labels"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/log"
	"sigs.k8s.io/controller-runtime/pkg/reconcile"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
)

// selectsLlamaStackService reports whether one of the router's llamastack
// backends selects a Service with these labels through its discoveryLabels.
func selectsLlamaStackService(router *vllmv1alpha1.SemanticRouter, serviceLabels labels.Set) bool {
	for _, endpoint := range router.Spec.VLLMEndpoints {
		backend := endpoint.Backend
		if backend.Type != "llamastack" || len(backend.DiscoveryLabels) == 0 {
			continue
		}
		if labels.SelectorFromSet(backend.DiscoveryLabels).Matches(serviceLabels) {
			return true
		}
	}
	return false
}

// routersForLlamaStackService enqueues the SemanticRouters in the Service's
// namespace whose llamastack backend discovers that Service by label, so a
// change to the Service (for example its port) regenerates the backend endpoint.
func (r *SemanticRouterReconciler) routersForLlamaStackService(ctx context.Context, service client.Object) []reconcile.Request {
	serviceLabels := labels.Set(service.GetLabels())
	if len(serviceLabels) == 0 {
		return nil
	}
	var routers vllmv1alpha1.SemanticRouterList
	if err := r.List(ctx, &routers, client.InNamespace(service.GetNamespace())); err != nil {
		log.FromContext(ctx).Error(err, "Failed to list SemanticRouters for Llama Stack Service", "service", client.ObjectKeyFromObject(service))
		return nil
	}
	var requests []reconcile.Request
	for i := range routers.Items {
		if selectsLlamaStackService(&routers.Items[i], serviceLabels) {
			requests = append(requests, reconcile.Request{NamespacedName: client.ObjectKeyFromObject(&routers.Items[i])})
		}
	}
	return requests
}
