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

	routev1 "github.com/openshift/api/route/v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/intstr"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/log"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
)

// reconcileRoute creates or deletes OpenShift Route based on config
func reconcileRoute(ctx context.Context, c client.Client, scheme *runtime.Scheme, sr *vllmv1alpha1.SemanticRouter, isOpenShift bool, gatewayMode string) error {
	logger := log.FromContext(ctx)

	// Check if Route creation enabled
	if sr.Spec.OpenShift == nil || sr.Spec.OpenShift.Routes == nil || !sr.Spec.OpenShift.Routes.Enabled {
		if isOpenShift {
			// Delete Route if exists
			if err := deleteRouteIfExists(ctx, c, sr); err != nil {
				return err
			}
		}
		// No Route is live under this spec, so stop reporting one: the
		// status field is part of the published CRD surface and must not
		// outlive the deleted Route.
		sr.Status.OpenShiftFeatures = nil
		return nil
	}

	// Only create on OpenShift
	if !isOpenShift {
		logger.Info("Route creation requested but not on OpenShift platform")
		return nil
	}

	// Create or update Route
	return createOrUpdateRoute(ctx, c, scheme, sr, gatewayMode)
}

// inferenceListenerTargetPort uses the name that reconcileService preserves
// for an existing inference listener.
func inferenceListenerTargetPort(ctx context.Context, c client.Client, sr *vllmv1alpha1.SemanticRouter) (intstr.IntOrString, error) {
	svc := &corev1.Service{}
	err := c.Get(ctx, client.ObjectKeyFromObject(sr), svc)
	if err != nil && !errors.IsNotFound(err) {
		return intstr.IntOrString{}, err
	}
	if port := inferenceServicePort(svc); port != nil && port.Name != "" {
		return intstr.FromString(port.Name), nil
	}
	return intstr.FromString(DefaultListenerName), nil
}

// createOrUpdateRoute builds and applies Route
func createOrUpdateRoute(ctx context.Context, c client.Client, scheme *runtime.Scheme, sr *vllmv1alpha1.SemanticRouter, gatewayMode string) error {
	logger := log.FromContext(ctx)

	// The Route targets the port generateIngress defaults to: the standalone
	// Router's inference listener, or the api port with spec.gateway.
	targetPort := intstr.FromString("api")
	if gatewayMode == GatewayModeStandalone {
		var err error
		targetPort, err = inferenceListenerTargetPort(ctx, c, sr)
		if err != nil {
			return err
		}
	}

	termination := routev1.TLSTerminationEdge
	if sr.Spec.OpenShift.Routes.TLS != nil && sr.Spec.OpenShift.Routes.TLS.Termination != "" {
		termination = routev1.TLSTerminationType(sr.Spec.OpenShift.Routes.TLS.Termination)
	}

	insecurePolicy := routev1.InsecureEdgeTerminationPolicyRedirect
	if sr.Spec.OpenShift.Routes.TLS != nil && sr.Spec.OpenShift.Routes.TLS.InsecureEdgeTerminationPolicy != "" {
		// Map from CRD enum values to OpenShift Route enum values
		switch sr.Spec.OpenShift.Routes.TLS.InsecureEdgeTerminationPolicy {
		case "Allow":
			insecurePolicy = routev1.InsecureEdgeTerminationPolicyAllow
		case "Redirect":
			insecurePolicy = routev1.InsecureEdgeTerminationPolicyRedirect
		case "None":
			insecurePolicy = routev1.InsecureEdgeTerminationPolicyNone
		}
	}

	route := &routev1.Route{
		TypeMeta: metav1.TypeMeta{
			APIVersion: "route.openshift.io/v1",
			Kind:       "Route",
		},
		ObjectMeta: metav1.ObjectMeta{
			Name:      sr.Name,
			Namespace: sr.Namespace,
		},
		Spec: routev1.RouteSpec{
			Host: sr.Spec.OpenShift.Routes.Hostname, // Optional - OpenShift generates if empty
			To: routev1.RouteTargetReference{
				Kind: "Service",
				Name: sr.Name,
			},
			Port: &routev1.RoutePort{
				TargetPort: targetPort,
			},
			TLS: &routev1.TLSConfig{
				Termination:                   termination,
				InsecureEdgeTerminationPolicy: insecurePolicy,
			},
		},
	}

	// Set owner reference
	if err := ctrl.SetControllerReference(sr, route, scheme); err != nil {
		return err
	}

	// Create or update
	err := c.Patch(ctx, route, client.Apply, client.ForceOwnership, client.FieldOwner("semantic-router-operator"))
	if err != nil {
		logger.Error(err, "Failed to create/update Route")
		return err
	}

	logger.Info("Successfully created/updated Route", "name", route.Name)

	// Update status with Route hostname
	// Note: We need to refetch the Route to get the status with the assigned hostname
	createdRoute := &routev1.Route{}
	if err := c.Get(ctx, types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, createdRoute); err == nil {
		if len(createdRoute.Status.Ingress) > 0 {
			sr.Status.OpenShiftFeatures = &vllmv1alpha1.OpenShiftFeaturesStatus{
				RoutesEnabled: true,
				RouteHostname: createdRoute.Status.Ingress[0].Host,
			}
		}
	}

	return nil
}

// deleteRouteIfExists removes Route if it exists
func deleteRouteIfExists(ctx context.Context, c client.Client, sr *vllmv1alpha1.SemanticRouter) error {
	logger := log.FromContext(ctx)

	route := &routev1.Route{}
	err := c.Get(ctx, types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, route)
	if err != nil {
		if errors.IsNotFound(err) || meta.IsNoMatchError(err) || runtime.IsNotRegisteredError(err) {
			return nil // Already deleted
		}
		return err
	}

	logger.Info("Deleting Route", "name", route.Name)
	err = c.Delete(ctx, route)
	if err != nil && !errors.IsNotFound(err) && !meta.IsNoMatchError(err) && !runtime.IsNotRegisteredError(err) {
		return err
	}

	return nil
}
