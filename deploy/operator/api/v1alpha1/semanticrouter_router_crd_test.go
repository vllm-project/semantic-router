package v1alpha1

import (
	"context"
	"os"
	"strings"
	"testing"

	apiextensions "k8s.io/apiextensions-apiserver/pkg/apis/apiextensions"
	apiextensionsv1 "k8s.io/apiextensions-apiserver/pkg/apis/apiextensions/v1"
	"k8s.io/apiextensions-apiserver/pkg/apiserver/schema"
	"k8s.io/apiextensions-apiserver/pkg/apiserver/schema/pruning"
	"k8s.io/apiextensions-apiserver/pkg/apiserver/validation"
	kubejson "k8s.io/apimachinery/pkg/util/json"
	"k8s.io/apimachinery/pkg/util/validation/field"
	"sigs.k8s.io/yaml"
)

func TestCRDPreservesAndValidatesRouterConfig(t *testing.T) {
	for _, path := range generatedCRDCopies {
		structural := loadCRDStructural(t, path)
		fieldSchema := structural.Properties["spec"].Properties["config"].Properties["router"]
		if fieldSchema.Type != "object" || !fieldSchema.XPreserveUnknownFields {
			t.Fatalf("%s does not preserve spec.config.router as an object", generatedCRDName(path))
		}
	}

	crdBytes, err := os.ReadFile(generatedCRDCopies[0])
	if err != nil {
		t.Fatalf("read CRD: %v", err)
	}
	var crd apiextensionsv1.CustomResourceDefinition
	if err = yaml.Unmarshal(crdBytes, &crd); err != nil {
		t.Fatalf("parse CRD: %v", err)
	}
	var internal apiextensions.JSONSchemaProps
	if err = apiextensionsv1.Convert_v1_JSONSchemaProps_To_apiextensions_JSONSchemaProps(crd.Spec.Versions[0].Schema.OpenAPIV3Schema, &internal, nil); err != nil {
		t.Fatalf("convert schema: %v", err)
	}
	structural, err := schema.NewStructural(&internal)
	if err != nil {
		t.Fatalf("structural schema: %v", err)
	}
	validator, _, err := validation.NewSchemaValidator(&internal)
	if err != nil {
		t.Fatalf("schema validator: %v", err)
	}

	admittedCR := `
apiVersion: vllm.ai/v1alpha1
kind: SemanticRouter
metadata: {name: r}
spec:
  config:
    router:
      allow_request_extension_fields: [logprobs, vllm_xargs]
      fallback:
        enabled: true
        total_timeout: 30s
`
	raw, err := yaml.YAMLToJSON([]byte(admittedCR))
	if err != nil {
		t.Fatalf("parse admitted CR: %v", err)
	}
	var obj map[string]interface{}
	if err := kubejson.Unmarshal(raw, &obj); err != nil {
		t.Fatalf("decode admitted CR: %v", err)
	}
	if errs := validation.ValidateCustomResource(field.NewPath(""), obj, validator); len(errs) != 0 {
		t.Fatalf("admitted CR was refused: %v", errs)
	}
	pruning.Prune(obj, structural, false)
	routerMap, ok := obj["spec"].(map[string]interface{})["config"].(map[string]interface{})["router"].(map[string]interface{})
	if !ok {
		t.Fatalf("spec.config.router was pruned or changed type: %#v", obj)
	}
	if _, ok := routerMap["allow_request_extension_fields"]; !ok {
		t.Fatalf("allow_request_extension_fields was pruned: %#v", routerMap)
	}

	for _, tc := range []struct {
		name  string
		value string
	}{
		{"array", "[logprobs]"},
		{"string", `"file"`},
	} {
		t.Run("rejects "+tc.name, func(t *testing.T) {
			cr := "apiVersion: vllm.ai/v1alpha1\nkind: SemanticRouter\nmetadata: {name: r}\n" +
				"spec:\n  config:\n    router: " + tc.value + "\n"
			raw, err := yaml.YAMLToJSON([]byte(cr))
			if err != nil {
				t.Fatalf("parse CR: %v", err)
			}
			var invalid map[string]interface{}
			if err := kubejson.Unmarshal(raw, &invalid); err != nil {
				t.Fatalf("decode CR: %v", err)
			}
			errs := validation.ValidateCustomResource(field.NewPath(""), invalid, validator)
			if errs == nil || !strings.Contains(errs.ToAggregate().Error(), "spec.config.router") {
				t.Fatalf("want refusal naming spec.config.router, got %v", errs)
			}
		})
	}
}

func TestRouterConfigSurvivesAdmissionAndDeepCopy(t *testing.T) {
	sr := &SemanticRouter{Spec: SemanticRouterSpec{Config: ConfigSpec{
		Router: &apiextensionsv1.JSON{Raw: []byte(`{"allow_request_extension_fields":["logprobs"]}`)},
	}}}
	if _, err := sr.ValidateCreate(context.Background(), sr); err != nil {
		t.Fatal(err)
	}
	clone := sr.DeepCopy()
	if _, err := sr.ValidateUpdate(context.Background(), sr, clone); err != nil {
		t.Fatal(err)
	}
	clone.Spec.Config.Router.Raw[0] = '!'
	if sr.Spec.Config.Router.Raw[0] != '{' {
		t.Fatal("copied router config aliases the original")
	}
}
