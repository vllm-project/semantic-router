package controllers

import (
	"reflect"
	"strings"
	"testing"

	apiextensionsv1 "k8s.io/apiextensions-apiserver/pkg/apis/apiextensions/v1"

	routerconfig "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// The operator writes every field that config.recipes sets on the recipe named
// default. Its fields are read from the type, so a new one cannot be forgotten.
func TestTheDefaultRecipeTakesEveryField(t *testing.T) {
	recipeType := reflect.TypeOf(routerconfig.CanonicalRecipe{})
	for index := range recipeType.NumField() {
		field := recipeType.Field(index)
		key, _, _ := strings.Cut(field.Tag.Get("yaml"), ",")
		if key == "name" {
			continue
		}
		t.Run(key, func(t *testing.T) {
			var recipe, target routerconfig.CanonicalRecipe
			set := reflect.ValueOf(&recipe).Elem().Field(index)
			fillValue(set)
			if set.IsZero() {
				t.Fatalf("the test sets no value for a %s", field.Type)
			}
			overrideRecipe(&target, recipe, map[string]bool{key: true})
			if !reflect.DeepEqual(target, recipe) {
				t.Fatalf("config.recipes sets %s on the default recipe, and the operator drops it", key)
			}
			overrideRecipe(&target, routerconfig.CanonicalRecipe{}, nil)
			if !reflect.DeepEqual(target, recipe) {
				t.Fatalf("a recipe that does not set %s clears it", key)
			}
		})
	}
}

// fillValue gives a value of a recipe's field something other than its zero.
func fillValue(value reflect.Value) {
	switch value.Kind() {
	case reflect.String:
		value.SetString("set")
	case reflect.Pointer:
		value.Set(reflect.New(value.Type().Elem()))
	case reflect.Slice:
		value.Set(reflect.MakeSlice(value.Type(), 1, 1))
	case reflect.Map:
		value.Set(reflect.MakeMap(value.Type()))
	case reflect.Struct:
		for index := range value.NumField() {
			fillValue(value.Field(index))
		}
	}
}

func TestCanonicalRecipePolicyOverrides(t *testing.T) {
	raw := &apiextensionsv1.JSON{Raw: []byte(`[{"name":"default","session_namespace":"assistant","candidate_requirements":{"capabilities":"declared","context":"known_limits"}}]`)}
	global := routerconfig.DefaultCanonicalGlobal()
	canonical := &routerconfig.CanonicalConfig{Global: &global}
	canonical.Global.Plugins = []routerconfig.DecisionPlugin{{Type: routerconfig.DecisionPluginRouterReplay}}
	if err := applyOperatorRecipes(canonical, configRoutingSpec{recipes: raw}); err != nil {
		t.Fatal(err)
	}
	if defaultRecipe(canonical).CandidateRequirements == nil || defaultRecipe(canonical).CandidateRequirements.Context != routerconfig.CandidateContextKnownLimits {
		t.Fatal("operator lost recipe policy")
	}
	if defaultRecipe(canonical).SessionNamespace != "assistant" {
		t.Fatal("operator lost the recipe's session_namespace")
	}
	raw.Raw[0] = '!'
	if defaultRecipe(canonical).CandidateRequirements.Context != routerconfig.CandidateContextKnownLimits {
		t.Fatal("operator policy shares mutable input")
	}
	if len(canonical.Global.Plugins) != 1 {
		t.Fatal("a recipe override changed global.plugins")
	}
	for _, invalid := range []string{
		`[{"name":"default","candidate_requirements":{"context":"bounded"}}]`,
		`[{"name":"default","candidate_requirements":{"unknown":true}}]`,
		`[{"name":"default","data_policy":{"replay":false}}]`,
		`[{"name":"default","routing":{"decisions":[]}}]`,
	} {
		global := routerconfig.DefaultCanonicalGlobal()
		target := &routerconfig.CanonicalConfig{Global: &global}
		if err := applyOperatorRecipes(target, configRoutingSpec{recipes: &apiextensionsv1.JSON{Raw: []byte(invalid)}}); err == nil {
			t.Fatalf("accepted %s", invalid)
		}
	}
}
