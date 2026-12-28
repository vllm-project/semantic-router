package catalog

import "fmt"

// RetiredModelsMigration is the docs section on what replaced the retired
// built-in models.
const RetiredModelsMigration = "https://vllm-sr.ai/docs/installation/upgrade-rollback#built-in-recipes"

// retiredBuiltInModels are the MoM family's built-in virtual models, removed
// with the old built-in recipes when the routing recipes replaced them.
var retiredBuiltInModels = map[string]bool{
	"vllm-sr/mom-v1-blend": true,
	"vllm-sr/mom-v1-lite":  true,
	"vllm-sr/mom-v1-flash": true,
	"vllm-sr/mom-v1-ultra": true,
	"vllm-sr/mom-v1-vault": true,
}

// RetiredBuiltInModel reports whether name is a built-in model a release
// removed.
func RetiredBuiltInModel(name string) bool {
	return retiredBuiltInModels[name]
}

// RetiredBuiltInModelMessage says what became of a retired built-in model.
func RetiredBuiltInModelMessage(name string) string {
	return fmt.Sprintf(
		"%s was a MoM built-in model, removed with the old built-in recipes in this release; "+
			"the built-in models are now the routing recipes, vllm-sr/<recipe> such as vllm-sr/software-engineering "+
			"(https://recipes.vllm-sr.ai; migration: %s)",
		name, RetiredModelsMigration,
	)
}
