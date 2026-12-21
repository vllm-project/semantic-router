package dsl

import (
	"reflect"
	"strings"
	"testing"
)

// formatTestScopes lists every TEST block of a program as "<scope>/<block>"
// followed by one "<query> -> <route>" line per entry, where the scope is
// "top" or the recipe's name.
func formatTestScopes(t *testing.T, source string) []string {
	t.Helper()
	prog, errs := Parse(source)
	if len(errs) != 0 {
		t.Fatalf("parse errors: %v\n%s", errs, source)
	}
	var lines []string
	list := func(scope string, blocks []*TestBlockDecl) {
		for _, block := range blocks {
			lines = append(lines, scope+"/"+block.Name)
			for _, entry := range block.Entries {
				lines = append(lines, "  "+entry.Query+" -> "+entry.RouteName)
			}
		}
	}
	list("top", prog.TestBlocks)
	for _, recipe := range prog.Recipes {
		list(recipe.Name, recipe.Program.TestBlocks)
	}
	return lines
}

// formatKeepingTestScopes formats source and requires the TEST blocks in
// want, each in its scope, a result without error diagnostics, and a second
// Format that changes nothing.
func formatKeepingTestScopes(t *testing.T, source string, want []string) {
	t.Helper()
	if got := formatTestScopes(t, source); !reflect.DeepEqual(got, want) {
		t.Fatalf("TEST blocks of the source:\n%s\nwant:\n%s", strings.Join(got, "\n"), strings.Join(want, "\n"))
	}
	formatted, err := Format(source)
	if err != nil {
		t.Fatalf("format error: %v", err)
	}
	if got := formatTestScopes(t, formatted); !reflect.DeepEqual(got, want) {
		t.Fatalf("TEST blocks after Format:\n%s\nwant:\n%s\nformatted:\n%s",
			strings.Join(got, "\n"), strings.Join(want, "\n"), formatted)
	}
	again, err := Format(formatted)
	if err != nil {
		t.Fatalf("second format error: %v", err)
	}
	if again != formatted {
		t.Fatalf("Format is not idempotent with recipe TEST blocks:\n%s\nthen:\n%s", formatted, again)
	}
	diags, errs := Validate(formatted)
	if len(errs) != 0 {
		t.Fatalf("formatted DSL does not validate: %v", errs)
	}
	for _, diag := range diags {
		if diag.Level == DiagError {
			t.Fatalf("formatted DSL has an error diagnostic: %s\n%s", diag.Message, formatted)
		}
	}
}

func TestFormatPreservesRecipeTestBlocks(t *testing.T) {
	formatKeepingTestScopes(t, `MODEL small {}
ROUTE general { MODEL "small" }
TEST cases { "general help" -> general }
RECIPE support {
  ROUTE help { MODEL "small" }
  TEST cases { "refund" -> help }
}`, []string{
		"top/cases", "  general help -> general",
		"support/cases", "  refund -> help",
	})
}

func TestFormatPreservesRecipeTestBlocksWithoutTopLevelTests(t *testing.T) {
	formatKeepingTestScopes(t, `MODEL small {}
ROUTE general { MODEL "small" }
RECIPE "customer support" {
  ROUTE "help desk" { MODEL "small" }
  TEST support_cases {
    "refund" -> "help desk"
    "where is my order" -> "help desk"
  }
  TEST "more cases" { "invoice" -> "help desk" }
}`, []string{
		"customer support/support_cases", "  refund -> help desk", "  where is my order -> help desk",
		"customer support/more cases", "  invoice -> help desk",
	})
}

func TestFormatKeepsTestBlocksInTheirOwnRecipe(t *testing.T) {
	formatKeepingTestScopes(t, `MODEL small {}
ROUTE general { MODEL "small" }
TEST top_cases { "general help" -> general }
RECIPE billing {
  ROUTE invoices { MODEL "small" }
  TEST cases { "invoice" -> invoices }
}
RECIPE support {
  ROUTE help { MODEL "small" }
}
RECIPE sales {
  ROUTE quotes { MODEL "small" }
  TEST cases { "quote" -> quotes }
}`, []string{
		"top/top_cases", "  general help -> general",
		"billing/cases", "  invoice -> invoices",
		"sales/cases", "  quote -> quotes",
	})
}

// The decompiler refuses TEST blocks it has no recipe for, and leaves the
// map it was given as it was.
func TestDecompileConfigRefusesTestBlocksOfUnknownRecipe(t *testing.T) {
	cfg, errs := Compile(`MODEL small {}
ROUTE general { MODEL "small" }
RECIPE support { ROUTE help { MODEL "small" } }`)
	if len(errs) != 0 {
		t.Fatalf("compile errors: %v", errs)
	}
	block := &TestBlockDecl{Name: "cases", Entries: []*TestEntry{{Query: "refund", RouteName: "help"}}}

	known := map[string][]*TestBlockDecl{"support": {block}}
	text, err := decompileConfig(cfg, known)
	if err != nil || !strings.Contains(text, "TEST cases") {
		t.Fatalf("known recipe: err=%v\n%s", err, text)
	}
	if len(known["support"]) != 1 {
		t.Fatalf("decompileConfig changed the map it was given: %v", known)
	}

	_, err = decompileConfig(cfg, map[string][]*TestBlockDecl{"missing": {block}})
	if err == nil || !strings.Contains(err.Error(), `"missing"`) {
		t.Fatalf("unknown recipe: err=%v, want an error naming it", err)
	}
}
