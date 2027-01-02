package dsl

import (
	"strings"
	"testing"
)

// applyFix carries out the only fix with the description, as an editor does.
func applyFix(t *testing.T, source, description string) string {
	t.Helper()
	diagnostics, _ := Validate(source)
	var found []*QuickFix
	for _, d := range diagnostics {
		if d.Fix != nil && d.Fix.Description == description {
			found = append(found, d.Fix)
		}
	}
	if len(found) != 1 {
		t.Fatalf("want one fix %q, got %d in %v", description, len(found), diagnostics)
	}
	target := found[0].Target
	if target == nil {
		t.Fatalf("fix %q has no target", description)
	}
	return source[:target.Start] + found[0].NewText + source[target.End:]
}

// The marked text «old|new» is what the fix replaces; everything else has to
// stay as it is, byte for byte.
func TestQuickFixReplacesOnlyTheInvalidValue(t *testing.T) {
	const model = "  MODEL \"m\"\n}\n"
	const catalog = "MODEL qwen_big {}\n"
	const urgent = "SIGNAL keyword urgent {\n  operator: \"OR\"\n  keywords: [\"a\"]\n}\n"
	const partition = "SIGNAL domain math {}\nPROJECTION partition p {\n"
	for name, tc := range map[string]struct{ source, fix string }{
		"priority":             {"ROUTE r {\n  PRIORITY «-5|0»\n" + model, "Set priority to 0"},
		"leading zero":         {"ROUTE r {\n  PRIORITY «-010|0»\n" + model, "Set priority to 0"},
		"last priority counts": {"ROUTE r {\n  PRIORITY -5\n  PRIORITY «-5|0»\n" + model, "Set priority to 0"},
		"one line":             {"ROUTE \"😀 é e\u0301 全\" { PRIORITY\t«-5|0»MODEL \"m\" }", "Set priority to 0"},
		"value on the next line": {
			"ROUTE r {\r\n  PRIORITY # PRIORITY -5\r\n\t«-5|0» # -5\r\n  MODEL \"m\"\r\n}\r\n", "Set priority to 0",
		},
		"same text elsewhere": {
			"# PRIORITY -5\nROUTE a (description = \"PRIORITY -5\n{ }\") {\n  PRIORITY 5\n" + model +
				"ROUTE b (description = \"a\") {\n  PRIORITY «-5|0»\n" + model, "Set priority to 0",
		},
		"recipe": {
			"RECIPE a {\n  ROUTE r {\n  PRIORITY 1\n" + model + "}\nRECIPE b {\n  ROUTE r {\n  PRIORITY «-1|0»\n" + model + "}\n",
			"Set priority to 0",
		},
		"tier": {"ROUTE r {\n  PRIORITY 1\n  TIER «-1|0»\n" + model, "Set tier to 0"},
		"tier in a tree": {
			urgent + "DECISION_TREE t {\n  IF keyword(\"urgent\") { MODEL \"m\" }\n  ELSE { TIER «-1|0» MODEL \"m\" }\n}\n",
			"Set tier to 0",
		},
		"threshold": {
			"SIGNAL keyword k {\n  operator: \"OR\"\n  method: \"ngram\"\n  keywords: [\"1.5\"]\n  ngram_threshold: «1.5|1» # 1.5\n}\n",
			"Set to 1",
		},
		"threshold in an object": {
			"SIGNAL keyword k {\n  keywords: [\"a\"]\n  x: [{ threshold: 0.5 }, { \"threshold\": «1.5|1» }]\n}\n", "Set to 1",
		},
		"algorithm threshold": {
			"ROUTE r {\n  PRIORITY 1\n  MODEL \"m\"\n  ALGORITHM confidence { threshold: «-0.5|0» }\n}\n", "Set to 0",
		},
		"algorithm": {"ROUTE r {\n  PRIORITY 1\n  MODEL \"m\"\n  ALGORITHM «statc|static» {}\n}\n", "Change to \"static\""},
		"label":     {"SIGNAL domain math {\n  labels: [\"physics\", \"«maths|math»\"] # maths\n}\n", "Change to \"math\""},
		"bare label gets quotes": {
			"SIGNAL domain cs {\n  labels: [«computer_science|\"computer science\"»]\n}\n", "Change to \"computer science\"",
		},
		"missing labels": {
			"SIGNAL domain maths {\n  «|labels: [\"math\"]\n  »description: \"maths\"\n}\n", "Set labels to [\"math\"]",
		},
		"missing labels, CRLF": {
			"SIGNAL domain maths {\r\n\t«|labels: [\"math\"]\r\n\t»description: \"x\"\r\n}\r\n", "Set labels to [\"math\"]",
		},
		"missing labels, empty block": {"SIGNAL domain maths {«|labels: [\"math\"] »}\n", "Set labels to [\"math\"]"},
		"model":                       {catalog + "ROUTE r {\n  PRIORITY 1\n  MODEL \"«qwen_bg|qwen_big»\" (reasoning = true)\n}\n", "Change to \"qwen_big\""},
		"second model":                {catalog + "ROUTE r {\n  PRIORITY 1\n  MODEL qwen_big, «qwen_bg|qwen_big»\n}\n", "Change to \"qwen_big\""},
		"escaped model": {
			"MODEL \"a\\\"b\\\\c d\" {}\nROUTE r {\n  PRIORITY 1\n  MODEL \"«a\\\"b\\\\c|a\\\"b\\\\c d»\"\n}\n", "Change to \"a\\\"b\\\\c d\"",
		},
		"model of an iteration": {
			catalog + "ROUTE r {\n  PRIORITY 1\n  FOR m IN [\"«qwen_bg|qwen_big»\"] { MODEL m }\n}\n", "Change to \"qwen_big\"",
		},
		"lora": {
			"MODEL m {\n  loras: [{ name: \"sql\" }]\n}\nROUTE r {\n  PRIORITY 1\n  MODEL \"m\" (weight = 1, lora = \"«sq|sql»\")\n}\n",
			"Change to \"sql\"",
		},
		"plugin": {
			"PLUGIN my_cache response_cache {}\nROUTE r {\n  PRIORITY 1\n  MODEL \"m\"\n  PLUGIN «my_cach|my_cache» { enabled: true }\n}\n",
			"Change to \"my_cache\"",
		},
		"signal": {
			urgent + "ROUTE r {\n  PRIORITY 1\n  WHEN NOT (keyword(\"urgent\") AND keyword ( # urgnt\n \"«urgnt|urgent»\" )) OR keyword(urgent)\n" + model,
			"Change to \"urgent\"",
		},
		"bare signal": {urgent + "ROUTE r {\n  PRIORITY 1\n  WHEN keyword(«urgnt|urgent»)\n" + model, "Change to \"urgent\""},
		"signal level": {
			"SIGNAL complexity math_task { threshold: 0.1 }\nROUTE r {\n  PRIORITY 1\n  WHEN complexity(\"«math_tsk|math_task»:hard\")\n" + model,
			"Change to \"math_task:hard\"",
		},
		"score input": {
			urgent + "PROJECTION score s {\n  inputs: [{ type: \"keyword\", name: \"urgent\", weight: 1 }, { type: \"keyword\", \"name\": \"«urgnt|urgent»\", weight: 1 }]\n}\n",
			"Change to \"urgent\"",
		},
		"partition member": {
			partition + "  members: [\"math\", \"«mth|math»\"]\n  default: \"math\"\n}\n", "Change to \"math\"",
		},
		"temperature": {
			partition + "  semantics: \"softmax_exclusive\"\n  temperature: «0|0.1»\n  members: [\"math\"]\n  default: \"math\"\n}\n",
			"Set temperature to 0.1",
		},
		"missing temperature": {
			partition + "  «|temperature: 0.1\n  »semantics: \"softmax_exclusive\"\n  members: [\"math\"]\n  default: \"math\"\n}\n",
			"Set temperature to 0.1",
		},
		// The parser reads the blocks one by one when one of them is malformed.
		"malformed block before it": {
			"SIGNAL keyword \"😀\" {\r\n  broken\r\n}\r\n  # é\r\n  ROUTE a { PRIORITY 1 MODEL \"m\" } ROUTE r {\r\n  PRIORITY «-5|0»\r\n  MODEL \"m\"\r\n}\r\n",
			"Set priority to 0",
		},
		"malformed block after it": {"\n\nROUTE r {\n  PRIORITY «-5|0»\n" + model + "ROUTE {\n", "Set priority to 0"},
	} {
		t.Run(name, func(t *testing.T) {
			before, rest, _ := strings.Cut(tc.source, "«")
			written, rest, _ := strings.Cut(rest, "|")
			fixed, after, _ := strings.Cut(rest, "»")
			if got, want := applyFix(t, before+written+after, tc.fix), before+fixed+after; got != want {
				t.Fatalf("got:\n%s\nwant:\n%s", got, want)
			}
			diagnostics, _ := Validate(before + fixed + after)
			for _, d := range diagnostics {
				if d.Fix != nil && d.Fix.Description == tc.fix {
					t.Errorf("the problem is still there: %s", d)
				}
			}
		})
	}
}

// Two equal diagnostics at one position still have a target each.
func TestQuickFixTargetsEachOfTwoEqualValues(t *testing.T) {
	source := "SIGNAL domain math {\n  labels: [\"maths\", \"maths\"]\n}\n"
	var starts []int
	diagnostics, _ := Validate(source)
	for _, d := range diagnostics {
		if d.Fix != nil && d.Fix.Target != nil {
			starts = append(starts, d.Fix.Target.Start)
		}
	}
	first := strings.Index(source, "maths")
	if len(starts) != 2 || starts[0] != first || starts[1] != strings.LastIndex(source, "maths") {
		t.Fatalf("targets start at %v", starts)
	}
}

func TestQuickFixWithoutOneTargetIsAdvice(t *testing.T) {
	overlap := "SIGNAL domain math {}\nSIGNAL domain science {\n  labels: [\"math\"]\n}\n"
	diagnostics, _ := Validate(overlap)
	advice := 0
	for _, d := range diagnostics {
		if d.Fix != nil && strings.HasPrefix(d.Fix.Description, "Remove ") {
			advice++
			if d.Fix.Target != nil {
				t.Errorf("either signal could give the domain up, but the fix targets %+v", *d.Fix.Target)
			}
		}
	}
	if advice != 1 {
		t.Errorf("want the overlap advice once, got %v", diagnostics)
	}

	// An AST that was not parsed from source has no positions to offer.
	built := &Program{
		Signals: []*SignalDecl{{SignalType: "domain", Name: "maths", Fields: map[string]Value{}}},
		Routes:  []*RouteDecl{{Name: "r", Priority: -5, Tier: -1, Algorithm: &AlgoSpec{AlgoType: "statc"}}},
	}
	fixes := 0
	for _, d := range ValidateAST(built) {
		if d.Fix == nil {
			continue
		}
		fixes++
		if d.Fix.Target != nil {
			t.Errorf("%q targets %+v without a source", d.Fix.Description, *d.Fix.Target)
		}
	}
	if fixes != 4 {
		t.Errorf("want four fixes, got %d", fixes)
	}
}

// A name that is declared for another signal type is no correction.
func TestQuickFixNeverSuggestsTheSameText(t *testing.T) {
	source := "SIGNAL embedding urgent {\n  candidates: [\"a\"]\n  threshold: 0.5\n}\n" +
		"PROJECTION score s {\n  inputs: [{ type: \"keyword\", name: \"urgent\", weight: 1 }]\n}\n"
	diagnostics, _ := Validate(source)
	for _, d := range diagnostics {
		if strings.Contains(d.Message, `input keyword("urgent") is not defined`) {
			if d.Fix != nil {
				t.Fatalf("offers %+v", d.Fix)
			}
			return
		}
	}
	t.Fatalf("no undefined input in %v", diagnostics)
}
