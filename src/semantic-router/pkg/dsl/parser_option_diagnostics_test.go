package dsl

import (
	"fmt"
	"strings"
	"testing"
)

// Find: a route or model modifier whose key or value shape the compiler does
// not read is dropped with no diagnostic, and Format then deletes it.
func TestFindMistypedModifierSilentlyDropped(t *testing.T) {
	cases := []struct {
		name     string
		quoted   string
		accepted string
		// token the formatted output must keep, or report a diagnostic instead
		keep string
	}{
		{
			name:     "route option with a bare value",
			quoted:   `ROUTE r (on_unknown = no_match) { PRIORITY 1 MODEL "m" }`,
			accepted: `ROUTE r (on_unknown = "no_match") { PRIORITY 1 MODEL "m" }`,
			keep:     "on_unknown",
		},
		{
			name:     "model option with a quoted bool",
			quoted:   `ROUTE r { PRIORITY 1 MODEL "m" (reasoning = "true") }`,
			accepted: `ROUTE r { PRIORITY 1 MODEL "m" (reasoning = true) }`,
			keep:     "reasoning",
		},
		{
			name:     "model option with an unknown key",
			quoted:   `ROUTE r { PRIORITY 1 MODEL "m" (effort = "high", effrot = "high") }`,
			accepted: `ROUTE r { PRIORITY 1 MODEL "m" (effort = "high") }`,
			keep:     "effrot",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			// A diagnostic from Compile is the other acceptable answer: the
			// mistyped modifier is then refused, not silently dropped.
			if _, errs := Compile(tc.quoted); len(errs) > 0 {
				return
			}
			value := func(src string) string {
				cfg, errs := Compile(src)
				if len(errs) > 0 || cfg == nil {
					t.Fatalf("Compile rejected %q: %v", src, errs)
				}
				dec := cfg.Decisions[0]
				out := fmt.Sprintf("on_unknown=%q", dec.Rules.OnUnknown)
				if len(dec.ModelRefs) > 0 {
					reasoning := "unset"
					if dec.ModelRefs[0].UseReasoning != nil {
						reasoning = fmt.Sprintf("%t", *dec.ModelRefs[0].UseReasoning)
					}
					out += fmt.Sprintf(" reasoning=%s effort=%q", reasoning, dec.ModelRefs[0].ReasoningEffort)
				}
				return out
			}
			t.Logf("value in the form the compiler reads: %s; as written: %s", value(tc.accepted), value(tc.quoted))

			diags, _ := Validate(tc.quoted)
			formatted, err := Format(tc.quoted)
			if err != nil {
				t.Fatalf("Format rejected %q: %v", tc.quoted, err)
			}
			reported := false
			for _, d := range diags {
				if d.Level == DiagError || d.Level == DiagConstraint {
					reported = true
				}
			}
			if !strings.Contains(formatted, tc.keep) && !reported {
				t.Fatalf("the modifier is dropped with no diagnostic and Format deletes it:\n%s", formatted)
			}
		})
	}
}

func TestRouteOptionDiagnosticsAcrossScopes(t *testing.T) {
	cases := []struct {
		name  string
		route string
		want  string
	}{
		{"unknown model option", `ROUTE r { MODEL "m" (effrot = "high") }`, `unknown model option "effrot"`},
		{"invalid model option", `ROUTE r { MODEL "m" (reasoning = "true") }`, `model option "reasoning"`},
		{"invalid route option", `ROUTE r (on_unknown = no_match) { MODEL "m" }`, `route option "on_unknown"`},
		{"valid options", `ROUTE r (on_unknown = "no_match") { MODEL "m" (effort = "high", reasoning = true) }`, ""},
	}
	for _, tc := range cases {
		for _, scope := range []string{"root", "recipe"} {
			t.Run(scope+"/"+tc.name, func(t *testing.T) {
				source := `MODEL m {}` + "\n" + tc.route
				if scope == "recipe" {
					source = `MODEL m {}` + "\nRECIPE support { " + tc.route + " }"
				}
				_, errs := Compile(source)
				formatted, err := Format(source)
				if tc.want == "" {
					if len(errs) != 0 || err != nil {
						t.Fatalf("valid options rejected: compile=%v format=%v", errs, err)
					}
					for _, key := range []string{"on_unknown", "effort", "reasoning"} {
						if !strings.Contains(formatted, key) {
							t.Fatalf("Format dropped valid %s: %s", key, formatted)
						}
					}
					return
				}
				if len(errs) != 1 || !strings.Contains(errs[0].Error(), tc.want) {
					t.Fatalf("Compile errors = %v, want %q", errs, tc.want)
				}
				if err == nil || !strings.Contains(err.Error(), tc.want) {
					t.Fatalf("Format error = %v, want %q", err, tc.want)
				}
			})
		}
	}
}

func TestDecisionTreeModelOptionDiagnostics(t *testing.T) {
	const declarations = "MODEL m {}\nSIGNAL domain math { labels: [\"math\"] }\nSIGNAL domain code { labels: [\"code\"] }\n"
	const tree = `DECISION_TREE routing_policy {
  IF domain("math") { MODEL "m" (%s) }
  ELSE IF domain("code") { MODEL "m" (%s) }
  ELSE { MODEL "m" (%s) }
}`
	const valid = `effort = "high", reasoning = true`
	for _, scope := range []string{"root", "recipe"} {
		for _, tc := range []struct {
			name   string
			option string
			want   string
		}{
			{"unknown key", `effrot = "high"`, `unknown model option "effrot"`},
			{"invalid value", `reasoning = "true"`, `model option "reasoning"`},
			{"valid options", valid, ""},
		} {
			for branch, branchName := range []string{"if", "else-if", "else"} {
				t.Run(scope+"/"+branchName+"/"+tc.name, func(t *testing.T) {
					options := []any{valid, valid, valid}
					options[branch] = tc.option
					source := fmt.Sprintf(tree, options...)
					if scope == "recipe" {
						// Keep signal declarations in the recipe's routing scope.
						source = "MODEL m {}\nRECIPE support {\n" + strings.TrimPrefix(declarations, "MODEL m {}\n") + source + "\n}"
					} else {
						source = declarations + source
					}
					_, errs := Compile(source)
					formatted, err := Format(source)
					if tc.want == "" {
						if len(errs) != 0 || err != nil {
							t.Fatalf("valid options rejected: compile=%v format=%v", errs, err)
						}
						for _, key := range []string{"effort", "reasoning"} {
							if strings.Count(formatted, key) != 3 {
								t.Fatalf("Format dropped valid %s: %s", key, formatted)
							}
						}
						return
					}
					if len(errs) != 1 || !strings.Contains(errs[0].Error(), tc.want) {
						t.Fatalf("Compile errors = %v, want %q", errs, tc.want)
					}
					if err == nil || !strings.Contains(err.Error(), tc.want) {
						t.Fatalf("Format error = %v, want %q", err, tc.want)
					}
					diags, _ := Validate(source)
					for _, diag := range diags {
						if diag.Level == DiagError && strings.Contains(diag.Message, tc.want) {
							return
						}
					}
					t.Fatalf("Validate diagnostics = %v, want error %q", diags, tc.want)
				})
			}
		}
	}
}

func TestCandidateIterationModelOptionDiagnostics(t *testing.T) {
	const declarations = "MODEL m {}\nSIGNAL domain math { labels: [\"math\"] }\nSIGNAL domain code { labels: [\"code\"] }\n"
	const plain = `MODEL "m"`
	contexts := []struct {
		name string
		wrap func(string) string
	}{
		{"route", func(body string) string { return "ROUTE r { " + body + " }" }},
		{"if", func(body string) string {
			return fmt.Sprintf("DECISION_TREE routing { IF domain(\"math\") { %s } ELSE IF domain(\"code\") { %s } ELSE { %s } }", body, plain, plain)
		}},
		{"else-if", func(body string) string {
			return fmt.Sprintf("DECISION_TREE routing { IF domain(\"math\") { %s } ELSE IF domain(\"code\") { %s } ELSE { %s } }", plain, body, plain)
		}},
		{"else", func(body string) string {
			return fmt.Sprintf("DECISION_TREE routing { IF domain(\"math\") { %s } ELSE IF domain(\"code\") { %s } ELSE { %s } }", plain, plain, body)
		}},
	}
	for _, scope := range []string{"root", "recipe"} {
		for _, ctx := range contexts {
			for _, location := range []string{"source", "output", "decision candidates output"} {
				for _, tc := range []struct{ name, option, want string }{
					{"unknown", `effrot = "high"`, `unknown model option "effrot"`},
					{"wrong shape", `reasoning = "true"`, `model option "reasoning"`},
					{"valid", "", ""},
				} {
					t.Run(scope+"/"+ctx.name+"/"+location+"/"+tc.name, func(t *testing.T) {
						sourceRef := `"m" (effort = "high", reasoning = true)`
						outputRef := "candidate"
						if tc.want != "" {
							if location == "source" {
								sourceRef = `"m" (` + tc.option + ")"
							} else {
								outputRef += " (" + tc.option + ")"
							}
						}
						body := plain + " FOR candidate IN [" + sourceRef + "] { MODEL " + outputRef + " }"
						if location == "decision candidates output" {
							body = "MODEL " + sourceRef + " FOR candidate IN decision.candidates { MODEL " + outputRef + " }"
						}
						source := ctx.wrap(body)
						if scope == "recipe" {
							source = "MODEL m {}\nRECIPE support {\n" + strings.TrimPrefix(declarations, "MODEL m {}\n") + source + "\n}"
						} else {
							source = declarations + source
						}
						_, errs := Compile(source)
						formatted, err := Format(source)
						if tc.want == "" {
							if len(errs) != 0 || err != nil {
								t.Fatalf("valid options rejected: compile=%v format=%v", errs, err)
							}
							for _, key := range []string{`effort = "high"`, `reasoning = true`, "MODEL candidate"} {
								if !strings.Contains(formatted, key) {
									t.Fatalf("Format dropped %s: %s", key, formatted)
								}
							}
							return
						}
						if len(errs) != 1 || !strings.Contains(errs[0].Error(), tc.want) {
							t.Fatalf("Compile errors = %v, want %q", errs, tc.want)
						}
						if err == nil || !strings.Contains(err.Error(), tc.want) {
							t.Fatalf("Format error = %v, want %q", err, tc.want)
						}
						diags, _ := Validate(source)
						for _, diag := range diags {
							if diag.Level == DiagError && strings.Contains(diag.Message, tc.want) {
								return
							}
						}
						t.Fatalf("Validate diagnostics = %v, want error %q", diags, tc.want)
					})
				}
			}
		}
	}
}
