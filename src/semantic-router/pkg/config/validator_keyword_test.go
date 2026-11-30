package config

import (
	"strings"
	"testing"
)

// A rule with no keyword cannot decide anything: an AND rule over an empty
// list matches every text by accident. The catch-all is an explicit empty
// pattern, which a maintained config and the e2e profiles use.
func TestKeywordRuleNeedsAKeyword(t *testing.T) {
	for name, rule := range map[string]KeywordRule{
		"empty":      {Name: "k", Operator: "AND"},
		"empty list": {Name: "k", Operator: "OR", Keywords: []string{}},
	} {
		err := ValidateKeywordRuleContract(rule)
		if err == nil || !strings.Contains(err.Error(), "keyword") {
			t.Errorf("%s: err = %v, want a rule needing a keyword", name, err)
		}
	}
	for name, rule := range map[string]KeywordRule{
		"catchall":       {Name: "k", Operator: "OR", Keywords: []string{""}},
		"regex catchall": {Name: "k", Operator: "OR", Method: "regex", Keywords: []string{""}},
		"one keyword":    {Name: "k", Operator: "OR", Keywords: []string{"urgent"}},
	} {
		if err := ValidateKeywordRuleContract(rule); err != nil {
			t.Errorf("%s: %v", name, err)
		}
	}
}

// A count or density counts the occurrences an OR rule's literal or regex
// keywords have; every other combination is refused, and a rule without
// either keeps its operator and method.
func TestKeywordRuleCountAndDensityContract(t *testing.T) {
	three, four := 3.0, 4.0
	counting := func(edit func(*KeywordRule)) KeywordRule {
		rule := KeywordRule{Name: "questions", Operator: "OR", Method: "regex", Keywords: []string{`\?`}, Count: &NumericPredicate{GTE: &three}}
		edit(&rule)
		return rule
	}
	valid := map[string]KeywordRule{
		"regex count":     counting(func(*KeywordRule) {}),
		"literal density": counting(func(r *KeywordRule) { r.Method, r.Count, r.Density = "", nil, &NumericPredicate{GT: &four} }),
		"no count":        {Name: "all", Operator: "AND", Method: "bm25", Keywords: []string{"a", "b"}},
	}
	for name, rule := range valid {
		if err := ValidateKeywordRuleContract(rule); err != nil {
			t.Errorf("%s: %v", name, err)
		}
	}
	invalid := map[string]struct {
		rule KeywordRule
		want string
	}{
		"both":        {counting(func(r *KeywordRule) { r.Density = &NumericPredicate{GT: &four} }), "not both"},
		"empty":       {counting(func(r *KeywordRule) { r.Count = &NumericPredicate{} }), "count: predicate must set at least one comparator"},
		"and":         {counting(func(r *KeywordRule) { r.Operator = "AND" }), `operator "AND"`},
		"nor":         {counting(func(r *KeywordRule) { r.Operator = "NOR" }), `operator "NOR"`},
		"bm25":        {counting(func(r *KeywordRule) { r.Method = "bm25" }), "method bm25"},
		"ngram":       {counting(func(r *KeywordRule) { r.Method = "ngram" }), "method ngram"},
		"fuzzy match": {counting(func(r *KeywordRule) { r.Method, r.FuzzyMatch = "", true }), "fuzzy_match"},
	}
	for name, test := range invalid {
		if err := ValidateKeywordRuleContract(test.rule); err == nil || !strings.Contains(err.Error(), test.want) {
			t.Errorf("%s: %v, want %q", name, err, test.want)
		}
	}
	cfg := &RouterConfig{}
	cfg.KeywordRules = []KeywordRule{invalid["and"].rule}
	if err := validateKeywordContracts(cfg); err == nil || !strings.HasPrefix(err.Error(), `recipes[default].signals.keywords["questions"]: count`) {
		t.Fatalf("the error names the rule: %v", err)
	}
}

// method is the one field the classifier refuses to compile: it accepts regex,
// bm25 and n-gram, and fuzzy matching is a flag on a literal rule rather than a
// method. Validation must reject the same values, or -validate-config approves
// a config that aborts startup (issue #7614).
func TestKeywordRuleMethodContract(t *testing.T) {
	rule := func(method string) KeywordRule {
		return KeywordRule{Name: "fuzzy_sensitive_keywords", Operator: "OR", Method: method, Keywords: []string{"credit card"}, FuzzyMatch: true, FuzzyThreshold: 82}
	}
	for _, method := range []string{"", "regex", "bm25", "ngram", "REGEX", " ngram "} {
		if err := ValidateKeywordRuleContract(rule(method)); err != nil {
			t.Errorf("method %q: %v", method, err)
		}
	}
	for _, method := range []string{"fuzzy", "semantic", "vector"} {
		err := ValidateKeywordRuleContract(rule(method))
		if err == nil || !strings.Contains(err.Error(), "unsupported method") || !strings.Contains(err.Error(), method) {
			t.Errorf("method %q: err = %v, want it rejected as unsupported", method, err)
		}
	}
	cfg := &RouterConfig{}
	cfg.KeywordRules = []KeywordRule{rule("fuzzy")}
	if err := validateKeywordContracts(cfg); err == nil || !strings.HasPrefix(err.Error(), `recipes[default].signals.keywords["fuzzy_sensitive_keywords"]: unsupported method`) {
		t.Fatalf("the error names the rule: %v", err)
	}
}
