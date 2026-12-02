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

// Every keyword rule's method and regex patterns are checked even when neither
// count nor density is set, so load-time validation refuses the same rules
// that NewKeywordClassifier refuses at startup.
func TestKeywordRuleMethodAndRegexContract(t *testing.T) {
	valid := map[string]KeywordRule{
		"literal default": {Name: "k", Operator: "OR", Keywords: []string{"urgent"}},
		"literal fuzzy":   {Name: "fuzzy_sensitive_keywords", Operator: "OR", Keywords: []string{"password"}, FuzzyMatch: true, FuzzyThreshold: 82},
		"regex":           {Name: "k", Operator: "OR", Method: "regex", Keywords: []string{`(?m)^\d+\.`}},
		"regex upper":     {Name: "k", Operator: "OR", Method: "REGEX", Keywords: []string{`[?？]`}},
		"bm25":            {Name: "k", Operator: "AND", Method: "bm25", Keywords: []string{"code", "debug"}},
		"ngram":           {Name: "k", Operator: "OR", Method: "NGRAM", Keywords: []string{"urgent"}},
	}
	for name, rule := range valid {
		if err := ValidateKeywordRuleContract(rule); err != nil {
			t.Errorf("%s: unexpected error: %v", name, err)
		}
	}

	invalid := map[string]struct {
		rule KeywordRule
		want string
	}{
		"fuzzy with fuzzy_match": {
			KeywordRule{Name: "fuzzy_sensitive_keywords", Operator: "OR", Method: "fuzzy", Keywords: []string{"password"}, FuzzyMatch: true, FuzzyThreshold: 82},
			`unsupported keyword rule method: "fuzzy"`,
		},
		"fuzzy alone": {
			KeywordRule{Name: "k", Operator: "OR", Method: "fuzzy", Keywords: []string{"password"}},
			`unsupported keyword rule method: "fuzzy"`,
		},
		"unknown method": {
			KeywordRule{Name: "k", Operator: "OR", Method: "bogus", Keywords: []string{"password"}},
			`unsupported keyword rule method: "bogus"`,
		},
		"invalid regex": {
			KeywordRule{Name: "bad_regex", Operator: "OR", Method: "regex", Keywords: []string{"[unclosed"}},
			"invalid regex keyword",
		},
	}
	for name, tc := range invalid {
		if err := ValidateKeywordRuleContract(tc.rule); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: err = %v, want %q", name, err, tc.want)
		}
	}

	cfg := &RouterConfig{}
	cfg.KeywordRules = []KeywordRule{invalid["fuzzy with fuzzy_match"].rule}
	if err := validateKeywordContracts(cfg); err == nil || !strings.Contains(err.Error(), `recipes[default].signals.keywords["fuzzy_sensitive_keywords"]: unsupported keyword rule method: "fuzzy"`) {
		t.Fatalf("validateKeywordContracts err = %v, want rule-scoped unsupported method error", err)
	}
}
