package config

import (
	"strings"
	"testing"
)

// A negative threshold makes a fuzzy rule never match (no edit distance is
// below it) and filters nothing for BM25 and n-gram (no score is below it). An
// n-gram threshold above 1 can never be reached, and the DSL validator keeps
// both BM25 and n-gram thresholds in [0, 1]; config validation matches it.
func TestKeywordRuleRejectsOutOfRangeThresholds(t *testing.T) {
	invalid := map[string]struct {
		rule KeywordRule
		want string
	}{
		"fuzzy_threshold": {
			KeywordRule{Name: "k", Operator: "OR", Keywords: []string{"password"}, FuzzyMatch: true, FuzzyThreshold: -1},
			"fuzzy_threshold",
		},
		"bm25_threshold": {
			KeywordRule{Name: "k", Operator: "OR", Method: "bm25", Keywords: []string{"code"}, BM25Threshold: -0.5},
			"bm25_threshold",
		},
		"ngram_threshold": {
			KeywordRule{Name: "k", Operator: "OR", Method: "ngram", Keywords: []string{"urgent"}, NgramThreshold: -0.2},
			"ngram_threshold",
		},
		"bm25_threshold above 1": {
			KeywordRule{Name: "k", Operator: "OR", Method: "bm25", Keywords: []string{"code"}, BM25Threshold: 1.5},
			"bm25_threshold",
		},
		"ngram_threshold above 1": {
			KeywordRule{Name: "k", Operator: "OR", Method: "ngram", Keywords: []string{"urgent"}, NgramThreshold: 1.5},
			"ngram_threshold",
		},
	}
	for name, tc := range invalid {
		t.Run(name, func(t *testing.T) {
			err := ValidateKeywordRuleContract(tc.rule)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("ValidateKeywordRuleContract() error = %v, want it to name %s", err, tc.want)
			}
		})
	}

	valid := map[string]KeywordRule{
		"fuzzy default":   {Name: "k", Operator: "OR", Keywords: []string{"password"}, FuzzyMatch: true},
		"fuzzy exact":     {Name: "k", Operator: "OR", Keywords: []string{"password"}, FuzzyMatch: true, FuzzyThreshold: 1},
		"bm25 threshold":  {Name: "k", Operator: "OR", Method: "bm25", Keywords: []string{"code"}, BM25Threshold: 0.3},
		"ngram threshold": {Name: "k", Operator: "OR", Method: "ngram", Keywords: []string{"urgent"}, NgramThreshold: 0.4},
		"bm25 at 1":       {Name: "k", Operator: "OR", Method: "bm25", Keywords: []string{"code"}, BM25Threshold: 1},
		"ngram at 1":      {Name: "k", Operator: "OR", Method: "ngram", Keywords: []string{"urgent"}, NgramThreshold: 1},
	}
	for name, rule := range valid {
		if err := ValidateKeywordRuleContract(rule); err != nil {
			t.Errorf("%s: unexpected error: %v", name, err)
		}
	}
}
