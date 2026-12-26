package config

import (
	"fmt"
	"regexp"
	"strings"
)

func validateKeywordContracts(cfg *RouterConfig) (err error) {
	defer func() { err = cfg.inRecipe(err) }()
	for _, rule := range cfg.KeywordRules {
		if err := ValidateKeywordRuleContract(rule); err != nil {
			return fmt.Errorf("signals.keywords[%q]: %w", rule.Name, err)
		}
	}
	return nil
}

// KeywordUnscanned* are the on_unscanned policies of a keyword rule that
// reads the tool results, named as the pii rule's are.
const (
	KeywordUnscannedBestEffort = SystemOneUnscannedBestEffort
	KeywordUnscannedMatch      = SystemOneUnscannedMatch
	KeywordUnscannedNoMatch    = SystemOneUnscannedNoMatch
)

// ValidateKeywordRuleContract checks a keyword rule's keywords, method,
// explicit regex patterns, input, on_unscanned, and count or density against
// its operator and method. The keyword classifier and DSL compiler share it.
//
// A count is the number of places the rule's keywords occur, which only
// literal and regex matching locate: BM25 and n-gram rules score how similar
// the text is to each keyword, and fuzzy matching compares words by edit
// distance. A tool result is matched on its own with literal or regex
// keywords, which recognize the shape of a secret; the scored methods rank
// user prose, and a count has one text to count in.
func ValidateKeywordRuleContract(rule KeywordRule) error {
	if len(rule.Keywords) == 0 {
		// An AND rule over no keyword matches every text by accident, while
		// the catch-all is an explicit empty pattern: keywords: [""].
		return fmt.Errorf("rule needs at least one keyword; an empty pattern is the catch-all")
	}
	method := strings.ToLower(rule.Method)
	switch method {
	case "", "regex", "bm25", "ngram":
	default:
		return fmt.Errorf("unsupported keyword rule method: %q (valid: regex, bm25, ngram)", rule.Method)
	}
	if method == "regex" {
		for _, keyword := range rule.Keywords {
			if _, err := regexp.Compile(keyword); err != nil {
				return fmt.Errorf("invalid regex keyword %q: %w", keyword, err)
			}
			if _, err := regexp.Compile("(?i)" + keyword); err != nil {
				return fmt.Errorf("invalid case-insensitive regex keyword %q: %w", keyword, err)
			}
		}
	}
	if err := validateKeywordThresholds(rule); err != nil {
		return err
	}
	if err := validateKeywordInputContract(rule, method); err != nil {
		return err
	}
	measure, predicate := "count", rule.Count
	switch {
	case rule.Count != nil && rule.Density != nil:
		return fmt.Errorf("set count or density, not both")
	case rule.Density != nil:
		measure, predicate = "density", rule.Density
	case rule.Count == nil:
		return nil
	}
	if err := validateNumericPredicateContract(predicate); err != nil {
		return fmt.Errorf("%s: %w", measure, err)
	}
	if rule.Operator != "OR" {
		return fmt.Errorf("%s counts the keywords an OR rule finds; operator %q matches on which keywords occur", measure, rule.Operator)
	}
	if method != "" && method != "regex" {
		return fmt.Errorf("%s counts occurrences, which method %s does not locate; use literal keywords or method: regex", measure, rule.Method)
	}
	if rule.FuzzyMatch {
		return fmt.Errorf("%s counts occurrences, which fuzzy_match does not locate", measure)
	}
	return nil
}

// KeywordRuleFindsText reports why a rule cannot say where in a text it
// matched, which a rule must for masking to hide what it found: an OR rule of
// literal or regex keywords locates each occurrence, AND and NOR match on a
// combination or an absence, BM25, n-gram and fuzzy matching score
// similarity, and a count or density matches on how many there are.
func KeywordRuleFindsText(rule KeywordRule) error {
	switch method := strings.ToLower(rule.Method); {
	case rule.Operator != "OR":
		return fmt.Errorf("operator %s matches on which keywords occur, not where; use OR", rule.Operator)
	case method != "" && method != "regex":
		return fmt.Errorf("method %s scores similarity and does not locate a match; use literal keywords or method: regex", rule.Method)
	case rule.FuzzyMatch:
		return fmt.Errorf("fuzzy_match does not locate a match")
	case rule.Count != nil || rule.Density != nil:
		return fmt.Errorf("a count or density matches on how often keywords occur, not on one occurrence")
	}
	return nil
}

// validateKeywordInputContract checks the parts of the request a rule reads;
// method is the rule's method in lower case.
func validateKeywordInputContract(rule KeywordRule, method string) error {
	if !rule.Input.ReadsRequest() && !rule.Input.ToolResults && !rule.IncludeHistory {
		return fmt.Errorf("input.request: false leaves the current user turn out, so the rule reads input.tool_results or include_history")
	}
	if rule.OnUnscanned != "" && !rule.Input.ToolResults {
		return fmt.Errorf("on_unscanned decides a tool result the Router cannot read as text, so the rule reads input.tool_results")
	}
	switch rule.OnUnscanned {
	case "", KeywordUnscannedBestEffort, KeywordUnscannedMatch, KeywordUnscannedNoMatch:
	default:
		return fmt.Errorf("on_unscanned %q is not best_effort, match or no_match", rule.OnUnscanned)
	}
	if !rule.Input.ToolResults {
		return nil
	}
	if method != "" && method != "regex" {
		return fmt.Errorf("input.tool_results matches each tool result with literal or regex keywords; method %s scores user prose", rule.Method)
	}
	if rule.FuzzyMatch {
		return fmt.Errorf("input.tool_results matches each tool result with literal or regex keywords, which fuzzy_match does not")
	}
	if rule.Count != nil || rule.Density != nil {
		return fmt.Errorf("input.tool_results matches on which keywords occur in a tool result; count and density count one text")
	}
	return nil
}

// validateKeywordThresholds applies the ranges the DSL validator enforces, so
// a threshold the DSL refuses is refused in YAML too. A negative
// fuzzy_threshold makes a fuzzy rule never match (no word is within a negative
// edit distance), and a negative BM25 or n-gram threshold filters nothing.
// N-gram similarity is at most 1, so an ngram_threshold above 1 never matches;
// bm25_threshold takes the same [0, 1] range. Zero keeps meaning the default.
func validateKeywordThresholds(rule KeywordRule) error {
	switch {
	case rule.FuzzyThreshold < 0:
		return fmt.Errorf("fuzzy_threshold must be >= 0, got %d", rule.FuzzyThreshold)
	case rule.BM25Threshold < 0 || rule.BM25Threshold > 1:
		return fmt.Errorf("bm25_threshold must be between 0 and 1, got %v", rule.BM25Threshold)
	case rule.NgramThreshold < 0 || rule.NgramThreshold > 1:
		return fmt.Errorf("ngram_threshold must be between 0 and 1, got %v", rule.NgramThreshold)
	}
	return nil
}
