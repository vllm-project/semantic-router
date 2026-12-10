package config

import "testing"

// The schema tests parse config/config.yaml, they do not run it through Load,
// so a rule field that is in the canonical schema but never copied into
// Signals looks fine to them and arrives empty at runtime. This loads it the
// way the router does.
func TestReferenceConfigLoadsAndValidates(t *testing.T) {
	root := repoRootFromTestFile(t)
	cfg, err := Load(root + "/config/config.yaml")
	if err != nil {
		t.Fatalf("reference config failed to load: %v", err)
	}
	if len(cfg.ResponseJailbreakRules()) == 0 {
		t.Error("the response-direction jailbreak rule declared in the reference config did not survive the load")
	}
	var foundFuzzy bool
	for _, rule := range cfg.KeywordRules {
		if rule.Name != "fuzzy_sensitive_keywords" {
			continue
		}
		foundFuzzy = true
		if rule.Method != "" || !rule.FuzzyMatch || rule.FuzzyThreshold != 82 {
			t.Errorf("fuzzy_sensitive_keywords = {Method:%q FuzzyMatch:%v FuzzyThreshold:%d}, want empty method with fuzzy_match=true and fuzzy_threshold=82",
				rule.Method, rule.FuzzyMatch, rule.FuzzyThreshold)
		}
	}
	if !foundFuzzy {
		t.Error("fuzzy_sensitive_keywords rule declared in the reference config did not survive the load")
	}
}
