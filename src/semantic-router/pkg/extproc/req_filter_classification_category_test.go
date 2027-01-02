/*
Copyright 2025 vLLM Semantic Router.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package extproc

import (
	"context"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/decision"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
)

// evaluateCategory runs one decision through the decision engine and returns
// the category the request path records for it.
func evaluateCategory(t *testing.T, rules config.RuleCombination, signals *decision.SignalMatches) (*decision.DecisionResult, string) {
	t.Helper()
	decisions := []config.Decision{{
		Name:      "route",
		Rules:     rules,
		ModelRefs: []config.ModelRef{{Model: "small-model"}, {Model: "domain-model"}},
	}}
	result, err := decision.NewDecisionEngine(decisions, config.RoutingStrategyPriority).EvaluateDecisionsWithSignals(signals)
	if err != nil || result == nil {
		t.Fatalf("decision did not match: result=%v err=%v", result, err)
	}
	ctx := &RequestContext{}
	router := &OpenAIRouter{Config: &config.RouterConfig{}}
	category := router.applyDecisionResultToContext(result, ctx)
	if ctx.VSRSelectedCategory != category {
		t.Fatalf("VSRSelectedCategory = %q, returned category = %q", ctx.VSRSelectedCategory, category)
	}
	return result, category
}

// A condition that names one of a domain rule's labels matches as
// "domain:stem:physics". The category is the domain rule name, which is the
// key the static selector stores model_scores under.
func TestStaticSelectionUsesDomainScoresForLabelCondition(t *testing.T) {
	result, category := evaluateCategory(t,
		config.RuleCombination{Type: config.SignalTypeDomain, Name: "stem", Label: "physics"},
		&decision.SignalMatches{
			DomainRules:       []string{"stem", "stem:physics"},
			SignalConfidences: map[string]float64{"domain:stem": 0.9, "domain:stem:physics": 0.9},
		})
	static := selection.NewStaticSelector(selection.DefaultStaticConfig())
	static.InitializeFromConfig([]config.Category{{
		Name:   "stem",
		Labels: []string{"physics", "chemistry"},
		ModelScores: []config.ModelScore{
			{Model: "small-model", Score: 0.2},
			{Model: "domain-model", Score: 0.9},
		},
	}})
	selected, err := static.Select(context.Background(), &selection.SelectionContext{
		DecisionName:    result.Decision.Name,
		CategoryName:    category,
		CandidateModels: result.Decision.ModelRefs,
	})
	if err != nil {
		t.Fatalf("static select: %v", err)
	}
	if category != "stem" || selected.SelectedModel != "domain-model" {
		t.Fatalf("matched rules %v -> category %q -> static selected %q; want category \"stem\" and domain-model (score 0.9 > 0.2)",
			result.MatchedRules, category, selected.SelectedModel)
	}
}

// Config loading and the decision engine accept a mixed-case condition type,
// and the matched rule keeps that spelling ("Domain:math").
func TestDecisionCategoryForMixedCaseDomainType(t *testing.T) {
	result, category := evaluateCategory(t,
		config.RuleCombination{Type: "Domain", Name: "math"},
		&decision.SignalMatches{DomainRules: []string{"math"}})
	if category != "math" {
		t.Fatalf("matched rules %v -> category %q, want \"math\"", result.MatchedRules, category)
	}
}
