package pooldiagnostics

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/catalog"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
)

const (
	quality = "test/overall@1"
	coding  = "test/coding@1"
)

func profile() Profile {
	return Profile{ID: "text-v1", InputTokens: 1000, OutputTokens: 1000, Currency: "USD", QualityIndex: quality, DomainIndices: []string{coding}, RequiredCapabilities: []string{"chat"}}
}

func fixture() *config.RouterConfig {
	cfg := &config.RouterConfig{}
	cfg.ModelConfig = map[string]config.ModelParams{}
	refs := []config.ModelRef{}
	for _, row := range []struct {
		name           string
		q, c, d        float64
		priced, scored bool
	}{
		{"balanced", .90, 2, .82, true, true},
		{"balanced-alt", .90, 2, .82, true, true},
		{"coding", .85, 3, .94, true, true},
		{"compact", .80, 1, .94, true, true},
		{"unpriced", .93, 0, .97, false, true},
		{"unscored", 0, 1.5, 0, true, false},
	} {
		params := config.ModelParams{Capabilities: []string{"chat"}, IndexResultsByEffort: map[string]map[string]catalog.IndexResult{"high": {}}}
		if row.priced {
			params.Pricing = config.ModelPricing{Currency: "USD", PromptPer1M: row.c / 2, CompletionPer1M: row.c / 2}
		}
		if row.scored {
			for index, score := range map[string]float64{quality: row.q, coding: row.d} {
				params.IndexResultsByEffort["high"][index] = catalog.IndexResult{Model: row.name, Index: index, ReasoningEffort: "high", Status: "available", Coverage: 1, Score: &score, Provenance: []string{"eval-v1"}}
			}
		}
		cfg.ModelConfig[row.name] = params
		refs = append(refs, config.ModelRef{Model: row.name, ModelReasoningControl: config.ModelReasoningControl{ReasoningEffort: "high"}})
	}
	cfg.Recipes = []config.RoutingRecipe{{Name: "public", Profile: config.RoutingProfile{Decisions: []config.Decision{{Name: "pool", ModelRefs: refs}}}}}
	return cfg
}

func TestRolesAndIndependentDomainEvidence(t *testing.T) {
	cfg := fixture()
	before, _ := json.Marshal(cfg)
	report, err := Build(cfg, "public", "pool", profile())
	require.NoError(t, err)
	rows := report.Candidates
	require.Equal(t, []string{"frontier", "frontier", "dominated", "frontier", "unknown", "unknown"}, roles(rows))
	require.Equal(t, []int{0, 1}, rows[2].DominatedBy)
	require.Equal(t, "specialist", rows[4].Domains[0].Role)
	require.Equal(t, "not_specialist", rows[2].Domains[0].Role)
	require.Nil(t, rows[4].Price.Cost)
	require.NotEmpty(t, rows[4].Price.Gap)
	require.Equal(t, "unknown", rows[5].Domains[0].Role)
	after, _ := json.Marshal(cfg)
	require.Equal(t, string(before), string(after))
	repeated, err := Build(cfg, "public", "pool", profile())
	require.NoError(t, err)
	require.Equal(t, report, repeated)
	// Without the unpriced leader both coding leaders remain tied, independently
	// of their overall roles.
	delete(cfg.ModelConfig["unpriced"].IndexResultsByEffort["high"], coding)
	tied, err := Build(cfg, "public", "pool", profile())
	require.NoError(t, err)
	require.Equal(t, "specialist", tied.Candidates[2].Domains[0].Role)
	require.Equal(t, "specialist", tied.Candidates[3].Domains[0].Role)
	require.NotEqual(t, report.EvidenceRevision, tied.EvidenceRevision)
}

func roles(rows []Row) []string {
	out := []string{}
	for _, r := range rows {
		out = append(out, r.Role)
	}
	return out
}

func TestIncompleteAndIncomparableEvidence(t *testing.T) {
	for _, tc := range []struct {
		name   string
		change func(*config.RouterConfig)
	}{
		{"effort", func(c *config.RouterConfig) { c.Recipes[0].Profile.Decisions[0].ModelRefs[0].ReasoningEffort = "low" }},
		{"adapter", func(c *config.RouterConfig) { c.Recipes[0].Profile.Decisions[0].ModelRefs[0].LoRAName = "custom" }},
		{"capability", func(c *config.RouterConfig) {
			p := c.ModelConfig["balanced"]
			p.Capabilities = nil
			c.ModelConfig["balanced"] = p
		}},
		{"partial", func(c *config.RouterConfig) {
			p := c.ModelConfig["balanced"]
			e := p.IndexResultsByEffort["high"][quality]
			e.Coverage = .5
			p.IndexResultsByEffort["high"][quality] = e
		}},
		{"currency", func(c *config.RouterConfig) {
			p := c.ModelConfig["balanced"]
			p.Pricing.Currency = "EUR"
			c.ModelConfig["balanced"] = p
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := fixture()
			tc.change(c)
			r, e := Build(c, "public", "pool", profile())
			require.NoError(t, e)
			require.Equal(t, "unknown", r.Candidates[0].Role)
		})
	}
	c := fixture()
	p := c.ModelConfig["coding"]
	e := p.IndexResultsByEffort["high"][quality]
	e.Components = []catalog.IndexComponentResult{{Benchmark: "test/run@1", BenchmarkProfile: "different", Status: "available", Weight: 1}}
	p.IndexResultsByEffort["high"][quality] = e
	r, err := Build(c, "public", "pool", profile())
	require.NoError(t, err)
	require.Equal(t, "frontier", r.Candidates[2].Role)
}

func TestValidationScopeAndFreePrice(t *testing.T) {
	c := fixture()
	_, err := Build(c, "other", "pool", profile())
	require.ErrorIs(t, err, ErrScope)
	_, err = Build(c, "public", "missing", profile())
	require.ErrorIs(t, err, ErrScope)
	p := profile()
	p.InputTokens = -1
	_, err = Build(c, "public", "pool", p)
	require.Error(t, err)
	p = profile()
	p.QualityIndex = "unversioned"
	require.Error(t, p.Validate())
	m := c.ModelConfig["compact"]
	m.Pricing = config.ModelPricing{Currency: "USD"}
	c.ModelConfig["compact"] = m
	r, err := Build(c, "public", "pool", profile())
	require.NoError(t, err)
	require.Equal(t, 0.0, *r.Candidates[3].Price.Cost)
	c.Recipes[0].Profile.Decisions[0].ModelRefs = nil
	r, err = Build(c, "public", "pool", profile())
	require.NoError(t, err)
	require.Empty(t, r.Candidates)
}

func BenchmarkReport(b *testing.B) {
	for _, n := range []int{8, 32, 128} {
		b.Run(fmt.Sprint(n), func(b *testing.B) {
			c := fixture()
			refs := make([]config.ModelRef, n)
			for i := range refs {
				refs[i] = c.Recipes[0].Profile.Decisions[0].ModelRefs[i%6]
			}
			c.Recipes[0].Profile.Decisions[0].ModelRefs = refs
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, err := Build(c, "public", "pool", profile()); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestPoolPermutationPreservesRoles(t *testing.T) {
	c := fixture()
	a, err := Build(c, "public", "pool", profile())
	require.NoError(t, err)
	refs := c.Recipes[0].Profile.Decisions[0].ModelRefs
	for i, j := 0, len(refs)-1; i < j; i, j = i+1, j-1 {
		refs[i], refs[j] = refs[j], refs[i]
	}
	b, err := Build(c, "public", "pool", profile())
	require.NoError(t, err)
	for i, row := range a.Candidates {
		other := b.Candidates[len(refs)-1-i]
		require.Equal(t, row.Candidate.Model, other.Candidate.Model)
		require.Equal(t, row.Role, other.Role)
		require.Equal(t, row.Domains, other.Domains)
		witnesses := []string{}
		for _, pos := range row.DominatedBy {
			witnesses = append(witnesses, a.Candidates[pos].Candidate.Model)
		}
		otherWitnesses := []string{}
		for _, pos := range other.DominatedBy {
			otherWitnesses = append(otherWitnesses, b.Candidates[pos].Candidate.Model)
		}
		require.ElementsMatch(t, witnesses, otherWitnesses)
	}
}

func TestDiagnosticsDoNotChangeSelectionOrRestoreExcludedCandidates(t *testing.T) {
	cfg := fixture()
	options := selection.DefaultMultiFactorConfig()
	options.Weights = selection.MultiFactorWeights{Cost: 1}
	selector := selection.NewMultiFactorSelector(options)
	selector.InitializeFromConfig(cfg.ModelConfig)
	refs := cfg.Recipes[0].Profile.Decisions[0].ModelRefs
	// The live request has already excluded other pool members. Diagnostics
	// still reports the declared pool, but cannot put those members back.
	for _, eligible := range [][]config.ModelRef{{refs[0], refs[2]}, {refs[2]}} {
		ctx := &selection.SelectionContext{CandidateModels: eligible}
		before, err := selector.Select(context.Background(), ctx)
		require.NoError(t, err)
		report, err := Build(cfg, "public", "pool", profile())
		require.NoError(t, err)
		require.Equal(t, "dominated", report.Candidates[2].Role)
		after, err := selector.Select(context.Background(), ctx)
		require.NoError(t, err)
		require.Equal(t, before.SelectedModel, after.SelectedModel)
		require.Equal(t, before.AllScores, after.AllScores)
		if len(eligible) == 1 {
			require.Equal(t, "coding", after.SelectedModel)
		}
	}
}

func TestPoolNonFinitePriceRemainsAnEvidenceGap(t *testing.T) {
	c := fixture()
	m := c.ModelConfig["balanced"]
	m.Pricing.PromptPer1M = math.NaN()
	c.ModelConfig["balanced"] = m
	r, err := Build(c, "public", "pool", profile())
	require.NoError(t, err)
	require.Equal(t, "unknown", r.Candidates[0].Role)
	require.Equal(t, "invalid token rates", r.Candidates[0].Price.Gap)
	_, err = json.Marshal(r)
	require.NoError(t, err)
}

func TestPoolRetainsSeparateEffortsOfTheSameModel(t *testing.T) {
	c := fixture()
	m := c.ModelConfig["balanced"]
	low := m.IndexResultsByEffort["high"][quality]
	low.ReasoningEffort = "low"
	score := .75
	low.Score = &score
	m.IndexResultsByEffort["low"] = map[string]catalog.IndexResult{quality: low}
	c.ModelConfig["balanced"] = m
	first := c.Recipes[0].Profile.Decisions[0].ModelRefs[0]
	other := first
	other.ReasoningEffort = "low"
	c.Recipes[0].Profile.Decisions[0].ModelRefs = []config.ModelRef{first, other}
	r, err := Build(c, "public", "pool", profile())
	require.NoError(t, err)
	require.Equal(t, "high", r.Candidates[0].Candidate.Effort)
	require.Equal(t, "low", r.Candidates[1].Candidate.Effort)
	require.Equal(t, []int{0}, r.Candidates[1].DominatedBy)
	require.Equal(t, "unknown", r.Candidates[1].Domains[0].Role)
}

func TestParsedPoolUsesComparableNestedEvidence(t *testing.T) {
	profile := profile()
	profile.QualityIndex = "test/outer@1"
	profile.DomainIndices = []string{"test/outer@1"}

	for _, tc := range []struct {
		name, secondProfile, overall, domain string
	}{
		{"same profile", "strict", "dominated", "not_specialist"},
		{"different profiles", "lenient", "frontier", "specialist"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			document := strings.Replace(parsedPool, "SECOND_PROFILE", tc.secondProfile, 1)
			cfg, err := config.ParseYAMLBytes([]byte(document))
			require.NoError(t, err)
			report, err := Build(cfg, "default", "pool", profile)
			require.NoError(t, err)
			require.Len(t, report.Candidates, 2)
			strict := report.Candidates[0]
			require.NotNil(t, strict.Candidate.UseReasoning)
			require.False(t, *strict.Candidate.UseReasoning)
			require.Empty(t, strict.Gaps)
			require.Equal(t, tc.overall, strict.Role)
			require.Equal(t, tc.domain, strict.Domains[0].Role)
			if tc.overall == "dominated" {
				require.Equal(t, []int{1}, strict.DominatedBy)
			} else {
				require.Empty(t, strict.DominatedBy)
			}
			require.Equal(t, "frontier", report.Candidates[1].Role)
			require.Equal(t, "specialist", report.Candidates[1].Domains[0].Role)

			// Enabling reasoning explicitly still requires matching evidence.
			ref := &cfg.Recipes[0].Profile.Decisions[0].ModelRefs[0]
			enabled := true
			ref.UseReasoning = &enabled
			report, err = Build(cfg, "default", "pool", profile)
			require.NoError(t, err)
			require.Equal(t, "unknown", report.Candidates[0].Role)
		})
	}
}

func TestPoolTreatsRoundedCoverageAsComplete(t *testing.T) {
	cfg := fixture()
	result := cfg.ModelConfig["balanced"].IndexResultsByEffort["high"][quality]
	result.Coverage = math.Nextafter(1, 0)
	cfg.ModelConfig["balanced"].IndexResultsByEffort["high"][quality] = result
	report, err := Build(cfg, "public", "pool", profile())
	require.NoError(t, err)
	require.Equal(t, "available", report.Candidates[0].Quality.Status)
	require.Equal(t, []int{0, 1}, report.Candidates[2].DominatedBy)
}

func TestPoolRejectsIncompleteNestedEvidence(t *testing.T) {
	cfg := fixture()
	results := cfg.ModelConfig["balanced"].IndexResultsByEffort["high"]
	outer := results[quality]
	outer.Components = []catalog.IndexComponentResult{{Index: coding, Status: "available", Weight: 1}}
	results[quality] = outer
	child := results[coding]
	child.Coverage = .5
	results[coding] = child

	report, err := Build(cfg, "public", "pool", profile())
	require.NoError(t, err)
	require.Equal(t, "unknown", report.Candidates[0].Role)
	require.Contains(t, report.Candidates[0].Quality.Gap, "nested index evidence")
}

const parsedPool = `
version: v0.5
evaluation:
  benchmarks:
    - id: test/bench@1
      display_name: Pool benchmark
      domain: coding
      default_profile: strict
      profiles:
        - {id: strict, display_name: Strict, description: Strict scoring}
        - {id: lenient, display_name: Lenient, description: Lenient scoring}
      metrics:
        - {id: accuracy, unit: proportion, direction: higher_is_better, range: [0, 1]}
  indices:
    - id: test/leaf@1
      display_name: Leaf
      aggregation: weighted_mean
      scale: [0, 1]
      missing: {policy: require_all}
      components:
        - benchmark: test/bench@1
          benchmark_profiles: [strict, lenient]
          metric: accuracy
          weight: 1
          normalization: {type: identity}
    - id: test/outer@1
      display_name: Outer
      aggregation: weighted_mean
      scale: [0, 1]
      missing: {policy: require_all}
      components:
        - index: test/leaf@1
          weight: 1
          normalization: {type: identity}
  records:
    - model: strict-model
      benchmark: test/bench@1
      benchmark_profile: strict
      metrics: {accuracy: 0.7}
    - model: second-model
      benchmark: test/bench@1
      benchmark_profile: SECOND_PROFILE
      metrics: {accuracy: 0.9}
providers:
  models:
    - name: strict-model
      capabilities: [chat]
      pricing: {currency: USD, prompt_per_1m: 2}
      backend_refs: [{provider: vllm, endpoint: "http://127.0.0.1:8000/v1"}]
    - name: second-model
      capabilities: [chat]
      pricing: {currency: USD, prompt_per_1m: 1}
      backend_refs: [{provider: vllm, endpoint: "http://127.0.0.1:8001/v1"}]
recipes:
  - name: default
    decisions:
      - name: pool
        modelRefs:
          - model: strict-model
          - model: second-model
`
