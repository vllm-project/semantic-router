package pooldiagnostics

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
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
	refs := c.Recipes[0].Profile.Decisions[0].ModelRefs[:1]
	other := refs[0]
	other.ReasoningEffort = "low"
	c.Recipes[0].Profile.Decisions[0].ModelRefs = append(refs, other)
	r, err := Build(c, "public", "pool", profile())
	require.NoError(t, err)
	require.Equal(t, "high", r.Candidates[0].Candidate.Effort)
	require.Equal(t, "low", r.Candidates[1].Candidate.Effort)
	require.Equal(t, []int{0}, r.Candidates[1].DominatedBy)
	require.Equal(t, "unknown", r.Candidates[1].Domains[0].Role)
}
