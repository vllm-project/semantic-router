// Package pooldiagnostics describes a declared pool without changing routing.
package pooldiagnostics

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/catalog"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

var ErrScope = errors.New("unknown recipe or decision")

// Profile fixes the workload and the evidence indices used for comparison.
// Costs are uncached input/output list-price estimates in Currency per request.
type Profile struct {
	ID                   string   `json:"id"`
	InputTokens          int      `json:"input_tokens"`
	OutputTokens         int      `json:"output_tokens"`
	Currency             string   `json:"currency"`
	QualityIndex         string   `json:"quality_index"`
	DomainIndices        []string `json:"domain_indices,omitempty"`
	RequiredCapabilities []string `json:"required_capabilities"`
}

func (p Profile) Validate() error {
	if strings.TrimSpace(p.ID) == "" || len(p.ID) > 128 || p.InputTokens < 0 || p.OutputTokens < 0 || p.InputTokens > 10000000 || p.OutputTokens > 10000000 || p.InputTokens+p.OutputTokens == 0 {
		return errors.New("profile needs an ID and a nonzero token mix (each count between 0 and 10000000)")
	}
	if len(p.Currency) != 3 || strings.IndexFunc(p.Currency, func(r rune) bool { return r < 'A' || r > 'Z' }) >= 0 {
		return errors.New("profile currency must be a three-letter uppercase code")
	}
	if !versioned(p.QualityIndex) || len(p.DomainIndices) > 16 {
		return errors.New("use a versioned quality index and at most 16 domain indices")
	}
	seen := map[string]bool{}
	for _, id := range p.DomainIndices {
		if !versioned(id) || seen[id] {
			return errors.New("domain indices must be distinct versioned identities")
		}
		seen[id] = true
	}
	if len(p.RequiredCapabilities) == 0 || len(p.RequiredCapabilities) > 16 {
		return errors.New("declare between 1 and 16 required capabilities for the comparison cohort")
	}
	for _, c := range p.RequiredCapabilities {
		if strings.TrimSpace(c) == "" {
			return errors.New("capability cannot be empty")
		}
	}
	return nil
}

func versioned(s string) bool {
	base, version, ok := strings.Cut(s, "@")
	return ok && strings.Contains(base, "/") && version != "" && len(s) <= 256
}

// Candidate retains all routing controls, even when evidence cannot resolve them.
type Candidate struct {
	Position     int    `json:"position"`
	Model        string `json:"model"`
	Catalog      string `json:"catalog,omitempty"`
	LoRA         string `json:"lora_name,omitempty"`
	Effort       string `json:"reasoning_effort,omitempty"`
	Mode         string `json:"reasoning_mode,omitempty"`
	UseReasoning *bool  `json:"use_reasoning,omitempty"`
	Description  string `json:"reasoning_description,omitempty"`
}
type Evidence struct {
	Index  string               `json:"index"`
	Status string               `json:"status"`
	Score  *float64             `json:"score,omitempty"`
	Result *catalog.IndexResult `json:"result,omitempty"`
	Gap    string               `json:"gap,omitempty"`
}
type DomainRole struct {
	Role     string   `json:"role"`
	Evidence Evidence `json:"evidence"`
}

// Price uses configured per-token rates at the declared reference mix. It does
// not claim to measure actual billed reasoning tokens.
type Price struct {
	Cost             *float64 `json:"cost_per_request,omitempty"`
	InputPerMillion  float64  `json:"input_per_million"`
	OutputPerMillion float64  `json:"output_per_million"`
	Source           string   `json:"source,omitempty"`
	Gap              string   `json:"gap,omitempty"`
}
type Row struct {
	Candidate   Candidate    `json:"candidate"`
	Role        string       `json:"role"`
	Quality     Evidence     `json:"quality"`
	Price       Price        `json:"price"`
	DominatedBy []int        `json:"dominated_by"`
	Domains     []DomainRole `json:"domains"`
	Gaps        []string     `json:"gaps"`
}
type Report struct {
	Recipe   string  `json:"recipe"`
	Decision string  `json:"decision"`
	Profile  Profile `json:"profile"`
	// EvidenceRevision hashes the report inputs, including materialized index
	// results and rates. It is not a provider quote version or a config version.
	EvidenceRevision string `json:"evidence_revision"`
	Candidates       []Row  `json:"candidates"`
}

// Build reads one immutable config. It performs no inference or selector calls.
// The quadratic comparison is bounded to 512 declared candidates.
func Build(cfg *config.RouterConfig, recipe, decision string, p Profile) (*Report, error) {
	if err := p.Validate(); err != nil {
		return nil, err
	}
	if cfg == nil {
		return nil, ErrScope
	}
	r, ok := cfg.RecipeByName(config.RecipeName(recipe))
	if !ok || recipe == "" || decision == "" {
		return nil, ErrScope
	}
	var refs []config.ModelRef
	found := false
	for _, d := range r.Profile.Decisions {
		if d.Name == decision {
			refs = d.ModelRefs
			found = true
			break
		}
	}
	if !found {
		return nil, ErrScope
	}
	if len(refs) > 512 {
		return nil, errors.New("diagnostics supports at most 512 declared candidates")
	}
	p.DomainIndices = slices.Clone(p.DomainIndices)
	slices.Sort(p.DomainIndices)
	p.RequiredCapabilities = slices.Clone(p.RequiredCapabilities)
	slices.Sort(p.RequiredCapabilities)
	p.RequiredCapabilities = slices.Compact(p.RequiredCapabilities)
	report := &Report{Recipe: recipe, Decision: decision, Profile: p, Candidates: make([]Row, 0, len(refs))}
	for i, ref := range refs {
		report.Candidates = append(report.Candidates, resolve(cfg, ref, i, p))
	}
	raw, err := json.Marshal(report)
	if err != nil {
		return nil, fmt.Errorf("encode diagnostic evidence: %w", err)
	}
	report.EvidenceRevision = fmt.Sprintf("sha256:%x", sha256.Sum256(raw))
	classify(report.Candidates)
	return report, nil
}

func resolve(cfg *config.RouterConfig, ref config.ModelRef, position int, p Profile) Row {
	params, exists := cfg.ModelConfig[ref.Model]
	row := Row{Candidate: Candidate{Position: position, Model: ref.Model, Catalog: params.Catalog, LoRA: ref.LoRAName, Effort: ref.ReasoningEffort, Mode: ref.ReasoningMode, Description: ref.ReasoningDescription}, Role: "unknown", DominatedBy: []int{}, Domains: []DomainRole{}, Gaps: []string{}}
	if ref.UseReasoning != nil {
		b := *ref.UseReasoning
		row.Candidate.UseReasoning = &b
	}
	switch {
	case !exists:
		row.Gaps = append(row.Gaps, "model identity is absent from the configured inventory")
	case ref.LoRAName != "":
		row.Gaps = append(row.Gaps, "adapter-specific evidence is unavailable; base-model evidence is not substituted")
	case ref.ReasoningMode != "" || ref.UseReasoning != nil || ref.ReasoningDescription != "":
		row.Gaps = append(row.Gaps, "evaluation evidence does not identify all requested reasoning controls")
	}
	for _, capability := range p.RequiredCapabilities {
		if !slices.Contains(params.Capabilities, capability) {
			row.Gaps = append(row.Gaps, "capability not established: "+capability)
		}
	}
	row.Quality = resolveEvidence(params, p.QualityIndex, ref.ReasoningEffort)
	for _, index := range p.DomainIndices {
		row.Domains = append(row.Domains, DomainRole{Role: "unknown", Evidence: resolveEvidence(params, index, ref.ReasoningEffort)})
	}
	pricing, priced := cfg.GetFullModelPricing(ref.Model)
	// Non-finite configured rates must remain a reportable gap, not make the
	// entire JSON report unencodable.
	if finite(pricing.PromptPer1M) {
		row.Price.InputPerMillion = pricing.PromptPer1M
	}
	if finite(pricing.CompletionPer1M) {
		row.Price.OutputPerMillion = pricing.CompletionPer1M
	}
	switch {
	case !priced:
		row.Price.Gap = "no configured price"
	case pricing.Currency != p.Currency:
		row.Price.Gap = "price currency differs from reference currency"
	case !finite(pricing.PromptPer1M) || !finite(pricing.CompletionPer1M) || pricing.PromptPer1M < 0 || pricing.CompletionPer1M < 0:
		row.Price.Gap = "invalid token rates"
	default:
		cost := (float64(p.InputTokens)*pricing.PromptPer1M + float64(p.OutputTokens)*pricing.CompletionPer1M) / 1e6
		if !finite(cost) {
			row.Price.Gap = "reference cost overflows"
			return row
		}
		row.Price.Cost = &cost
		row.Price.Source = "configured_model_token_rates"
		if provenance, _ := cfg.ModelPricingProvenance(ref.Model); provenance.CatalogListPrice {
			row.Price.Source = "catalog_model_token_rates"
		}
	}
	return row
}

func resolveEvidence(params config.ModelParams, index, effort string) Evidence {
	e := Evidence{Index: index, Status: "unknown"}
	result, ok := params.EvidenceResultAt(index, effort)
	if !ok {
		e.Gap = "no available evaluation at the requested index and effort"
		return e
	}
	if !finite(*result.Score) || !finite(result.Coverage) {
		e.Gap = "evaluation contains non-finite values"
		return e
	}
	e.Result = &result
	if result.Index != index || (effort != "" && result.ReasoningEffort != effort) || result.Coverage != 1 {
		e.Gap = "evaluation is incomplete or does not identify the requested index and effort"
		return e
	}
	e.Status = "available"
	e.Score = result.Score
	return e
}
func finite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }

// comparisonKey includes benchmark profiles so scores from different measured
// workloads never establish dominance, even if they share an index name.
func comparisonKey(e Evidence) string {
	if e.Status != "available" || e.Result == nil {
		return ""
	}
	type component struct {
		Benchmark, Metric, Profile, Index, Status string
		Profiles                                  []string
		Weight                                    float64
	}
	parts := make([]string, 0, len(e.Result.Components))
	for _, c := range e.Result.Components {
		profiles := slices.Clone(c.BenchmarkProfiles)
		slices.Sort(profiles)
		b, _ := json.Marshal(component{c.Benchmark, c.Metric, c.BenchmarkProfile, c.Index, c.Status, profiles, c.Weight})
		parts = append(parts, string(b))
	}
	slices.Sort(parts)
	return e.Index + "|" + strings.Join(parts, "|")
}

func classify(rows []Row) {
	qualityKeys := make([]string, len(rows))
	domainKeys := make([][]string, len(rows))
	for i, row := range rows {
		qualityKeys[i] = comparisonKey(row.Quality)
		domainKeys[i] = make([]string, len(row.Domains))
		for d, domain := range row.Domains {
			domainKeys[i][d] = comparisonKey(domain.Evidence)
		}
	}
	for i := range rows {
		a := &rows[i]
		if len(a.Gaps) > 0 {
			continue
		}
		if a.Quality.Status == "available" && a.Price.Cost != nil {
			a.Role = "frontier"
			for j, b := range rows {
				if i == j || len(b.Gaps) > 0 || b.Price.Cost == nil || qualityKeys[i] != qualityKeys[j] {
					continue
				}
				if *b.Quality.Score >= *a.Quality.Score && *b.Price.Cost <= *a.Price.Cost && (*b.Quality.Score > *a.Quality.Score || *b.Price.Cost < *a.Price.Cost) {
					a.Role = "dominated"
					a.DominatedBy = append(a.DominatedBy, b.Candidate.Position)
				}
			}
		}
		for d := range a.Domains {
			domain := &a.Domains[d]
			if domain.Evidence.Status != "available" {
				continue
			}
			domain.Role = "specialist"
			for j, b := range rows {
				if len(b.Gaps) == 0 && domainKeys[i][d] == domainKeys[j][d] && *b.Domains[d].Evidence.Score > *domain.Evidence.Score {
					domain.Role = "not_specialist"
					break
				}
			}
		}
	}
}
