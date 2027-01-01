package runtimemetrics

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"maps"
	"slices"
	"strings"
)

// RouterLoadBalancingPolicy identifies the downstream vLLM Router worker
// selection policy so SR can align its affinity and continuity hints without
// trying to select a replica URL directly.
type RouterLoadBalancingPolicy string

const (
	RouterPolicyUnknown       RouterLoadBalancingPolicy = "unknown"
	RouterPolicyRoundRobin    RouterLoadBalancingPolicy = "round_robin"
	RouterPolicyRandom        RouterLoadBalancingPolicy = "random"
	RouterPolicyPowerOfTwo    RouterLoadBalancingPolicy = "power_of_two"
	RouterPolicyCacheAware    RouterLoadBalancingPolicy = "cache_aware"
	RouterPolicyConsistentHash RouterLoadBalancingPolicy = "consistent_hash"
	RouterPolicyBucket        RouterLoadBalancingPolicy = "bucket"
)

// ParseRouterPolicy normalizes an operator-declared or Prometheus-observed
// vLLM Router load-balancing policy name.
func ParseRouterPolicy(raw string) RouterLoadBalancingPolicy {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "round_robin", "round-robin", "rr":
		return RouterPolicyRoundRobin
	case "random", "rand":
		return RouterPolicyRandom
	case "power_of_two", "power-of-two", "p2c":
		return RouterPolicyPowerOfTwo
	case "cache_aware", "cache-aware", "prefix_aware":
		return RouterPolicyCacheAware
	case "consistent_hash", "consistent-hash", "chash":
		return RouterPolicyConsistentHash
	case "bucket", "prefix_bucket":
		return RouterPolicyBucket
	default:
		return RouterPolicyUnknown
	}
}

// AffinityStrength classifies how strongly the downstream vLLM Router policy
// preserves session/prefix continuity when SR attaches affinity metadata.
type AffinityStrength string

const (
	AffinityStrengthStrong     AffinityStrength = "strong"
	AffinityStrengthBestEffort AffinityStrength = "best_effort"
	AffinityStrengthStateless  AffinityStrength = "stateless"
)

// DispatchConfig configures how SR maps logical candidate selections and
// session continuity into unmodified vLLM Router request headers and model IDs.
type DispatchConfig struct {
	ModelIDs             map[string]string         `json:"model_ids,omitempty"`
	RouterPolicy         RouterLoadBalancingPolicy `json:"router_policy,omitempty"`
	SessionAffinityHeader string                   `json:"session_affinity_header,omitempty"`
	PrefixHashHeader     string                    `json:"prefix_hash_header,omitempty"`
	TenantHeader         string                    `json:"tenant_header,omitempty"`
	EmitAffinityHeaders  bool                      `json:"emit_affinity_headers"`
}

// DefaultDispatchConfig returns the default vLLM Router dispatch mapping
// contract using standard session/prefix headers.
func DefaultDispatchConfig() DispatchConfig {
	return DispatchConfig{
		RouterPolicy:          RouterPolicyCacheAware,
		SessionAffinityHeader: "x-session-id",
		PrefixHashHeader:      "x-prefix-hash",
		TenantHeader:          "x-tenant-id",
		EmitAffinityHeaders:   true,
	}
}

// DispatchInput describes the selected logical model and request/session
// continuity facts to translate for vLLM Router dispatch.
type DispatchInput struct {
	LogicalModel     string
	PreviousModel    string
	DecisionName     string
	SessionID        string
	ConversationID   string
	UserID           string
	TurnIndex        int
	ActiveToolLoop   bool
	Switched         bool
	SystemPrefixText string
	Pool             *ModelPoolEvidence
	Manifest         *CapabilityManifest
}

// DispatchPlan is the auditable dispatch mapping result produced by SR before
// forwarding the request to an unmodified vLLM Router.
type DispatchPlan struct {
	LogicalModel             string                    `json:"logical_model"`
	ServedModelID            string                    `json:"served_model_id"`
	ModelIDMapped            bool                      `json:"model_id_mapped"`
	RouterPolicy             RouterLoadBalancingPolicy `json:"router_policy"`
	AffinityStrength         AffinityStrength          `json:"affinity_strength"`
	AffinityKey              string                    `json:"affinity_key,omitempty"`
	PrefixHash               string                    `json:"prefix_hash,omitempty"`
	Headers                  map[string]string         `json:"headers,omitempty"`
	DisaggregatedPool        bool                      `json:"disaggregated_pool,omitempty"`
	DisaggregatedComplete    bool                      `json:"disaggregated_complete,omitempty"`
	HealthyRegularReplicas   int                       `json:"healthy_regular_replicas"`
	OpenCircuitWorkers       int                       `json:"open_circuit_workers"`
	ContinuityPreserved      bool                      `json:"continuity_preserved"`
	WorkerPinningAttempted   bool                      `json:"worker_pinning_attempted"`
	Notes                    []string                  `json:"notes,omitempty"`
}

// Clone returns a deep copy of DispatchPlan.
func (d *DispatchPlan) Clone() *DispatchPlan {
	if d == nil {
		return nil
	}
	out := *d
	if len(d.Headers) > 0 {
		out.Headers = maps.Clone(d.Headers)
	}
	if len(d.Notes) > 0 {
		out.Notes = slices.Clone(d.Notes)
	}
	return &out
}

// DispatchMapper translates SR logical model choices and session continuity
// into vLLM Router served model IDs and policy-compatible affinity headers.
// It never attempts direct worker URL pinning.
type DispatchMapper struct {
	cfg DispatchConfig
}

// NewDispatchMapper constructs a DispatchMapper with normalized defaults.
func NewDispatchMapper(cfg DispatchConfig) *DispatchMapper {
	defaults := DefaultDispatchConfig()
	if cfg.RouterPolicy == "" {
		cfg.RouterPolicy = defaults.RouterPolicy
	} else {
		cfg.RouterPolicy = ParseRouterPolicy(string(cfg.RouterPolicy))
	}
	if strings.TrimSpace(cfg.SessionAffinityHeader) == "" {
		cfg.SessionAffinityHeader = defaults.SessionAffinityHeader
	}
	if strings.TrimSpace(cfg.PrefixHashHeader) == "" {
		cfg.PrefixHashHeader = defaults.PrefixHashHeader
	}
	if strings.TrimSpace(cfg.TenantHeader) == "" {
		cfg.TenantHeader = defaults.TenantHeader
	}
	if len(cfg.ModelIDs) > 0 {
		cfg.ModelIDs = maps.Clone(cfg.ModelIDs)
	}
	return &DispatchMapper{cfg: cfg}
}

// ResolveServedModel returns the exact model_id served by vLLM Router for a
// logical model name.
func (m *DispatchMapper) ResolveServedModel(logicalModel string) (string, bool) {
	trimmed := strings.TrimSpace(logicalModel)
	if m == nil || len(m.cfg.ModelIDs) == 0 {
		return trimmed, false
	}
	if mapped, ok := m.cfg.ModelIDs[trimmed]; ok && strings.TrimSpace(mapped) != "" {
		return strings.TrimSpace(mapped), strings.TrimSpace(mapped) != trimmed
	}
	return trimmed, false
}

// Plan builds a DispatchPlan for a selected model and request context.
func (m *DispatchMapper) Plan(in DispatchInput) (DispatchPlan, error) {
	if m == nil {
		m = NewDispatchMapper(DefaultDispatchConfig())
	}
	logical := strings.TrimSpace(in.LogicalModel)
	if logical == "" {
		return DispatchPlan{}, fmt.Errorf("dispatch input requires logical_model")
	}
	served, mapped := m.ResolveServedModel(logical)

	policy := m.cfg.RouterPolicy
	if in.Manifest != nil && in.Manifest.RouterPolicy != "" && policy == RouterPolicyUnknown {
		policy = ParseRouterPolicy(in.Manifest.RouterPolicy)
	}
	if in.Pool != nil && in.Pool.RouterMetrics != nil && len(in.Pool.RouterMetrics.PolicyDistribution) > 0 && policy == RouterPolicyUnknown {
		policy = dominantPolicy(in.Pool.RouterMetrics.PolicyDistribution)
	}

	strength := classifyAffinityStrength(policy)
	affinityKey := computeAffinityKey(in, served)
	prefixHash := computePrefixHash(in, served)

	plan := DispatchPlan{
		LogicalModel:           logical,
		ServedModelID:          served,
		ModelIDMapped:          mapped,
		RouterPolicy:           policy,
		AffinityStrength:       strength,
		AffinityKey:            affinityKey,
		PrefixHash:             prefixHash,
		ContinuityPreserved:    !in.Switched && affinityKey != "" && strength != AffinityStrengthStateless,
		WorkerPinningAttempted: false, // Hard invariant: SR never pins worker URLs on unmodified vLLM Router.
	}

	if in.Pool != nil {
		plan.HealthyRegularReplicas = in.Pool.HealthyRegularWorkers
		plan.OpenCircuitWorkers = in.Pool.OpenCircuitWorkers
		if in.Pool.Disaggregated != nil && in.Pool.Disaggregated.Enabled {
			plan.DisaggregatedPool = true
			plan.DisaggregatedComplete = in.Pool.Disaggregated.Complete
			if !in.Pool.Disaggregated.Complete {
				plan.Notes = append(plan.Notes, "disaggregated_pd_pool_incomplete")
			} else {
				plan.Notes = append(plan.Notes, "disaggregated_pd_two_stage_routing")
			}
		}
		if in.Pool.OpenCircuitWorkers > 0 {
			plan.Notes = append(plan.Notes, "pool_has_open_circuit_workers")
		}
	}

	if m.cfg.EmitAffinityHeaders {
		headers := make(map[string]string, 3)
		if affinityKey != "" && m.cfg.SessionAffinityHeader != "" {
			headers[m.cfg.SessionAffinityHeader] = affinityKey
		}
		if prefixHash != "" && m.cfg.PrefixHashHeader != "" &&
			(policy == RouterPolicyCacheAware || policy == RouterPolicyConsistentHash || policy == RouterPolicyBucket || policy == RouterPolicyUnknown) {
			headers[m.cfg.PrefixHashHeader] = prefixHash
		}
		if strings.TrimSpace(in.UserID) != "" && m.cfg.TenantHeader != "" && policy == RouterPolicyConsistentHash {
			headers[m.cfg.TenantHeader] = strings.TrimSpace(in.UserID)
		}
		if len(headers) > 0 {
			plan.Headers = headers
		}
	}

	switch strength {
	case AffinityStrengthStrong:
		plan.Notes = append(plan.Notes, "router_policy_preserves_prefix_or_hash_affinity")
	case AffinityStrengthBestEffort:
		plan.Notes = append(plan.Notes, "router_policy_balances_load_with_best_effort_locality")
	case AffinityStrengthStateless:
		plan.Notes = append(plan.Notes, "router_policy_stateless_worker_selection")
	}

	return plan, nil
}

func classifyAffinityStrength(policy RouterLoadBalancingPolicy) AffinityStrength {
	switch policy {
	case RouterPolicyCacheAware, RouterPolicyConsistentHash, RouterPolicyBucket:
		return AffinityStrengthStrong
	case RouterPolicyPowerOfTwo, RouterPolicyUnknown:
		return AffinityStrengthBestEffort
	case RouterPolicyRoundRobin, RouterPolicyRandom:
		return AffinityStrengthStateless
	default:
		return AffinityStrengthBestEffort
	}
}

func dominantPolicy(dist map[string]float64) RouterLoadBalancingPolicy {
	var bestName string
	var bestVal float64
	for name, val := range dist {
		if val > bestVal {
			bestVal = val
			bestName = name
		}
	}
	return ParseRouterPolicy(bestName)
}

func computeAffinityKey(in DispatchInput, servedModel string) string {
	base := strings.TrimSpace(in.SessionID)
	if base == "" {
		base = strings.TrimSpace(in.ConversationID)
	}
	if base == "" {
		return ""
	}
	// Scope the affinity key to the served model pool so a controlled switch
	// starts a clean pool-scoped affinity stream while staying deterministic
	// across turns on the same model.
	sum := sha256.Sum256([]byte(servedModel + ":" + base))
	return "sr-" + hex.EncodeToString(sum[:8])
}

func computePrefixHash(in DispatchInput, servedModel string) string {
	seed := strings.TrimSpace(in.SystemPrefixText)
	if seed == "" {
		seed = strings.TrimSpace(in.DecisionName) + ":" + strings.TrimSpace(in.SessionID)
	}
	if seed == ":" || seed == "" {
		return ""
	}
	sum := sha256.Sum256([]byte(servedModel + "|" + seed))
	return hex.EncodeToString(sum[:12])
}
