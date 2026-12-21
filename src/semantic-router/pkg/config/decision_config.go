package config

import (
	"slices"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
)

type UnknownPolicy string

const (
	RuleOnUnknownNoMatch     UnknownPolicy = "no_match"
	RuleOnUnknownMatch       UnknownPolicy = "match"
	RuleOnUnknownFailRequest UnknownPolicy = "fail_request"
)

var UnknownPolicies = []UnknownPolicy{RuleOnUnknownNoMatch, RuleOnUnknownMatch, RuleOnUnknownFailRequest}

func (p UnknownPolicy) IsValid() bool {
	return slices.Contains(UnknownPolicies, p)
}

func UnknownPolicyChoices() string {
	names := make([]string, len(UnknownPolicies))
	for i, policy := range UnknownPolicies {
		names[i] = string(policy)
	}
	return strings.Join(names[:len(names)-1], ", ") + ", or " + names[len(names)-1]
}

const DecisionActionRoute = "route"

// DecisionAction is an explicit action a matched decision applies instead of
// candidate ranking. The only supported type is "route": send the request to
// Destination, overriding a caller-pinned model, so a detected prompt attack
// cannot bypass the guard by naming a model. Destination must resolve in
// model_config and the decision's rules must reference a jailbreak signal.
type DecisionAction struct {
	Type        string `yaml:"type" json:"type" jsonschema:"required"`
	Destination string `yaml:"destination" json:"destination" jsonschema:"required"`
}

// Decision represents a routing decision that combines multiple rules with boolean logic.
type Decision struct {
	Name               string                     `yaml:"name"`
	Description        string                     `yaml:"description,omitempty"`
	Priority           int                        `yaml:"priority,omitempty"`
	Tier               int                        `yaml:"tier,omitempty"`
	OutputContract     string                     `yaml:"output_contract,omitempty" json:"output_contract,omitempty"`
	OutputContractSpec *OutputContractSpec        `yaml:"output_contract_spec,omitempty" json:"output_contract_spec,omitempty"`
	Rules              RuleCombination            `yaml:"rules"`
	Action             *DecisionAction            `yaml:"action,omitempty" json:"action,omitempty"`
	ModelRefs          []ModelRef                 `yaml:"modelRefs,omitempty"`
	Algorithm          *AlgorithmConfig           `yaml:"algorithm,omitempty"`
	Adaptations        DecisionAdaptationsConfig  `yaml:"adaptations,omitempty"`
	Reliability        *DecisionReliability       `yaml:"reliability,omitempty" json:"reliability,omitempty"`
	Fallback           *fallback.FallbackOverride `yaml:"fallback,omitempty" json:"fallback,omitempty"`
	// HostedToolExecutors replaces its recipe's, or global.router's,
	// hosted_tool_executors for the decision. Unset, those apply; an empty
	// list names no executor.
	HostedToolExecutors *[]string `yaml:"hosted_tool_executors,omitempty" json:"hosted_tool_executors,omitempty"`
	// OnRefusal replaces its recipe's on_refusal for the decision: pass or
	// switch_vendor (OnRefusalOf).
	OnRefusal string `yaml:"on_refusal,omitempty" json:"on_refusal,omitempty" jsonschema:"enum=pass,enum=switch_vendor"`
	// Plugins are the decision's effective plugins: its own layered over its
	// recipe's and global.plugins (DeclaredPlugins are its own).
	Plugins             []DecisionPlugin           `yaml:"plugins,omitempty"`
	CandidateIterations []CandidateIterationConfig `yaml:"candidateIterations,omitempty"`
	// Retention says what the Router keeps of the decision's answers.
	Retention *DecisionRetention `yaml:"retention,omitempty" json:"retention,omitempty"`
	// SessionPolicy overrides protection's session policy for the
	// instructions the decision matches.
	SessionPolicy *DecisionSessionPolicy `yaml:"session_policy,omitempty" json:"session_policy,omitempty"`
	// ToolTurnHold keeps the decision, and the model it selected, on the tool
	// turns that continue the instruction it matched, instead of evaluating
	// the recipe's signals again on each turn.
	ToolTurnHold *DecisionToolTurnHold `yaml:"tool_turn_hold,omitempty" json:"tool_turn_hold,omitempty"`
	// Output says which media the decision's answers carry; OutputContract
	// and OutputContractSpec shape the text of an answer.
	Output *DecisionOutput `yaml:"output,omitempty" json:"output,omitempty"`
	// Annotations carries bounded, non-executable decision metadata for replay
	// and transport projections. Executable behavior belongs in Plugins or the
	// decision's attributes.
	Annotations map[string]interface{} `yaml:"annotations,omitempty" json:"annotations,omitempty"`

	// declaredPlugins are the decision's own plugins once the loader layered
	// Plugins (pluginsLayered).
	declaredPlugins []DecisionPlugin
	pluginsLayered  bool
}

// DecisionRetention expresses keep / drop / prefer-retain semantics over the
// Router-owned response content of a decision. Its boolean and integer
// fields are tri-state pointers so we can distinguish "unset" from an
// explicit zero value; Move is unset when empty.
//
// Runtime consumes Drop (response-cache, memory, and Responses-object write
// suppression), TTLTurns (per-entry cache TTL bound), KeepCurrentModel
// (protection keeps the model its key holds, at the reasoning setting it
// holds, under either scope, when that model is a candidate), and Move (the
// decision routes to the step of its modelRefs ladder above, below or at the
// step protection holds, or to the next model). Drop does not delete
// existing objects or disable explicit history reads, telemetry, or
// backend-side persistence. PreferPrefixRetention is only reported; its
// session-aware scoring bias and KV-cache eviction integration are follow-up
// work. All set fields are also observed via log + trace attributes and
// reported in the retention member of x-vsr-trace (issues #1747, #2009).
type DecisionRetention struct {
	Drop                  *bool  `yaml:"drop,omitempty" json:"drop,omitempty"`
	TTLTurns              *int   `yaml:"ttl_turns,omitempty" json:"ttl_turns,omitempty"`
	KeepCurrentModel      *bool  `yaml:"keep_current_model,omitempty" json:"keep_current_model,omitempty"`
	PreferPrefixRetention *bool  `yaml:"prefer_prefix_retention,omitempty" json:"prefer_prefix_retention,omitempty"`
	Move                  string `yaml:"move,omitempty" json:"move,omitempty" jsonschema:"enum=up,enum=down,enum=keep,enum=next_model"`
}

// DecisionToolTurnHold optionally reuses a selected model for a bounded
// sequence of tool results in one explicitly identified session. It ends
// when the visible prefix changes, the exit condition is met or the limit
// is reached. The opening request does not count against the limit.
type DecisionToolTurnHold struct {
	// Steps bounds the tool turns, after the one the decision matched, the
	// decision serves.
	Steps int `yaml:"steps,omitempty" json:"steps,omitempty" jsonschema:"minimum=1,maximum=32"`
	// RetrySteps adds a single reserve for a still-open failure of the
	// opening operation. Steps plus retry_steps cannot exceed 32.
	RetrySteps int `yaml:"retry_steps,omitempty" json:"retry_steps,omitempty" jsonschema:"minimum=0,maximum=31"`
	// Exit selects the evidence required to end a hold before its limit.
	// An omitted exit preserves failure_clear behavior.
	Exit string `yaml:"exit,omitempty" json:"exit,omitempty" jsonschema:"enum=failure_clear,enum=repair,enum=progress"`
}

// The values tool_turn_hold.exit accepts.
const (
	// ToolTurnHoldExitFailureClear ends a hold when the instruction's failures
	// clear.
	ToolTurnHoldExitFailureClear = "failure_clear"
	// ToolTurnHoldExitRepair requires an observed recovery of the same operation.
	ToolTurnHoldExitRepair = "repair"
	// ToolTurnHoldExitProgress distinguishes a stalled loop from a failed operation.
	ToolTurnHoldExitProgress = "progress"
)

// ExitMode is when the hold stops serving; failure_clear when unset.
func (h *DecisionToolTurnHold) ExitMode() string {
	if h == nil || h.Exit == "" {
		return ToolTurnHoldExitFailureClear
	}
	return h.Exit
}

// ToolTurnHoldSteps is how many tool turns the decision keeps serving under
// tool_turn_hold; zero when the decision declares no hold.
func (d *Decision) ToolTurnHoldSteps() int {
	if d == nil || d.ToolTurnHold == nil {
		return 0
	}
	return d.ToolTurnHold.Steps
}

// DecisionSessionPolicy is a decision's override of the session policy.
type DecisionSessionPolicy struct {
	// ValueUSD is what an instruction the decision matches is worth when it
	// is solved first time; without it the policy's value_usd applies.
	ValueUSD *float64 `yaml:"value_usd,omitempty" json:"value_usd,omitempty" jsonschema:"minimum=0"`
	// FreshGate turns the session policy's fresh gate on for the decision.
	FreshGate *DecisionFreshGate `yaml:"fresh_gate,omitempty" json:"fresh_gate,omitempty"`
	// Mode is the session policy's mode for the instructions the decision
	// matches, observe or apply; without it the policy's mode applies.
	Mode string `yaml:"mode,omitempty" json:"mode,omitempty" jsonschema:"enum=observe,enum=apply"`
}

// SessionPolicyModeOf is the session policy's mode for the instructions a
// decision matches: its own, else the policy's.
func SessionPolicyModeOf(decision *Decision, policy SessionPolicy) string {
	if decision != nil && decision.SessionPolicy != nil && decision.SessionPolicy.Mode != "" {
		return decision.SessionPolicy.Mode
	}
	return policy.Mode
}

// DecisionFreshGate is the fresh gate on a decision: a new task the gate
// passes starts on Model, every other new task the decision matches on
// Otherwise, and a move up from Model goes to Otherwise. Both are models of
// the decision's ladder. Observe records what the gate would do; apply
// routes by it.
type DecisionFreshGate struct {
	Mode      string `yaml:"mode" json:"mode" jsonschema:"enum=observe,enum=apply"`
	Model     string `yaml:"model" json:"model"`
	Otherwise string `yaml:"otherwise" json:"otherwise"`
}

// The fresh gate's modes.
const (
	FreshGateModeObserve = "observe"
	FreshGateModeApply   = "apply"
)

// FreshGateOf is the fresh gate a decision turns on, nil without one.
func FreshGateOf(decision *Decision) *DecisionFreshGate {
	if decision == nil || decision.SessionPolicy == nil {
		return nil
	}
	return decision.SessionPolicy.FreshGate
}

// The moves of retention.move along a decision's ladder (ModelRef.Rung),
// whose steps are a model at a reasoning setting: up and down to the next
// step, which raises or lowers the effort on the same model before it
// changes model, keep to stay on the held step, and next_model to the
// nearest rung above with another model, or, at the top, below.
const (
	RetentionMoveUp        = "up"
	RetentionMoveDown      = "down"
	RetentionMoveKeep      = "keep"
	RetentionMoveNextModel = "next_model"
)

// Moves reports whether the decision moves along its ladder.
func (d *Decision) Moves() bool {
	return d != nil && d.Retention != nil && d.Retention.Move != ""
}

// CandidateIterationConfig is the canonical, bounded representation of a DSL
// FOR ... IN block over candidate models. It is declarative metadata consumed
// by selection/policy layers, not a runtime script.
type CandidateIterationConfig struct {
	Variable string                           `yaml:"variable"`
	Source   string                           `yaml:"source"`
	Models   []ModelRef                       `yaml:"models,omitempty"`
	Outputs  []CandidateIterationOutputConfig `yaml:"outputs,omitempty"`
}

// CandidateIterationOutputConfig describes how an iteration feeds an existing
// routing construct. The initial supported output is type=model, value=<var>.
type CandidateIterationOutputConfig struct {
	Type  string `yaml:"type"`
	Value string `yaml:"value,omitempty"`
}

// AlgorithmConfig is how a decision uses its candidate models: a selector
// chooses one before calling it, an executor calls several and returns one
// response. Each type's settings are the block named after it; Budget and
// OnError are the executors' shared settings.
type AlgorithmConfig struct {
	Type              string                      `yaml:"type"`
	MinimumCandidates int                         `yaml:"minimum_candidates,omitempty"`
	Budget            *AlgorithmBudget            `yaml:"budget,omitempty"`
	OnError           string                      `yaml:"on_error,omitempty"`
	MultiFactor       *MultiFactorSelectionConfig `yaml:"multi_factor,omitempty"`
	SystemOne         *SystemOneSelectionConfig   `yaml:"systemone,omitempty"`
	Escalate          *EscalateAlgorithmConfig    `yaml:"escalate,omitempty"`
	Fusion            *FusionAlgorithmConfig      `yaml:"fusion,omitempty"`
	ReMoM             *ReMoMAlgorithmConfig       `yaml:"remom,omitempty"`
	Ratings           *RatingsAlgorithmConfig     `yaml:"ratings,omitempty"`
	Workflows         *WorkflowsAlgorithmConfig   `yaml:"workflows,omitempty"`
	// Extensions holds the blocks of algorithm types registered outside the
	// Router, each under its type's name.
	Extensions map[string]*StructuredPayload `yaml:",inline" json:"-" jsonschema:"-"`
}

// extensionFields are the keys Extensions may hold: the registered
// algorithm types the Router does not build in.
func (*AlgorithmConfig) extensionFields() []string { return extensionAlgorithmTypes() }

type HybridWeightsConfig struct {
	LogprobWeight float64 `yaml:"logprob_weight,omitempty"`
	MarginWeight  float64 `yaml:"margin_weight,omitempty"`
}

type RatingsAlgorithmConfig struct {
	MaxConcurrent int `yaml:"max_concurrent,omitempty"`
}

type ReMoMAlgorithmConfig struct {
	BreadthSchedule              []int   `yaml:"breadth_schedule"`
	ModelDistribution            string  `yaml:"model_distribution,omitempty"`
	Temperature                  float64 `yaml:"temperature,omitempty"`
	IncludeReasoning             bool    `yaml:"include_reasoning,omitempty"`
	CompactionStrategy           string  `yaml:"compaction_strategy,omitempty"`
	CompactionTokens             int     `yaml:"compaction_tokens,omitempty"`
	SynthesisTemplate            string  `yaml:"synthesis_template,omitempty"`
	SynthesisModel               string  `yaml:"synthesis_model,omitempty"`
	MaxConcurrent                int     `yaml:"max_concurrent,omitempty"`
	MaxCompletionTokens          *int    `yaml:"max_completion_tokens,omitempty"`
	RoundTimeoutSeconds          int     `yaml:"round_timeout_seconds,omitempty"`
	MinSuccessfulResponses       int     `yaml:"min_successful_responses,omitempty"`
	ShuffleSeed                  int     `yaml:"shuffle_seed,omitempty"`
	IncludeIntermediateResponses bool    `yaml:"include_intermediate_responses,omitempty"`
	MaxResponsesPerRound         int     `yaml:"max_responses_per_round,omitempty"`
}

type ModelReasoningControl struct {
	UseReasoning         *bool  `yaml:"use_reasoning,omitempty"`
	ReasoningDescription string `yaml:"reasoning_description,omitempty"`
	ReasoningMode        string `yaml:"reasoning_mode,omitempty"`
	ReasoningEffort      string `yaml:"reasoning_effort,omitempty"`
}

type ModelRef struct {
	Model    string  `yaml:"model"`
	LoRAName string  `yaml:"lora_name,omitempty"`
	Weight   float64 `yaml:"weight,omitempty"`
	// Rung places the model on its decision's ladder, which retention.move
	// moves along, lowest first. The models of one rung are one step: the
	// first is its primary and the others its failover.
	Rung                  int `yaml:"rung,omitempty" json:"rung,omitempty" jsonschema:"minimum=0"`
	ModelReasoningControl `yaml:",inline"`
}

// RuleNode is a recursive boolean expression tree over signal references.
type RuleNode struct {
	Type       string            `yaml:"type,omitempty" json:"type,omitempty"`
	Name       string            `yaml:"name,omitempty" json:"name,omitempty"`
	Label      string            `yaml:"label,omitempty" json:"label,omitempty"`
	Predicate  *NumericPredicate `yaml:"predicate,omitempty" json:"predicate,omitempty"`
	OnError    string            `yaml:"on_error,omitempty" json:"on_error,omitempty"`
	OnUnknown  UnknownPolicy     `yaml:"on_unknown,omitempty" json:"on_unknown,omitempty"`
	Operator   string            `yaml:"operator,omitempty" json:"operator,omitempty"`
	Conditions []RuleNode        `yaml:"conditions,omitempty" json:"conditions,omitempty"`
}

func (n *RuleNode) IsLeaf() bool {
	return n.Type != ""
}

// IsEmpty reports whether a rule node was omitted entirely. At a decision
// root, this is the canonical YAML representation of an unconditional
// terminal decision. Evaluators must not infer that meaning for nested nodes.
func (n *RuleNode) IsEmpty() bool {
	return n.Type == "" && n.Name == "" && n.Operator == "" && len(n.Conditions) == 0
}

// IsCatchAll reports a decision that matches every request: omitted rules or
// an explicit AND with no conditions.
func (n *RuleNode) IsCatchAll() bool {
	if n.IsEmpty() {
		return true
	}
	return !n.IsLeaf() && strings.EqualFold(n.Operator, RuleOperatorAnd) && len(n.Conditions) == 0
}

type (
	RuleCombination = RuleNode
	RuleCondition   = RuleNode
)
