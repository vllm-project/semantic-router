package config

import (
	"strings"
	"time"
)

// SessionPolicyConfig is protection's session policy. In observe mode it keeps
// a routing memory of each agent session, under the session's protection key,
// and gives the decision model its summary through input.session_memory; it
// changes no routing. The memory holds labels, counts and hashes, never what a
// user wrote.
type SessionPolicyConfig struct {
	Enabled *bool  `yaml:"enabled,omitempty"`
	Mode    string `yaml:"mode,omitempty" jsonschema:"enum=observe,enum=apply"`
	// Memory bounds what the Router keeps of each session.
	Memory SessionMemoryConfig `yaml:"memory,omitempty"`
	// Questions names the systemone rules whose answers the memory records.
	Questions SessionPolicyQuestions `yaml:"questions,omitempty"`
	// Cues names the keyword rules the policy reads.
	Cues SessionPolicyCues `yaml:"cues,omitempty"`
	// CalibrationID names the base success rates the policy scores each
	// step with, and PriorsFile is their file; without a file the policy
	// reads placeholder rates.
	CalibrationID string `yaml:"calibration_id,omitempty"`
	PriorsFile    string `yaml:"priors_file,omitempty"`
	// Priors are the rates inline instead of a file, for a deployment that
	// renders its config and mounts no other file.
	Priors *SessionPriorsConfig `yaml:"priors,omitempty"`
	// ValueUSD is what an instruction solved first time is worth, the
	// weight that trades quality against spend (default 1), and MarginUSD
	// how much better than keep another step must be (default 0.02).
	ValueUSD  *float64 `yaml:"value_usd,omitempty" jsonschema:"minimum=0"`
	MarginUSD *float64 `yaml:"margin_usd,omitempty" jsonschema:"minimum=0"`
	// Failover moves a session off a vendor whose upstream answered one of
	// its requests with a server error.
	Failover SessionFailoverConfig `yaml:"failover,omitempty"`
	// FreshGate calibrates the gate on the step a new task starts on, which
	// the decisions that name its models turn on.
	FreshGate SessionFreshGateConfig `yaml:"fresh_gate,omitempty"`
}

// SessionFreshGateConfig calibrates the fresh gate. On a decision that turns
// it on, a new task that is coding work, by its harness or by the task-type
// answer, and whose complexity and role answers score at least
// ScoreThreshold starts on the decision's gated model; every other new task
// starts on its otherwise model. The score is P(complexity:easy) +
// P(role:ask) - P(complexity:hard).
type SessionFreshGateConfig struct {
	// CalibrationID names the calibration the thresholds come from.
	CalibrationID string `yaml:"calibration_id,omitempty"`
	// ScoreThreshold is the least score that passes coding work; a decision
	// can turn the gate on only once it is set.
	ScoreThreshold *float64 `yaml:"score_threshold,omitempty" jsonschema:"minimum=-1,maximum=2"`
	// TypeThreshold is how sure the task-type answer must be that the
	// instruction is code (default 0.5).
	TypeThreshold *float64 `yaml:"type_threshold,omitempty" jsonschema:"minimum=0,maximum=1"`
	// CodeHarnesses are the agent harnesses whose instructions are coding
	// work whatever the task-type answer says.
	CodeHarnesses []string `yaml:"code_harnesses,omitempty"`
}

// SessionFreshGate is the fresh gate's resolved calibration.
type SessionFreshGate struct {
	CalibrationID  string
	ScoreThreshold *float64
	TypeThreshold  float64
	CodeHarnesses  []string
}

// SessionFailoverConfig is a session's failover after a vendor's server
// error: the routed model is retried once when it failed before any answer
// byte, the request's fallback tries the candidates on other vendors first,
// nearest in rung to the step that failed, and the session keeps off the
// vendor for a cool-down. A model's vendor is its primary backend. Unlike
// the policy's observe mode, it routes.
type SessionFailoverConfig struct {
	Enabled *bool `yaml:"enabled,omitempty"`
	// CooldownSeconds is how long the session keeps off a vendor that failed
	// it again within ten minutes (default 600); after a first error it keeps
	// off for at most a minute. 0 orders the request's fallback and keeps
	// the session on.
	CooldownSeconds *int `yaml:"cooldown_seconds,omitempty" jsonschema:"minimum=0,maximum=86400"`
}

// SessionPriorsConfig are the chances an instruction succeeds first time at a
// step, by the step's place on its ladder and the instruction's complexity.
type SessionPriorsConfig struct {
	Bottom SessionPriorRates `yaml:"bottom"`
	Middle SessionPriorRates `yaml:"middle"`
	Top    SessionPriorRates `yaml:"top"`
}

// SessionPriorRates are one place's rates by complexity.
type SessionPriorRates struct {
	Easy   float64 `yaml:"easy" jsonschema:"required,exclusiveMinimum=0,exclusiveMaximum=1"`
	Medium float64 `yaml:"medium" jsonschema:"required,exclusiveMinimum=0,exclusiveMaximum=1"`
	Hard   float64 `yaml:"hard" jsonschema:"required,exclusiveMinimum=0,exclusiveMaximum=1"`
}

// Rates are the priors by place and complexity.
func (p SessionPriorsConfig) Rates() map[string]map[string]float64 {
	rates := map[string]map[string]float64{}
	for place, r := range map[string]SessionPriorRates{"bottom": p.Bottom, "middle": p.Middle, "top": p.Top} {
		rates[place] = map[string]float64{"easy": r.Easy, "medium": r.Medium, "hard": r.Hard}
	}
	return rates
}

// SessionMemoryConfig bounds a session's routing memory.
type SessionMemoryConfig struct {
	// TTLSeconds is how long an idle session's memory lives (default 7200).
	TTLSeconds *int `yaml:"ttl_seconds,omitempty" jsonschema:"minimum=60,maximum=86400"`
	// MaxBytes caps the encoded memory; the oldest records go first
	// (default 4096).
	MaxBytes *int `yaml:"max_bytes,omitempty" jsonschema:"minimum=1024,maximum=16384"`
	// OpenerExcerptBytes caps the part of a task's opening instruction a
	// summary quotes for one call (default 120).
	OpenerExcerptBytes *int `yaml:"opener_excerpt_bytes,omitempty" jsonschema:"minimum=16,maximum=400"`
	// MaxInstructions is how many of the session's latest instructions the
	// memory keeps a record of (default 16), MaxSegments how many tasks
	// (default 8) and MaxWarmModels how many models it remembers a warm
	// prompt cache on (default 8). MaxBytes must grow with them: 4096 bytes
	// per 16 instructions, 8 tasks and 8 models.
	MaxInstructions *int `yaml:"max_instructions,omitempty" jsonschema:"minimum=4,maximum=64"`
	MaxSegments     *int `yaml:"max_segments,omitempty" jsonschema:"minimum=2,maximum=32"`
	MaxWarmModels   *int `yaml:"max_warm_models,omitempty" jsonschema:"minimum=1,maximum=16"`
}

// SessionPolicyQuestions names the systemone rules the memory reads, by name.
// Unset, continuity, feedback, pace and task_type read the rules of those
// names, the questions config/fragments/signal/systemone declares, and role
// reads none.
type SessionPolicyQuestions struct {
	Continuity *string `yaml:"continuity,omitempty"`
	Feedback   *string `yaml:"feedback,omitempty"`
	Role       *string `yaml:"role,omitempty"`
	Pace       *string `yaml:"pace,omitempty"`
	// Complexity names a systemone rule whose choice is easy, medium or
	// hard; unset, the policy scores every instruction as medium.
	Complexity *string `yaml:"complexity,omitempty"`
	// TaskType names a systemone rule whose choice is code, knowledge,
	// writing or other: the kind of work the instruction asks for.
	TaskType *string `yaml:"task_type,omitempty"`
}

// SessionPolicyCues names the keyword rules the session policy reads. Unset,
// each reads the rule of config/fragments/signal/keyword/session-cues.yaml.
type SessionPolicyCues struct {
	// AnotherApproach is an explicit ask for another approach, read on every
	// instruction (default approach_cue).
	AnotherApproach *string `yaml:"another_approach,omitempty"`
	// Satisfied, Side and Back stand in for a continuity answer the decision
	// model did not give: the instruction continues the task, asks a side
	// question, or goes back to an earlier task (defaults satisfied_cue,
	// side_cue and back_cue). For a missing feedback answer, Satisfied stands
	// in for an approval and Wrong for a complaint about the last answer
	// (default wrong_cue).
	Satisfied *string `yaml:"satisfied,omitempty"`
	Side      *string `yaml:"side,omitempty"`
	Back      *string `yaml:"back,omitempty"`
	Wrong     *string `yaml:"wrong,omitempty"`
	// Reask is an instruction that only asks for the last answer again: it
	// stands in for a missing feedback answer as negative-implicit and
	// counts as a repeated instruction whatever the answer (default
	// reask_cue).
	Reask *string `yaml:"reask,omitempty"`
	// Faster and Deeper stand in for a pace answer the decision model did
	// not give: an ask for speed or for more careful reasoning (defaults
	// faster_cue and deeper_cue).
	Faster *string `yaml:"faster,omitempty"`
	Deeper *string `yaml:"deeper,omitempty"`
}

// The session policy's modes: observe records the policy's choice; apply
// also routes an instruction to the step it chooses.
const (
	SessionPolicyModeObserve = "observe"
	SessionPolicyModeApply   = "apply"
)

// SessionPolicy is the resolved session policy.
type SessionPolicy struct {
	Enabled         bool
	Mode            string
	TTL             time.Duration
	MaxBytes        int
	ExcerptBytes    int
	MaxInstructions int
	MaxSegments     int
	MaxWarmModels   int
	Continuity      string
	Feedback        string
	Role            string
	Pace            string
	Complexity      string
	TaskType        string
	AnotherApproach string
	SatisfiedCue    string
	SideCue         string
	BackCue         string
	WrongCue        string
	ReaskCue        string
	FasterCue       string
	DeeperCue       string
	CalibrationID   string
	PriorsFile      string
	// Priors are the inline rates by place and complexity, nil without them.
	Priors    map[string]map[string]float64
	ValueUSD  float64
	MarginUSD float64
	// Failover is whether the session fails over to other vendors after a
	// server error, and FailoverCooldown how long it keeps off the vendor.
	Failover         bool
	FailoverCooldown time.Duration
	FreshGate        SessionFreshGate
}

// EffectiveSessionPolicy resolves the session policy's defaults. A policy that
// is not enabled keeps no memory.
func (c RouterLearningProtectionConfig) EffectiveSessionPolicy() SessionPolicy {
	policy := SessionPolicy{
		Mode: SessionPolicyModeObserve, TTL: 2 * time.Hour, MaxBytes: 4096, ExcerptBytes: 120,
		MaxInstructions: 16, MaxSegments: 8, MaxWarmModels: 8,
		Continuity: "continuity", Feedback: "feedback", Pace: "pace", TaskType: "task_type",
		AnotherApproach: "approach_cue", SatisfiedCue: "satisfied_cue", SideCue: "side_cue", BackCue: "back_cue", WrongCue: "wrong_cue",
		ReaskCue: "reask_cue", FasterCue: "faster_cue", DeeperCue: "deeper_cue",
		ValueUSD: 1, MarginUSD: 0.02, FreshGate: SessionFreshGate{TypeThreshold: 0.5},
	}
	cfg := c.SessionPolicy
	if cfg == nil {
		return policy
	}
	policy.Enabled = cfg.Enabled != nil && *cfg.Enabled
	if mode := strings.TrimSpace(cfg.Mode); mode != "" {
		policy.Mode = mode
	}
	if cfg.Memory.TTLSeconds != nil {
		policy.TTL = time.Duration(*cfg.Memory.TTLSeconds) * time.Second
	}
	if cfg.Memory.MaxBytes != nil {
		policy.MaxBytes = *cfg.Memory.MaxBytes
	}
	if cfg.Memory.OpenerExcerptBytes != nil {
		policy.ExcerptBytes = *cfg.Memory.OpenerExcerptBytes
	}
	if cfg.Memory.MaxInstructions != nil {
		policy.MaxInstructions = *cfg.Memory.MaxInstructions
	}
	if cfg.Memory.MaxSegments != nil {
		policy.MaxSegments = *cfg.Memory.MaxSegments
	}
	if cfg.Memory.MaxWarmModels != nil {
		policy.MaxWarmModels = *cfg.Memory.MaxWarmModels
	}
	policy.CalibrationID, policy.PriorsFile = strings.TrimSpace(cfg.CalibrationID), strings.TrimSpace(cfg.PriorsFile)
	if cfg.Priors != nil {
		policy.Priors = cfg.Priors.Rates()
	}
	if cfg.ValueUSD != nil {
		policy.ValueUSD = *cfg.ValueUSD
	}
	if cfg.MarginUSD != nil {
		policy.MarginUSD = *cfg.MarginUSD
	}
	policy.Failover = cfg.Failover.Enabled != nil && *cfg.Failover.Enabled
	policy.FailoverCooldown = 10 * time.Minute
	if cfg.Failover.CooldownSeconds != nil {
		policy.FailoverCooldown = time.Duration(*cfg.Failover.CooldownSeconds) * time.Second
	}
	gate := cfg.FreshGate
	policy.FreshGate.CalibrationID = strings.TrimSpace(gate.CalibrationID)
	policy.FreshGate.ScoreThreshold, policy.FreshGate.CodeHarnesses = gate.ScoreThreshold, gate.CodeHarnesses
	if gate.TypeThreshold != nil {
		policy.FreshGate.TypeThreshold = *gate.TypeThreshold
	}
	for _, question := range []struct {
		name  *string
		field *string
	}{
		{cfg.Questions.Continuity, &policy.Continuity},
		{cfg.Questions.Feedback, &policy.Feedback},
		{cfg.Questions.Role, &policy.Role},
		{cfg.Questions.Pace, &policy.Pace},
		{cfg.Questions.Complexity, &policy.Complexity},
		{cfg.Questions.TaskType, &policy.TaskType},
		{cfg.Cues.AnotherApproach, &policy.AnotherApproach},
		{cfg.Cues.Satisfied, &policy.SatisfiedCue},
		{cfg.Cues.Side, &policy.SideCue},
		{cfg.Cues.Back, &policy.BackCue},
		{cfg.Cues.Wrong, &policy.WrongCue},
		{cfg.Cues.Reask, &policy.ReaskCue},
		{cfg.Cues.Faster, &policy.FasterCue},
		{cfg.Cues.Deeper, &policy.DeeperCue},
	} {
		if question.name != nil {
			*question.field = strings.TrimSpace(*question.name)
		}
	}
	return policy
}
