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
	Mode    string `yaml:"mode,omitempty" jsonschema:"enum=observe"`
	// Memory bounds what the Router keeps of each session.
	Memory SessionMemoryConfig `yaml:"memory,omitempty"`
	// Questions names the systemone rules whose answers the memory records.
	Questions SessionPolicyQuestions `yaml:"questions,omitempty"`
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
}

// SessionPolicyQuestions names the systemone rules the memory reads, by name.
// Unset, continuity, feedback and pace read the rules of those names, the
// questions config/fragments/signal/systemone declares, and role reads none.
type SessionPolicyQuestions struct {
	Continuity *string `yaml:"continuity,omitempty"`
	Feedback   *string `yaml:"feedback,omitempty"`
	Role       *string `yaml:"role,omitempty"`
	Pace       *string `yaml:"pace,omitempty"`
}

// The session policy's modes.
const SessionPolicyModeObserve = "observe"

// SessionPolicy is the resolved session policy.
type SessionPolicy struct {
	Enabled      bool
	Mode         string
	TTL          time.Duration
	MaxBytes     int
	ExcerptBytes int
	Continuity   string
	Feedback     string
	Role         string
	Pace         string
}

// EffectiveSessionPolicy resolves the session policy's defaults. A policy that
// is not enabled keeps no memory.
func (c RouterLearningProtectionConfig) EffectiveSessionPolicy() SessionPolicy {
	policy := SessionPolicy{
		Mode: SessionPolicyModeObserve, TTL: 2 * time.Hour, MaxBytes: 4096, ExcerptBytes: 120,
		Continuity: "continuity", Feedback: "feedback", Pace: "pace",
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
	for _, question := range []struct {
		name  *string
		field *string
	}{
		{cfg.Questions.Continuity, &policy.Continuity},
		{cfg.Questions.Feedback, &policy.Feedback},
		{cfg.Questions.Role, &policy.Role},
		{cfg.Questions.Pace, &policy.Pace},
	} {
		if question.name != nil {
			*question.field = strings.TrimSpace(*question.name)
		}
	}
	return policy
}
