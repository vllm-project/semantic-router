package store

import (
	"maps"
	"slices"
)

// ToolWindowDiagnostics describes the pre-selection gates and the later
// dispatch separately. Identifiers are one-way digests of scoped session
// and tool prefixes. Never store command text, arguments or tool output.
type ToolWindowDiagnostics struct {
	Version    int               `json:"version"`
	Session    string            `json:"session,omitempty"`
	Sequence   int               `json:"sequence"`
	Turn       int               `json:"turn"`
	Committed  bool              `json:"committed"`
	Active     bool              `json:"active"`
	Batch      string            `json:"batch,omitempty"`
	Previous   string            `json:"previous,omitempty"`
	Origin     string            `json:"origin,omitempty"`
	Exit       string            `json:"exit,omitempty"`
	Suppressed map[string]string `json:"suppressed,omitempty"`
	Triggers   []string          `json:"triggers,omitempty"`
	Action     string            `json:"action"`
	Step       int               `json:"step"`
	Limit      int               `json:"limit"`
}

func (d *ToolWindowDiagnostics) Clone() *ToolWindowDiagnostics {
	if d == nil {
		return nil
	}
	out := *d
	out.Suppressed = maps.Clone(d.Suppressed)
	out.Triggers = slices.Clone(d.Triggers)
	return &out
}
