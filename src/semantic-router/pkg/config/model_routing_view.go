package config

import (
	"fmt"
	"math"
)

// Defaults and bounds of a decision deployment's routing view and scan
// window. A remote System One API takes longer the more it reads and its
// calls run under a short timeout, so a systemone deployment reads less per
// call by default: a decision model answers a routing view of 1024 tokens in
// about two seconds, and one of 1700 already takes nearly four.
const (
	DefaultRoutingViewTokens          = 8192
	DefaultSystemOneRoutingViewTokens = 1024
	DefaultRoutingViewHeadShare       = 0.25
	DefaultScanWindowTokens           = 8192
	DefaultScanWindowOverlap          = 512
	DefaultSystemOneScanWindowTokens  = 4096
	DefaultSystemOneScanWindowOverlap = 256
	DefaultScanWindowParallel         = 4
	MaxScanWindowParallel             = 64
	DefaultScanWindowRereadMargin     = 3.0
	MaxScanWindowRereadMargin         = 20.0
	MinModelInputTokens               = 256
	MaxModelInputTokens               = 1 << 20
)

// DeploymentRoutingView bounds what a routing question sends a decision
// deployment about a long input. A routing question is a rule that does not
// read its whole input (coverage truncate, every application preset but the
// guards). An input longer than the view is read as its head and its tail
// around a marker that says how much was left out; an input within it goes
// as it is. The view is sized in bytes: as many as MaxTokens tokens of the
// input take by the Router's estimate, at most four a token, about what prose
// takes, so a view of logs, code or JSON holds MaxTokens tokens too; and
// never more than the model's validated length less the question, a byte a
// token, so dense text cannot overrun the model.
type DeploymentRoutingView struct {
	// MaxTokens is the tokens a routing question reads at most (default 8192;
	// 1024 for a systemone deployment).
	MaxTokens int `yaml:"max_tokens,omitempty" json:"max_tokens,omitempty" jsonschema:"minimum=256,maximum=1048576"`
	// HeadShare is the part of the view the head takes; the tail takes the
	// rest (default 0.25).
	HeadShare *float64 `yaml:"head_share,omitempty" json:"head_share,omitempty" jsonschema:"minimum=0,maximum=1"`
}

// DeploymentScanWindow sizes the windows a guard rule (jailbreak, safety,
// pii) reads a long input in: windows of Tokens, each overlapping the one
// before by Overlap, read tail first, then head, then the middle by halves,
// each in a call of its own with at most MaxParallel in flight. Windows are
// sized in bytes as routing views are, so the model's validated length bounds
// a window whatever Tokens says and however dense the text; an input that
// needs more than 256 windows is read in larger ones between its head and
// its tail, up to that length.
type DeploymentScanWindow struct {
	// Tokens is the size of one window in tokens of prose, as four bytes
	// each (default 8192; 4096 for a systemone deployment).
	Tokens int `yaml:"tokens,omitempty" json:"tokens,omitempty" jsonschema:"minimum=256,maximum=1048576"`
	// Overlap is what two neighbouring windows share, so text across a cut
	// is read whole by one of them (default 512; 256 for a systemone
	// deployment); less than half a window.
	Overlap *int `yaml:"overlap,omitempty" json:"overlap,omitempty" jsonschema:"minimum=0"`
	// MaxParallel is how many windows of a request's guard scans the
	// deployment reads at a time (default 4). The windows read when the
	// signals' deadline ends are the ones a partial scan decides on.
	MaxParallel int `yaml:"max_parallel,omitempty" json:"max_parallel,omitempty" jsonschema:"minimum=1,maximum=64"`
	// MaxTokens is the largest a window grows to, in tokens of prose as four
	// bytes each, for an input whose windows of Tokens would number more than
	// 256, or whose scan falls behind the signals' deadline while larger
	// windows would still be read by it at the deployment's measured pace. By
	// default the model's validated length less the reserve, which bounds
	// every window whatever MaxTokens says.
	MaxTokens int `yaml:"max_tokens,omitempty" json:"max_tokens,omitempty" jsonschema:"minimum=256,maximum=1048576"`
	// RereadMargin is how far below its threshold, in log-odds, a window
	// larger than Tokens may put a rule that one window decides, short of a
	// match, and still be read again in windows of Tokens before the rule
	// resolves: a larger window dilutes what it holds, and dilution lowers a
	// score's log-odds by about the same amount at any threshold (default 3,
	// which re-reads from 0.91 for a rule at 0.995 and from 0.05 for one at
	// 0.5; 0 reads no window again).
	RereadMargin *float64 `yaml:"reread_margin,omitempty" json:"reread_margin,omitempty" jsonschema:"minimum=0,maximum=20"`
}

// RoutingViewTokens is the routing view's bound and head share the
// deployment reads, its own or its provider's default.
func (d ModelDeployment) RoutingViewTokens() (int, float64) {
	tokens, share := DefaultRoutingViewTokens, DefaultRoutingViewHeadShare
	if d.IsSystemOne() {
		tokens = DefaultSystemOneRoutingViewTokens
	}
	if view := d.RoutingView; view != nil {
		if view.MaxTokens > 0 {
			tokens = view.MaxTokens
		}
		if view.HeadShare != nil {
			share = *view.HeadShare
		}
	}
	return tokens, share
}

// ScanWindowTokens is the size and overlap of the deployment's scan
// windows, its own or its provider's default.
func (d ModelDeployment) ScanWindowTokens() (int, int) {
	tokens, overlap := DefaultScanWindowTokens, DefaultScanWindowOverlap
	if d.IsSystemOne() {
		tokens, overlap = DefaultSystemOneScanWindowTokens, DefaultSystemOneScanWindowOverlap
	}
	if window := d.ScanWindow; window != nil {
		if window.Tokens > 0 {
			tokens = window.Tokens
		}
		if window.Overlap != nil {
			overlap = *window.Overlap
		}
	}
	return tokens, min(overlap, tokens/2-1)
}

// ScanWindowParallel is how many of a request's guard windows the
// deployment reads at a time.
func (d ModelDeployment) ScanWindowParallel() int {
	if window := d.ScanWindow; window != nil && window.MaxParallel > 0 {
		return window.MaxParallel
	}
	return DefaultScanWindowParallel
}

// ScanWindowMaxTokens is the largest a window of the deployment grows to, in
// tokens of prose, or 0 for the model's validated length.
func (d ModelDeployment) ScanWindowMaxTokens() int {
	if window := d.ScanWindow; window != nil {
		return window.MaxTokens
	}
	return 0
}

// ScanWindowRereadMargin is how far below a rule's threshold, in log-odds, a
// window of the deployment larger than its configured size may put the rule,
// short of a match, to be read again in windows of that size.
func (d ModelDeployment) ScanWindowRereadMargin() float64 {
	if window := d.ScanWindow; window != nil && window.RereadMargin != nil {
		return *window.RereadMargin
	}
	return DefaultScanWindowRereadMargin
}

func (d ModelDeployment) validateInputViews() error {
	if d.RoutingView == nil && d.ScanWindow == nil {
		return nil
	}
	if !d.IsModelRuntime() && !d.IsSystemOne() {
		return fmt.Errorf("routing_view and scan_window bound what a decision model reads; they apply to model_runtime and systemone deployments")
	}
	if view := d.RoutingView; view != nil {
		if view.MaxTokens != 0 && (view.MaxTokens < MinModelInputTokens || view.MaxTokens > MaxModelInputTokens) {
			return fmt.Errorf("routing_view.max_tokens must be between %d and %d", MinModelInputTokens, MaxModelInputTokens)
		}
		if share := view.HeadShare; share != nil && (math.IsNaN(*share) || *share < 0 || *share > 1) {
			return fmt.Errorf("routing_view.head_share must be between 0 and 1")
		}
	}
	if window := d.ScanWindow; window != nil {
		if window.Tokens != 0 && (window.Tokens < MinModelInputTokens || window.Tokens > MaxModelInputTokens) {
			return fmt.Errorf("scan_window.tokens must be between %d and %d", MinModelInputTokens, MaxModelInputTokens)
		}
		tokens, _ := d.ScanWindowTokens()
		if overlap := window.Overlap; overlap != nil && (*overlap < 0 || *overlap >= tokens/2) {
			return fmt.Errorf("scan_window.overlap must be at least 0 and less than half of scan_window.tokens (%d)", tokens)
		}
		if window.MaxParallel < 0 || window.MaxParallel > MaxScanWindowParallel {
			return fmt.Errorf("scan_window.max_parallel must be between 1 and %d", MaxScanWindowParallel)
		}
		if window.MaxTokens != 0 && (window.MaxTokens < tokens || window.MaxTokens > MaxModelInputTokens) {
			return fmt.Errorf("scan_window.max_tokens must be at least scan_window.tokens (%d) and at most %d", tokens, MaxModelInputTokens)
		}
		if margin := window.RereadMargin; margin != nil && (math.IsNaN(*margin) || *margin < 0 || *margin > MaxScanWindowRereadMargin) {
			return fmt.Errorf("scan_window.reread_margin must be between 0 and %g", MaxScanWindowRereadMargin)
		}
	}
	return nil
}
