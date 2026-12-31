package handlers

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"time"

	"gopkg.in/yaml.v3"
)

const (
	rsiRunTimeout        = 120 * time.Second
	rsiCanaryRunTimeout  = 35 * time.Minute
	rsiCancelGracePeriod = 10 * time.Second
	rsiDefaultLoopEvery  = 300
	rsiMaxLedgerEntries  = 50
	rsiMaxOutputBytes    = 8192
	rsiDefaultProposer   = "d3_stage_bo"
	rsiDefaultAPIVersion = "rsi/v1alpha1"
)

// RSIPresetInfo describes one built-in self-evolution strategy preset.
type RSIPresetInfo struct {
	ID          string `json:"id"`
	Label       string `json:"label"`
	Description string `json:"description"`
}

// RSIIntentDTO is the structured JSON view of an RSI IntentSpec.
type RSIIntentDTO struct {
	Name            string   `json:"name"`
	Preset          string   `json:"preset"`
	AutonomyMode    string   `json:"autonomy_mode"`
	MinQuality      *float64 `json:"min_quality,omitempty"`
	MaxCostPer1K    *float64 `json:"max_cost_per_1k,omitempty"`
	MaxP95Ms        *float64 `json:"max_p95_ms,omitempty"`
	MaxErrorRate    *float64 `json:"max_error_rate,omitempty"`
	DecisionBackend string   `json:"decision_backend"`
	DecisionModel   string   `json:"decision_model,omitempty"`
	DecisionURL     string   `json:"decision_url,omitempty"`
	ExploreRate     float64  `json:"explore_rate"`
	LiveCanary      bool     `json:"live_canary"`
	Proposer        string   `json:"proposer"`
}

// RSILoopState describes the background continuous evolution loop.
type RSILoopState struct {
	Running      bool   `json:"running"`
	PID          int    `json:"pid,omitempty"`
	EverySeconds int    `json:"every_seconds,omitempty"`
	StartedAt    string `json:"started_at,omitempty"`
	LastError    string `json:"last_error,omitempty"`
	LastOutput   string `json:"last_output,omitempty"`
}

// RSIActiveVersion summarizes the currently active evolved version if present.
type RSIActiveVersion struct {
	ID           string `json:"id"`
	ParentID     string `json:"parent_id,omitempty"`
	CandidateID  string `json:"candidate_id,omitempty"`
	ConfigDigest string `json:"config_digest,omitempty"`
	TrafficMode  string `json:"traffic_mode,omitempty"`
	Decisions    int    `json:"decisions,omitempty"`
}

// RSILedgerEntry is one parsed row from <workdir>/ledger.jsonl.
type RSILedgerEntry struct {
	Timestamp string         `json:"timestamp,omitempty"`
	Kind      string         `json:"kind"`
	Payload   map[string]any `json:"payload,omitempty"`
}

// RSIStatusResponse is returned by GET /api/rsi/status.
type RSIStatusResponse struct {
	Workdir       string            `json:"workdir"`
	IntentPath    string            `json:"intent_path"`
	Configured    bool              `json:"configured"`
	Readonly      bool              `json:"readonly"`
	Intent        RSIIntentDTO      `json:"intent"`
	ActiveVersion *RSIActiveVersion `json:"active_version,omitempty"`
	Loop          RSILoopState      `json:"loop"`
	Ledger        []RSILedgerEntry  `json:"ledger"`
	Presets       []RSIPresetInfo   `json:"presets"`
}

// RSIOptions configures RSIHandler.
type RSIOptions struct {
	Workdir       string
	ConfigPath    string
	RouterAPIURL  string
	RoutingURL    string
	PythonBin     string
	RecipeLabDir  string
	Readonly      bool
	CommandRunner func(ctx context.Context, name string, args []string, env []string) ([]byte, error)
}

var (
	errRSIRollbackInProgress = errors.New("rsi rollback is in progress")
	rsiAllowedPresets        = map[string]bool{
		"cost_saver":    true,
		"balanced":      true,
		"quality_first": true,
		"latency_first": true,
	}
	rsiAllowedAutonomy = map[string]bool{
		"observe": true,
		"propose": true,
		"shadow":  true,
		"canary":  true,
		"auto":    true,
	}
	rsiAllowedDecisionBackends = map[string]bool{
		"auto":        true,
		"hosted_d3":   true,
		"local_d3":    true,
		"router_llm":  true,
		"openai_chat": true,
		"none":        true,
	}
	rsiBuiltinPresets = []RSIPresetInfo{
		{
			ID:          "cost_saver",
			Label:       "Cost Saver",
			Description: "Minimize token cost while maintaining the quality floor.",
		},
		{
			ID:          "balanced",
			Label:       "Balanced",
			Description: "Pareto-optimize quality and cost under latency and reliability caps.",
		},
		{
			ID:          "quality_first",
			Label:       "Quality First",
			Description: "Maximize answer quality within optional budget and latency caps.",
		},
		{
			ID:          "latency_first",
			Label:       "Latency First",
			Description: "Minimize P95 latency while protecting the quality floor.",
		},
	}
)

// RSIHandler serves configuration self-evolution (RSI) control-plane endpoints.
type RSIHandler struct {
	opts RSIOptions

	mu              sync.Mutex
	loopCmd         *exec.Cmd
	loopCancel      context.CancelFunc
	runSeq          uint64
	runDone         chan struct{}
	rollbackRunning bool
	loopState       RSILoopState
}

// NewRSIHandler creates a new RSIHandler with sensible defaults.
func NewRSIHandler(opts RSIOptions) *RSIHandler {
	if strings.TrimSpace(opts.Workdir) == "" {
		if envDir := strings.TrimSpace(os.Getenv("DASHBOARD_RSI_WORKDIR")); envDir != "" {
			opts.Workdir = envDir
		} else if opts.ConfigPath != "" {
			opts.Workdir = filepath.Join(filepath.Dir(opts.ConfigPath), "rsi")
		} else {
			opts.Workdir = "./data/rsi"
		}
	}
	if strings.TrimSpace(opts.PythonBin) == "" {
		if envPy := strings.TrimSpace(os.Getenv("DASHBOARD_RSI_PYTHON")); envPy != "" {
			opts.PythonBin = envPy
		} else {
			opts.PythonBin = "python3"
		}
	}
	if strings.TrimSpace(opts.RecipeLabDir) == "" {
		opts.RecipeLabDir = detectRecipeLabDir()
	}
	return &RSIHandler{opts: opts}
}

func detectRecipeLabDir() string {
	if envDir := strings.TrimSpace(os.Getenv("DASHBOARD_RSI_RECIPE_LAB_DIR")); envDir != "" {
		return envDir
	}
	candidates := []string{
		"tools/recipe-lab",
		"../tools/recipe-lab",
		"../../tools/recipe-lab",
	}
	for _, c := range candidates {
		if info, err := os.Stat(filepath.Join(c, "recipe_lab", "rsi", "cli.py")); err == nil && !info.IsDir() {
			if abs, err := filepath.Abs(c); err == nil {
				return abs
			}
			return c
		}
	}
	return ""
}

// Close stops any managed background rsi live process cleanly.
func (h *RSIHandler) Close() error {
	return h.stopLoop()
}

func (h *RSIHandler) intentPath() string {
	return filepath.Join(h.opts.Workdir, "intent.yaml")
}

func (h *RSIHandler) defaultIntent() RSIIntentDTO {
	return RSIIntentDTO{
		Name:            "default",
		Preset:          "balanced",
		AutonomyMode:    "shadow",
		DecisionBackend: "auto",
		ExploreRate:     0.3,
		LiveCanary:      true,
		Proposer:        rsiDefaultProposer,
	}
}

// StatusHandler handles GET /api/rsi/status.
func (h *RSIHandler) StatusHandler(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}
	resp := h.buildStatus()
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(resp)
}

// SaveIntentHandler handles PUT /api/rsi/intent.
func (h *RSIHandler) SaveIntentHandler(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPut && r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}
	if h.opts.Readonly {
		writeRSIError(w, http.StatusForbidden, "dashboard is in read-only mode")
		return
	}
	var req RSIIntentDTO
	if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&req); err != nil {
		log.Printf("rsi save intent invalid JSON: %v", err)
		writeRSIError(w, http.StatusBadRequest, "invalid JSON body")
		return
	}
	normalized, err := h.normalizeIntent(req)
	if err != nil {
		writeRSIError(w, http.StatusBadRequest, err.Error())
		return
	}
	if err := h.writeIntentYAML(normalized); err != nil {
		log.Printf("rsi save intent failed: %v", err)
		writeRSIError(w, http.StatusInternalServerError, "failed to save intent")
		return
	}
	resp := h.buildStatus()
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(resp)
}

// RunOnceHandler handles POST /api/rsi/run.
func (h *RSIHandler) RunOnceHandler(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}
	if h.opts.Readonly {
		writeRSIError(w, http.StatusForbidden, "dashboard is in read-only mode")
		return
	}
	if err := h.ensureIntentExists(); err != nil {
		writeRSIError(w, http.StatusBadRequest, err.Error())
		return
	}
	intent, _ := h.readIntentYAML()
	timeout := rsiRunTimeout
	if intent.LiveCanary && (intent.AutonomyMode == "canary" || intent.AutonomyMode == "auto") {
		timeout = rsiCanaryRunTimeout
	}

	h.mu.Lock()
	if h.loopState.Running {
		h.mu.Unlock()
		writeRSIError(w, http.StatusConflict, "rsi run or loop is already running")
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	h.runSeq++
	seq := h.runSeq
	done := make(chan struct{})
	h.runDone = done
	h.loopCancel = cancel
	h.loopState.Running = true
	h.loopState.PID = 0
	h.loopState.StartedAt = time.Now().UTC().Format(time.RFC3339)
	h.mu.Unlock()

	defer func() {
		cancel()
		h.mu.Lock()
		if h.runSeq == seq {
			h.loopState.Running = false
			h.loopState.PID = 0
			h.loopCancel = nil
			h.runDone = nil
		}
		h.mu.Unlock()
		close(done)
	}()

	args := []string{
		"-m", "recipe_lab.rsi.cli",
		"autotune",
		"--intent", h.intentPath(),
		"--workdir", h.opts.Workdir,
		"--rounds", "1",
	}
	out, err := h.execCLI(ctx, args)
	trimmed := trimTail(string(out), rsiMaxOutputBytes)
	h.mu.Lock()
	if h.runSeq == seq {
		h.loopState.LastOutput = trimmed
		if err != nil {
			h.loopState.LastError = err.Error()
		} else {
			h.loopState.LastError = ""
		}
	}
	h.mu.Unlock()

	if err != nil {
		log.Printf("rsi run failed: %v (output=%s)", err, trimmed)
		writeRSIError(w, http.StatusInternalServerError, "rsi run failed")
		return
	}
	var parsed any
	if json.Unmarshal(bytes.TrimSpace(out), &parsed) != nil {
		parsed = trimmed
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"status": "ok",
		"result": parsed,
		"state":  h.buildStatus(),
	})
}

// StartLoopHandler handles POST /api/rsi/loop/start.
func (h *RSIHandler) StartLoopHandler(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}
	if h.opts.Readonly {
		writeRSIError(w, http.StatusForbidden, "dashboard is in read-only mode")
		return
	}
	if err := h.ensureIntentExists(); err != nil {
		writeRSIError(w, http.StatusBadRequest, err.Error())
		return
	}
	every := rsiDefaultLoopEvery
	if r.Body != nil {
		var body struct {
			EverySeconds int `json:"every_seconds"`
		}
		if err := json.NewDecoder(io.LimitReader(r.Body, 64<<10)).Decode(&body); err == nil && body.EverySeconds >= 10 {
			every = body.EverySeconds
		}
	}

	h.mu.Lock()
	defer h.mu.Unlock()
	if h.loopState.Running {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"status": "already_running",
			"loop":   h.loopState,
		})
		return
	}

	ctx, cancel := context.WithCancel(context.Background())
	args := []string{
		"-m", "recipe_lab.rsi.cli",
		"autotune",
		"--intent", h.intentPath(),
		"--workdir", h.opts.Workdir,
		"--every", fmt.Sprintf("%d", every),
		"--forever",
	}
	// #nosec G204 -- PythonBin is configured at Dashboard startup and CLI module/flags are fixed.
	cmd := exec.CommandContext(ctx, h.opts.PythonBin, args...) //nolint:gosec
	cmd.Env = h.buildEnv()
	configureGracefulCmd(cmd)
	var buf cappedBuffer
	buf.limit = rsiMaxOutputBytes
	cmd.Stdout = &buf
	cmd.Stderr = &buf

	if err := cmd.Start(); err != nil {
		cancel()
		log.Printf("failed to start rsi live loop: %v", err)
		h.loopState.LastError = "failed to start rsi live loop"
		writeRSIError(w, http.StatusInternalServerError, "failed to start rsi live loop")
		return
	}
	h.runSeq++
	seq := h.runSeq
	done := make(chan struct{})
	h.runDone = done
	h.loopCmd = cmd
	h.loopCancel = cancel
	h.loopState = RSILoopState{
		Running:      true,
		PID:          cmd.Process.Pid,
		EverySeconds: every,
		StartedAt:    time.Now().UTC().Format(time.RFC3339),
	}

	go func(c *exec.Cmd, out *cappedBuffer, mySeq uint64, myDone chan struct{}) {
		waitErr := c.Wait()
		h.mu.Lock()
		if h.runSeq == mySeq {
			h.loopCmd = nil
			h.loopCancel = nil
			h.runDone = nil
			h.loopState.Running = false
			h.loopState.PID = 0
			h.loopState.LastOutput = out.String()
			// A stop cancels ctx and SIGTERMs the process, which then exits
			// with a signal or a non-zero status: that is not a failure.
			if waitErr != nil && ctx.Err() == nil {
				h.loopState.LastError = waitErr.Error()
			}
		}
		h.mu.Unlock()
		close(myDone)
	}(cmd, &buf, seq, done)

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"status": "started",
		"loop":   h.loopState,
	})
}

// StopLoopHandler handles POST /api/rsi/loop/stop.
func (h *RSIHandler) StopLoopHandler(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}
	if h.opts.Readonly {
		writeRSIError(w, http.StatusForbidden, "dashboard is in read-only mode")
		return
	}
	err := h.stopNonRollback()
	if errors.Is(err, errRSIRollbackInProgress) {
		writeRSIError(w, http.StatusConflict, "rsi rollback is in progress")
		return
	}
	h.mu.Lock()
	state := h.loopState
	h.mu.Unlock()
	if err != nil {
		log.Printf("failed to stop rsi loop: %v", err)
		writeRSIError(w, http.StatusInternalServerError, "failed to stop rsi loop")
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"status": "stopped",
		"loop":   state,
	})
}

// RollbackHandler handles POST /api/rsi/rollback.
func (h *RSIHandler) RollbackHandler(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}
	if h.opts.Readonly {
		writeRSIError(w, http.StatusForbidden, "dashboard is in read-only mode")
		return
	}
	if err := h.ensureIntentExists(); err != nil {
		writeRSIError(w, http.StatusBadRequest, err.Error())
		return
	}
	if err := h.stopNonRollback(); err != nil {
		if errors.Is(err, errRSIRollbackInProgress) {
			writeRSIError(w, http.StatusConflict, "rsi rollback is already in progress")
			return
		}
		log.Printf("rsi rollback failed to stop active run: %v", err)
		writeRSIError(w, http.StatusInternalServerError, "failed to stop active rsi run before rollback")
		return
	}

	h.mu.Lock()
	if h.loopState.Running || h.rollbackRunning {
		h.mu.Unlock()
		writeRSIError(w, http.StatusConflict, "rsi operation is already running")
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), rsiRunTimeout)
	h.runSeq++
	seq := h.runSeq
	done := make(chan struct{})
	h.runDone = done
	// Do not wire rollback's cancel into loopCancel so Stop cannot SIGTERM an in-flight rollback.
	h.loopCancel = nil
	h.rollbackRunning = true
	h.loopState.Running = true
	h.loopState.PID = 0
	h.loopState.StartedAt = time.Now().UTC().Format(time.RFC3339)
	h.mu.Unlock()

	defer func() {
		cancel()
		h.mu.Lock()
		if h.runSeq == seq {
			h.rollbackRunning = false
			h.loopState.Running = false
			h.loopState.PID = 0
			h.loopCancel = nil
			h.runDone = nil
		}
		h.mu.Unlock()
		close(done)
	}()

	args := []string{
		"-m", "recipe_lab.rsi.cli",
		"rollback",
		"--intent", h.intentPath(),
		"--workdir", h.opts.Workdir,
	}
	out, err := h.execCLI(ctx, args)
	trimmed := trimTail(string(out), rsiMaxOutputBytes)
	h.mu.Lock()
	if h.runSeq == seq {
		h.loopState.LastOutput = trimmed
		if err != nil {
			h.loopState.LastError = err.Error()
		} else {
			h.loopState.LastError = ""
		}
	}
	h.mu.Unlock()
	if err != nil {
		log.Printf("rsi rollback failed: %v (output=%s)", err, trimmed)
		writeRSIError(w, http.StatusInternalServerError, "rsi rollback failed")
		return
	}
	var parsed any
	if json.Unmarshal(bytes.TrimSpace(out), &parsed) != nil {
		parsed = trimmed
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"status": "ok",
		"result": parsed,
		"state":  h.buildStatus(),
	})
}

func (h *RSIHandler) stopNonRollback() error {
	h.mu.Lock()
	if h.rollbackRunning {
		h.mu.Unlock()
		return errRSIRollbackInProgress
	}
	cancel := h.loopCancel
	done := h.runDone
	running := h.loopState.Running
	if cancel != nil {
		cancel()
	}
	h.mu.Unlock()

	if running && done != nil {
		<-done
	}
	return nil
}

func (h *RSIHandler) stopLoop() error {
	h.mu.Lock()
	cancel := h.loopCancel
	done := h.runDone
	running := h.loopState.Running
	if cancel != nil {
		cancel()
	}
	h.mu.Unlock()

	if running && done != nil {
		<-done
	}
	return nil
}

func configureGracefulCmd(cmd *exec.Cmd) {
	cmd.Cancel = func() error {
		if cmd.Process == nil {
			return nil
		}
		return cmd.Process.Signal(syscall.SIGTERM)
	}
	cmd.WaitDelay = rsiCancelGracePeriod
}

func (h *RSIHandler) ensureIntentExists() error {
	if _, err := os.Stat(h.intentPath()); err != nil {
		return errors.New("intent.yaml not found; save a self-evolution intent first")
	}
	return nil
}

func (h *RSIHandler) buildEnv() []string {
	env := os.Environ()
	if h.opts.RecipeLabDir == "" {
		return env
	}
	existing := os.Getenv("PYTHONPATH")
	joined := h.opts.RecipeLabDir
	if existing != "" {
		joined = h.opts.RecipeLabDir + string(os.PathListSeparator) + existing
	}
	out := make([]string, 0, len(env)+1)
	replaced := false
	for _, kv := range env {
		if strings.HasPrefix(kv, "PYTHONPATH=") {
			out = append(out, "PYTHONPATH="+joined)
			replaced = true
			continue
		}
		out = append(out, kv)
	}
	if !replaced {
		out = append(out, "PYTHONPATH="+joined)
	}
	return out
}

func (h *RSIHandler) execCLI(ctx context.Context, args []string) ([]byte, error) {
	env := h.buildEnv()
	if h.opts.CommandRunner != nil {
		return h.opts.CommandRunner(ctx, h.opts.PythonBin, args, env)
	}
	// #nosec G204 -- PythonBin is configured at Dashboard startup and CLI module/flags are fixed.
	cmd := exec.CommandContext(ctx, h.opts.PythonBin, args...) //nolint:gosec
	cmd.Env = env
	configureGracefulCmd(cmd)
	return cmd.CombinedOutput()
}

func (h *RSIHandler) normalizeIntent(in RSIIntentDTO) (RSIIntentDTO, error) {
	out := in
	out.Name = strings.TrimSpace(out.Name)
	if out.Name == "" {
		out.Name = "default"
	}
	out.Preset = strings.TrimSpace(out.Preset)
	if out.Preset == "" {
		out.Preset = "balanced"
	}
	if !rsiAllowedPresets[out.Preset] {
		return out, fmt.Errorf("unsupported preset %q", out.Preset)
	}
	out.AutonomyMode = strings.TrimSpace(out.AutonomyMode)
	if out.AutonomyMode == "" {
		out.AutonomyMode = "shadow"
	}
	if !rsiAllowedAutonomy[out.AutonomyMode] {
		return out, fmt.Errorf("unsupported autonomy_mode %q", out.AutonomyMode)
	}
	out.DecisionBackend = strings.TrimSpace(out.DecisionBackend)
	if out.DecisionBackend == "" {
		out.DecisionBackend = "auto"
	}
	if !rsiAllowedDecisionBackends[out.DecisionBackend] {
		return out, fmt.Errorf("unsupported decision_backend %q", out.DecisionBackend)
	}
	out.DecisionModel = strings.TrimSpace(out.DecisionModel)
	out.DecisionURL = strings.TrimSpace(out.DecisionURL)
	if out.MinQuality != nil && (*out.MinQuality < 0 || *out.MinQuality > 1) {
		return out, errors.New("min_quality must be between 0 and 1")
	}
	if out.MaxCostPer1K != nil && *out.MaxCostPer1K <= 0 {
		return out, errors.New("max_cost_per_1k must be positive")
	}
	if out.MaxP95Ms != nil && *out.MaxP95Ms <= 0 {
		return out, errors.New("max_p95_ms must be positive")
	}
	if out.MaxErrorRate != nil && (*out.MaxErrorRate < 0 || *out.MaxErrorRate > 1) {
		return out, errors.New("max_error_rate must be between 0 and 1")
	}
	if out.ExploreRate < 0 || out.ExploreRate > 1 {
		return out, errors.New("explore_rate must be between 0 and 1")
	}
	out.Proposer = rsiDefaultProposer
	return out, nil
}

func (h *RSIHandler) writeIntentYAML(intent RSIIntentDTO) error {
	if err := os.MkdirAll(h.opts.Workdir, 0o755); err != nil {
		return err
	}
	constraints := map[string]any{}
	if intent.MinQuality != nil {
		constraints["quality"] = map[string]any{"min_quality": *intent.MinQuality}
	}
	if intent.MaxCostPer1K != nil {
		constraints["cost"] = map[string]any{
			"max_cost_per_1k": *intent.MaxCostPer1K,
			"max_cost":        *intent.MaxCostPer1K / 1000.0,
		}
	}
	if intent.MaxP95Ms != nil {
		constraints["latency"] = map[string]any{"max_p95_ms": *intent.MaxP95Ms}
	}
	if intent.MaxErrorRate != nil {
		constraints["reliability"] = map[string]any{"max_error_rate": *intent.MaxErrorRate}
	}

	bindings := map[string]any{
		"evidence":         "replay_api",
		"prune":            true,
		"internal_llm":     true,
		"agent_plugins":    0,
		"live_canary":      intent.LiveCanary,
		"explore_rate":     intent.ExploreRate,
		"decision_backend": intent.DecisionBackend,
	}
	if replayPath := strings.TrimSpace(os.Getenv("DASHBOARD_RSI_REPLAY_PATH")); replayPath != "" {
		bindings["evidence"] = "replay_file"
		bindings["replay_path"] = replayPath
		bindings["internal_llm"] = false
	}
	if h.opts.RouterAPIURL != "" {
		bindings["router_mgmt_url"] = h.opts.RouterAPIURL
		bindings["actuator"] = "management"
	}
	if h.opts.RoutingURL != "" {
		bindings["router_url"] = h.opts.RoutingURL
	}
	if h.opts.ConfigPath != "" {
		bindings["base_config"] = h.opts.ConfigPath
		bindings["config_path"] = h.opts.ConfigPath
	}
	if intent.DecisionModel != "" {
		bindings["decision_model"] = intent.DecisionModel
	}
	if intent.DecisionURL != "" {
		if intent.DecisionBackend == "local_d3" {
			bindings["d3_local_url"] = intent.DecisionURL
		} else {
			bindings["decision_url"] = intent.DecisionURL
		}
	}

	autonomyBlock := map[string]any{
		"mode": intent.AutonomyMode,
	}
	if !intent.LiveCanary && (intent.AutonomyMode == "auto" || intent.AutonomyMode == "canary") {
		autonomyBlock["graduation"] = map[string]any{
			"require_shadow_days":      0,
			"require_canary_successes": 0,
		}
	}

	doc := map[string]any{
		"apiVersion": rsiDefaultAPIVersion,
		"kind":       "IntentSpec",
		"metadata": map[string]any{
			"name": intent.Name,
		},
		"spec": map[string]any{
			"profile":  intent.Preset,
			"autonomy": autonomyBlock,
			"long_loop": map[string]any{
				"enabled":          true,
				"proposers":        []string{rsiDefaultProposer},
				"topology_enabled": true,
			},
			"constraints":      constraints,
			"runtime_bindings": bindings,
		},
	}

	raw, err := yaml.Marshal(doc)
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(h.opts.Workdir, "intent-*.yaml")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	if _, err := tmp.Write(raw); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return err
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	return os.Rename(tmpName, h.intentPath())
}

func (h *RSIHandler) readIntentYAML() (RSIIntentDTO, bool) {
	raw, err := os.ReadFile(h.intentPath())
	if err != nil {
		return h.defaultIntent(), false
	}
	var doc map[string]any
	if err := yaml.Unmarshal(raw, &doc); err != nil {
		return h.defaultIntent(), false
	}
	out := h.defaultIntent()
	if meta, ok := doc["metadata"].(map[string]any); ok {
		if name, ok := meta["name"].(string); ok && strings.TrimSpace(name) != "" {
			out.Name = name
		}
	}
	spec, _ := doc["spec"].(map[string]any)
	if spec == nil {
		spec = doc
	}
	if p, ok := spec["profile"].(string); ok && rsiAllowedPresets[p] {
		out.Preset = p
	}
	if auto, ok := spec["autonomy"].(map[string]any); ok {
		if mode, ok := auto["mode"].(string); ok && rsiAllowedAutonomy[mode] {
			out.AutonomyMode = mode
		}
	}
	if cons, ok := spec["constraints"].(map[string]any); ok {
		if q, ok := cons["quality"].(map[string]any); ok {
			if v, ok := asFloatPtr(q["min_quality"]); ok {
				out.MinQuality = v
			}
		}
		if c, ok := cons["cost"].(map[string]any); ok {
			if v, ok := asFloatPtr(c["max_cost_per_1k"]); ok {
				out.MaxCostPer1K = v
			} else if v, ok := asFloatPtr(c["max_cost"]); ok {
				scaled := *v * 1000.0
				out.MaxCostPer1K = &scaled
			}
		}
		if l, ok := cons["latency"].(map[string]any); ok {
			if v, ok := asFloatPtr(l["max_p95_ms"]); ok {
				out.MaxP95Ms = v
			}
		}
		if rel, ok := cons["reliability"].(map[string]any); ok {
			if v, ok := asFloatPtr(rel["max_error_rate"]); ok {
				out.MaxErrorRate = v
			}
		}
	}
	if rb, ok := spec["runtime_bindings"].(map[string]any); ok {
		if b, ok := rb["decision_backend"].(string); ok && rsiAllowedDecisionBackends[b] {
			out.DecisionBackend = b
		}
		if m, ok := rb["decision_model"].(string); ok {
			out.DecisionModel = m
		}
		if u, ok := rb["decision_url"].(string); ok && u != "" {
			out.DecisionURL = u
		} else if u, ok := rb["d3_local_url"].(string); ok && u != "" {
			out.DecisionURL = u
		}
		if v, ok := asFloatPtr(rb["explore_rate"]); ok {
			out.ExploreRate = *v
		}
		if lc, ok := rb["live_canary"].(bool); ok {
			out.LiveCanary = lc
		}
	}
	return out, true
}

func (h *RSIHandler) readActiveVersion() *RSIActiveVersion {
	raw, err := os.ReadFile(filepath.Join(h.opts.Workdir, "versions.json"))
	if err != nil {
		return nil
	}
	var store struct {
		Active   string                    `json:"active"`
		Versions map[string]map[string]any `json:"versions"`
	}
	if err := json.Unmarshal(raw, &store); err != nil || store.Active == "" {
		return nil
	}
	payload, ok := store.Versions[store.Active]
	if !ok || payload == nil {
		return nil
	}
	ver := &RSIActiveVersion{
		ID:           stringVal(payload["id"]),
		ParentID:     stringVal(payload["parent_id"]),
		CandidateID:  stringVal(payload["candidate_id"]),
		ConfigDigest: stringVal(payload["config_digest"]),
	}
	if ver.ID == "" {
		ver.ID = store.Active
	}
	if tr, ok := payload["traffic"].(map[string]any); ok {
		ver.TrafficMode = stringVal(tr["mode"])
	}
	if doc, ok := payload["document"].(map[string]any); ok {
		if recs, ok := doc["recipes"].([]any); ok && len(recs) > 0 {
			if r0, ok := recs[0].(map[string]any); ok {
				if decs, ok := r0["decisions"].([]any); ok {
					ver.Decisions = len(decs)
				}
			}
		}
	}
	return ver
}

func (h *RSIHandler) readLedger() []RSILedgerEntry {
	ledgerPath := filepath.Join(h.opts.Workdir, "ledger.jsonl")
	f, err := os.Open(ledgerPath)
	if err != nil {
		return []RSILedgerEntry{}
	}
	defer func() { _ = f.Close() }()

	var all []RSILedgerEntry
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 64*1024), 4*1024*1024)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		var obj map[string]any
		if json.Unmarshal([]byte(line), &obj) != nil {
			continue
		}
		entry := RSILedgerEntry{
			Timestamp: stringVal(obj["ts"]),
			Kind:      stringVal(obj["event"]),
		}
		if entry.Kind == "" {
			entry.Kind = stringVal(obj["kind"])
		}
		if entry.Timestamp == "" {
			entry.Timestamp = stringVal(obj["timestamp"])
		}
		if p, ok := obj["payload"].(map[string]any); ok {
			entry.Payload = p
		} else {
			entry.Payload = obj
		}
		all = append(all, entry)
	}
	if len(all) > rsiMaxLedgerEntries {
		all = all[len(all)-rsiMaxLedgerEntries:]
	}
	// Reverse so newest events appear first.
	for i, j := 0, len(all)-1; i < j; i, j = i+1, j-1 {
		all[i], all[j] = all[j], all[i]
	}
	if all == nil {
		return []RSILedgerEntry{}
	}
	return all
}

func (h *RSIHandler) buildStatus() RSIStatusResponse {
	intent, configured := h.readIntentYAML()
	h.mu.Lock()
	loop := h.loopState
	h.mu.Unlock()
	return RSIStatusResponse{
		Workdir:       h.opts.Workdir,
		IntentPath:    h.intentPath(),
		Configured:    configured,
		Readonly:      h.opts.Readonly,
		Intent:        intent,
		ActiveVersion: h.readActiveVersion(),
		Loop:          loop,
		Ledger:        h.readLedger(),
		Presets:       rsiBuiltinPresets,
	}
}

func asFloatPtr(v any) (*float64, bool) {
	switch x := v.(type) {
	case float64:
		val := x
		return &val, true
	case int:
		val := float64(x)
		return &val, true
	case int64:
		val := float64(x)
		return &val, true
	default:
		return nil, false
	}
}

func stringVal(v any) string {
	s, _ := v.(string)
	return s
}

func trimTail(s string, maxBytes int) string {
	if len(s) <= maxBytes {
		return strings.TrimSpace(s)
	}
	return strings.TrimSpace(s[len(s)-maxBytes:])
}

func writeRSIError(w http.ResponseWriter, code int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(map[string]string{"error": msg})
}

type cappedBuffer struct {
	mu    sync.Mutex
	buf   bytes.Buffer
	limit int
}

func (c *cappedBuffer) Write(p []byte) (int, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	n, err := c.buf.Write(p)
	if c.limit > 0 && c.buf.Len() > c.limit {
		excess := c.buf.Len() - c.limit
		c.buf.Next(excess)
	}
	return n, err
}

func (c *cappedBuffer) String() string {
	c.mu.Lock()
	defer c.mu.Unlock()
	return strings.TrimSpace(c.buf.String())
}
