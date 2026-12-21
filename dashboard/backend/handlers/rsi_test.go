package handlers

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestRSIHandler_StatusSaveAndRun(t *testing.T) {
	workdir := t.TempDir()
	cfgPath := filepath.Join(workdir, "config.yaml")
	var recordedArgs []string

	h := NewRSIHandler(RSIOptions{
		Workdir:      filepath.Join(workdir, "rsi"),
		ConfigPath:   cfgPath,
		RouterAPIURL: "http://127.0.0.1:8080",
		RoutingURL:   "http://127.0.0.1:8899",
		PythonBin:    "python3",
		CommandRunner: func(_ context.Context, _ string, args []string, _ []string) ([]byte, error) {
			recordedArgs = append([]string(nil), args...)
			return []byte(`{"status":"promoted","version":"v1"}`), nil
		},
	})
	defer func() { _ = h.Close() }()

	// 1. Initial status reports unconfigured default intent.
	rec := httptest.NewRecorder()
	h.StatusHandler(rec, httptest.NewRequest(http.MethodGet, "/api/rsi/status", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("GET status: got %d", rec.Code)
	}
	var st RSIStatusResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &st); err != nil {
		t.Fatalf("decode status: %v", err)
	}
	if st.Configured {
		t.Fatalf("expected configured=false before saving intent")
	}
	if st.Intent.Preset != "balanced" || len(st.Presets) != 4 {
		t.Fatalf("unexpected default intent/presets: %+v", st)
	}

	// 2. Save intent with hard caps and router_llm decision backend.
	minQ := 0.80
	maxCost := 3.5
	maxLat := 1200.0
	payload, _ := json.Marshal(RSIIntentDTO{
		Name:            "prod-router",
		Preset:          "latency_first",
		AutonomyMode:    "canary",
		MinQuality:      &minQ,
		MaxCostPer1K:    &maxCost,
		MaxP95Ms:        &maxLat,
		DecisionBackend: "router_llm",
		DecisionModel:   "qwen-2.5-72b",
		ExploreRate:     0.2,
		LiveCanary:      true,
	})
	rec = httptest.NewRecorder()
	h.SaveIntentHandler(rec, httptest.NewRequest(http.MethodPut, "/api/rsi/intent", bytes.NewReader(payload)))
	if rec.Code != http.StatusOK {
		t.Fatalf("PUT intent: got %d body=%s", rec.Code, rec.Body.String())
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &st); err != nil {
		t.Fatalf("decode saved status: %v", err)
	}
	if !st.Configured || st.Intent.Preset != "latency_first" || st.Intent.DecisionBackend != "router_llm" || st.Intent.DecisionModel != "qwen-2.5-72b" {
		t.Fatalf("saved intent mismatch: %+v", st.Intent)
	}
	if st.Intent.MinQuality == nil || *st.Intent.MinQuality != 0.80 || st.Intent.MaxP95Ms == nil || *st.Intent.MaxP95Ms != 1200.0 {
		t.Fatalf("saved constraints mismatch: %+v", st.Intent)
	}

	// 3. Seed ledger.jsonl and verify newest-first parsing.
	ledgerPath := filepath.Join(h.opts.Workdir, "ledger.jsonl")
	ledgerContent := "{\"ts\":\"2026-12-16T00:00:00Z\",\"event\":\"run.round\",\"payload\":{\"status\":\"evaluated\"}}\n" +
		"{\"ts\":\"2026-12-16T00:05:00Z\",\"event\":\"version.promoted\",\"payload\":{\"version\":\"v1\"}}\n"
	if err := os.WriteFile(ledgerPath, []byte(ledgerContent), 0o644); err != nil {
		t.Fatalf("write ledger: %v", err)
	}

	// 4. Trigger RunOnce and verify CLI invocation + ledger response.
	rec = httptest.NewRecorder()
	h.RunOnceHandler(rec, httptest.NewRequest(http.MethodPost, "/api/rsi/run", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("POST run: got %d body=%s", rec.Code, rec.Body.String())
	}
	joinedArgs := strings.Join(recordedArgs, " ")
	if !strings.Contains(joinedArgs, "recipe_lab.rsi.cli autotune --intent") {
		t.Fatalf("unexpected CLI args: %q", joinedArgs)
	}
	var runResp struct {
		Status string            `json:"status"`
		State  RSIStatusResponse `json:"state"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &runResp); err != nil {
		t.Fatalf("decode run response: %v", err)
	}
	if runResp.Status != "ok" || len(runResp.State.Ledger) != 2 || runResp.State.Ledger[0].Kind != "version.promoted" {
		t.Fatalf("unexpected run response ledger: %+v", runResp.State.Ledger)
	}

	// 5. Trigger Rollback.
	rec = httptest.NewRecorder()
	h.RollbackHandler(rec, httptest.NewRequest(http.MethodPost, "/api/rsi/rollback", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("POST rollback: got %d body=%s", rec.Code, rec.Body.String())
	}
	if !strings.Contains(strings.Join(recordedArgs, " "), "recipe_lab.rsi.cli rollback --intent") {
		t.Fatalf("unexpected rollback args: %v", recordedArgs)
	}
}

func TestRSIHandler_ValidationAndReadonly(t *testing.T) {
	h := NewRSIHandler(RSIOptions{Workdir: t.TempDir(), Readonly: true})
	rec := httptest.NewRecorder()
	h.SaveIntentHandler(rec, httptest.NewRequest(http.MethodPut, "/api/rsi/intent", strings.NewReader(`{"preset":"balanced"}`)))
	if rec.Code != http.StatusForbidden {
		t.Fatalf("expected 403 in readonly mode, got %d", rec.Code)
	}

	h2 := NewRSIHandler(RSIOptions{Workdir: t.TempDir()})
	rec = httptest.NewRecorder()
	h2.SaveIntentHandler(rec, httptest.NewRequest(http.MethodPut, "/api/rsi/intent", strings.NewReader(`{"preset":"invalid_preset"}`)))
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 on invalid preset, got %d", rec.Code)
	}
}

func TestRSIHandler_LiveCanaryOffKeepsGraduation(t *testing.T) {
	h := NewRSIHandler(RSIOptions{Workdir: t.TempDir()})
	payload, _ := json.Marshal(RSIIntentDTO{Preset: "balanced", AutonomyMode: "auto", LiveCanary: false})
	rec := httptest.NewRecorder()
	h.SaveIntentHandler(rec, httptest.NewRequest(http.MethodPut, "/api/rsi/intent", bytes.NewReader(payload)))
	if rec.Code != http.StatusOK {
		t.Fatalf("PUT intent: got %d body=%s", rec.Code, rec.Body.String())
	}
	raw, err := os.ReadFile(h.intentPath())
	if err != nil {
		t.Fatalf("read intent: %v", err)
	}
	// the control plane's defaults (three shadow days, three canary successes)
	// stay in force when the intent names no graduation of its own
	if strings.Contains(string(raw), "require_shadow_days") || strings.Contains(string(raw), "require_canary_successes") {
		t.Fatalf("intent overrides graduation:\n%s", raw)
	}
}
