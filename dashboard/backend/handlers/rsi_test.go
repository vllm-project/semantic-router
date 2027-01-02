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
	"sync"
	"syscall"
	"testing"
	"time"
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
	intentBytes, err := os.ReadFile(filepath.Join(h.opts.Workdir, "intent.yaml"))
	if err != nil {
		t.Fatalf("read intent.yaml: %v", err)
	}
	if !strings.Contains(string(intentBytes), "actuator: management") {
		t.Fatalf("expected intent.yaml with RouterAPIURL to bind actuator: management, got:\n%s", string(intentBytes))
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

func TestRSIHandler_CanaryTimeoutGraceful(t *testing.T) {
	workdir := t.TempDir()
	started := make(chan struct{})
	release := make(chan struct{})
	var deadlineDelta time.Duration
	var mu sync.Mutex
	var reqCtxCanceledBeforeRunFinished bool

	h := NewRSIHandler(RSIOptions{
		Workdir:   filepath.Join(workdir, "rsi"),
		PythonBin: "python3",
		CommandRunner: func(ctx context.Context, _ string, _ []string, _ []string) ([]byte, error) {
			dl, ok := ctx.Deadline()
			if ok {
				mu.Lock()
				deadlineDelta = time.Until(dl)
				mu.Unlock()
			}
			close(started)
			<-release
			reqCtxCanceledBeforeRunFinished = ctx.Err() != nil
			return []byte(`{"status":"ok"}`), nil
		},
	})
	defer func() { _ = h.Close() }()

	// Save intent with live_canary=true and autonomy_mode=canary.
	payload, _ := json.Marshal(RSIIntentDTO{
		Name:         "canary-test",
		Preset:       "balanced",
		AutonomyMode: "canary",
		LiveCanary:   true,
	})
	rec := httptest.NewRecorder()
	h.SaveIntentHandler(rec, httptest.NewRequest(http.MethodPut, "/api/rsi/intent", bytes.NewReader(payload)))
	if rec.Code != http.StatusOK {
		t.Fatalf("PUT intent: got %d body=%s", rec.Code, rec.Body.String())
	}

	// Start first RunOnce with a cancelable HTTP request context; disconnecting the
	// HTTP client must NOT cancel the background canary context.
	reqCtx, reqCancel := context.WithCancel(context.Background())
	req := httptest.NewRequest(http.MethodPost, "/api/rsi/run", nil).WithContext(reqCtx)
	done1 := make(chan *httptest.ResponseRecorder, 1)
	go func() {
		r := httptest.NewRecorder()
		h.RunOnceHandler(r, req)
		done1 <- r
	}()

	<-started
	reqCancel() // simulate client/proxy disconnect

	// Concurrent RunOnce must return 409 Conflict.
	rec2 := httptest.NewRecorder()
	h.RunOnceHandler(rec2, httptest.NewRequest(http.MethodPost, "/api/rsi/run", nil))
	if rec2.Code != http.StatusConflict {
		t.Fatalf("concurrent RunOnce got %d, want 409 Conflict", rec2.Code)
	}

	close(release)
	r1 := <-done1
	if r1.Code != http.StatusOK {
		t.Fatalf("RunOnce after client disconnect got %d body=%s", r1.Code, r1.Body.String())
	}
	if reqCtxCanceledBeforeRunFinished {
		t.Fatalf("CommandRunner ctx was canceled when HTTP request context was canceled")
	}
	mu.Lock()
	gotDelta := deadlineDelta
	mu.Unlock()
	if gotDelta <= 2*time.Minute {
		t.Fatalf("canary RunOnce deadline delta = %v, want > 2m (35m)", gotDelta)
	}

	// Verify real subprocess cancellation delivers SIGTERM before SIGKILL when CommandRunner is nil.
	sigDir := t.TempDir()
	sigFile := filepath.Join(sigDir, "sig.txt")
	script := filepath.Join(sigDir, "trap.sh")
	scriptBody := "#!/bin/sh\ntrap 'echo SIGTERM > " + sigFile + "; exit 0' TERM\nwhile true; do sleep 0.05; done\n"
	if err := os.WriteFile(script, []byte(scriptBody), 0o755); err != nil {
		t.Fatalf("write trap script: %v", err)
	}
	hSub := NewRSIHandler(RSIOptions{
		Workdir:   filepath.Join(sigDir, "rsi"),
		PythonBin: script,
	})
	defer func() { _ = hSub.Close() }()
	// Seed intent for hSub.
	recPut := httptest.NewRecorder()
	hSub.SaveIntentHandler(recPut, httptest.NewRequest(http.MethodPut, "/api/rsi/intent", bytes.NewReader(payload)))
	if recPut.Code != http.StatusOK {
		t.Fatalf("PUT intent hSub: got %d", recPut.Code)
	}

	// Trigger RunOnce in background and interrupt via StopLoopHandler.
	runDone := make(chan *httptest.ResponseRecorder, 1)
	go func() {
		r := httptest.NewRecorder()
		hSub.RunOnceHandler(r, httptest.NewRequest(http.MethodPost, "/api/rsi/run", nil))
		runDone <- r
	}()
	// Wait until hSub.loopState.Running becomes true, then give shell a moment to install trap.
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		hSub.mu.Lock()
		running := hSub.loopState.Running
		hSub.mu.Unlock()
		if running {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	time.Sleep(150 * time.Millisecond)

	recStop := httptest.NewRecorder()
	hSub.StopLoopHandler(recStop, httptest.NewRequest(http.MethodPost, "/api/rsi/loop/stop", nil))
	if recStop.Code != http.StatusOK {
		t.Fatalf("StopLoopHandler got %d body=%s", recStop.Code, recStop.Body.String())
	}
	<-runDone

	gotSig, err := os.ReadFile(sigFile)
	if err != nil {
		t.Fatalf("expected trap script to record SIGTERM before exit, read err: %v (signal=%v)", err, syscall.SIGTERM)
	}
	if !strings.Contains(string(gotSig), "SIGTERM") {
		t.Fatalf("expected SIGTERM in %q", string(gotSig))
	}

	// Verify StartLoopHandler + StopLoopHandler also delivers SIGTERM and keeps Running true until exit.
	loopSigFile := filepath.Join(sigDir, "loop_sig.txt")
	loopScript := filepath.Join(sigDir, "loop_trap.sh")
	loopScriptBody := "#!/bin/sh\ntrap 'sleep 0.1; echo SIGTERM > " + loopSigFile + "; exit 0' TERM\nwhile true; do sleep 0.05; done\n"
	if writeErr := os.WriteFile(loopScript, []byte(loopScriptBody), 0o755); writeErr != nil {
		t.Fatalf("write loop trap script: %v", writeErr)
	}
	hLoop := NewRSIHandler(RSIOptions{
		Workdir:   filepath.Join(sigDir, "rsi-loop"),
		PythonBin: loopScript,
	})
	defer func() { _ = hLoop.Close() }()
	recPutLoop := httptest.NewRecorder()
	hLoop.SaveIntentHandler(recPutLoop, httptest.NewRequest(http.MethodPut, "/api/rsi/intent", bytes.NewReader(payload)))
	if recPutLoop.Code != http.StatusOK {
		t.Fatalf("PUT intent hLoop: got %d", recPutLoop.Code)
	}
	recStart := httptest.NewRecorder()
	hLoop.StartLoopHandler(recStart, httptest.NewRequest(http.MethodPost, "/api/rsi/loop/start", nil))
	if recStart.Code != http.StatusOK {
		t.Fatalf("StartLoopHandler got %d body=%s", recStart.Code, recStart.Body.String())
	}
	time.Sleep(150 * time.Millisecond)

	recLoopStop := httptest.NewRecorder()
	hLoop.StopLoopHandler(recLoopStop, httptest.NewRequest(http.MethodPost, "/api/rsi/loop/stop", nil))
	if recLoopStop.Code != http.StatusOK {
		t.Fatalf("StopLoopHandler loop got %d body=%s", recLoopStop.Code, recLoopStop.Body.String())
	}
	gotLoopSig, err := os.ReadFile(loopSigFile)
	if err != nil || !strings.Contains(string(gotLoopSig), "SIGTERM") {
		t.Fatalf("expected loop trap script to finish SIGTERM handler before StopLoopHandler returned, got %q err=%v", string(gotLoopSig), err)
	}
	hLoop.mu.Lock()
	stillRunning := hLoop.loopState.Running
	hLoop.mu.Unlock()
	if stillRunning {
		t.Fatal("expected loopState.Running to be false after StopLoopHandler returned")
	}
}

func TestRSIHandler_RollbackStopsRunningCanaryAndSanitizesErrors(t *testing.T) {
	// 1. Missing intent error must not leak host Workdir path.
	secretDir := filepath.Join(t.TempDir(), "host-secret-workdir")
	hMissing := NewRSIHandler(RSIOptions{Workdir: secretDir})
	recMissing := httptest.NewRecorder()
	hMissing.RunOnceHandler(recMissing, httptest.NewRequest(http.MethodPost, "/api/rsi/run", nil))
	if recMissing.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 when intent missing, got %d", recMissing.Code)
	}
	if strings.Contains(recMissing.Body.String(), "host-secret-workdir") {
		t.Fatalf("HTTP 400 leaked host workdir path: %s", recMissing.Body.String())
	}

	// 2. CLI failure must not leak Python traceback or host paths in HTTP 500 body.
	hFail := NewRSIHandler(RSIOptions{
		Workdir: filepath.Join(t.TempDir(), "rsi-fail"),
		CommandRunner: func(_ context.Context, _ string, _ []string, _ []string) ([]byte, error) {
			return []byte("Traceback (most recent call last):\n  File \"/secret/host/path.py\", line 1\nRuntimeError: boom"), os.ErrPermission
		},
	})
	recSave := httptest.NewRecorder()
	hFail.SaveIntentHandler(recSave, httptest.NewRequest(http.MethodPut, "/api/rsi/intent", strings.NewReader(`{"preset":"balanced"}`)))
	if recSave.Code != http.StatusOK {
		t.Fatalf("save intent: %d", recSave.Code)
	}
	recRunErr := httptest.NewRecorder()
	hFail.RunOnceHandler(recRunErr, httptest.NewRequest(http.MethodPost, "/api/rsi/run", nil))
	if recRunErr.Code != http.StatusInternalServerError {
		t.Fatalf("expected 500 on CLI failure, got %d", recRunErr.Code)
	}
	if strings.Contains(recRunErr.Body.String(), "Traceback") || strings.Contains(recRunErr.Body.String(), "/secret/host/path.py") {
		t.Fatalf("HTTP 500 leaked traceback/path: %s", recRunErr.Body.String())
	}
	recRbErr := httptest.NewRecorder()
	hFail.RollbackHandler(recRbErr, httptest.NewRequest(http.MethodPost, "/api/rsi/rollback", nil))
	if recRbErr.Code != http.StatusInternalServerError {
		t.Fatalf("expected 500 on rollback failure, got %d", recRbErr.Code)
	}
	if strings.Contains(recRbErr.Body.String(), "Traceback") || strings.Contains(recRbErr.Body.String(), "/secret/host/path.py") {
		t.Fatalf("Rollback HTTP 500 leaked traceback/path: %s", recRbErr.Body.String())
	}

	// 3. RollbackHandler must stop an in-flight RunOnce before invoking rollback.
	var mu sync.Mutex
	var events []string
	runStarted := make(chan struct{})
	hRace := NewRSIHandler(RSIOptions{
		Workdir: filepath.Join(t.TempDir(), "rsi-race"),
		CommandRunner: func(ctx context.Context, _ string, args []string, _ []string) ([]byte, error) {
			joined := strings.Join(args, " ")
			if strings.Contains(joined, "autotune") {
				close(runStarted)
				<-ctx.Done()
				mu.Lock()
				events = append(events, "run_restored")
				mu.Unlock()
				return []byte("interrupted"), ctx.Err()
			}
			mu.Lock()
			events = append(events, "rollback_executed")
			mu.Unlock()
			return []byte(`{"status":"ok"}`), nil
		},
	})
	defer func() { _ = hRace.Close() }()

	recPut := httptest.NewRecorder()
	hRace.SaveIntentHandler(recPut, httptest.NewRequest(http.MethodPut, "/api/rsi/intent", strings.NewReader(`{"preset":"balanced","autonomy_mode":"canary","live_canary":true}`)))
	if recPut.Code != http.StatusOK {
		t.Fatalf("save intent hRace: %d", recPut.Code)
	}
	runFinished := make(chan struct{})
	go func() {
		defer close(runFinished)
		hRace.RunOnceHandler(httptest.NewRecorder(), httptest.NewRequest(http.MethodPost, "/api/rsi/run", nil))
	}()
	<-runStarted

	recRollback := httptest.NewRecorder()
	hRace.RollbackHandler(recRollback, httptest.NewRequest(http.MethodPost, "/api/rsi/rollback", nil))
	if recRollback.Code != http.StatusOK {
		t.Fatalf("RollbackHandler got %d body=%s", recRollback.Code, recRollback.Body.String())
	}
	<-runFinished

	mu.Lock()
	gotEvents := append([]string(nil), events...)
	mu.Unlock()
	if len(gotEvents) != 2 || gotEvents[0] != "run_restored" || gotEvents[1] != "rollback_executed" {
		t.Fatalf("expected RunOnce to stop & restore before rollback executed, got %v", gotEvents)
	}
}

func TestRSIHandler_StopDoesNotCancelRollback(t *testing.T) {
	started := make(chan struct{})
	release := make(chan struct{})
	var ctxErrDuringRollback error

	h := NewRSIHandler(RSIOptions{
		Workdir: filepath.Join(t.TempDir(), "rsi-stop-rb"),
		CommandRunner: func(ctx context.Context, _ string, _ []string, _ []string) ([]byte, error) {
			close(started)
			<-release
			ctxErrDuringRollback = ctx.Err()
			return []byte(`{"status":"ok","active":"v0"}`), nil
		},
	})
	defer func() { _ = h.Close() }()

	recPut := httptest.NewRecorder()
	h.SaveIntentHandler(recPut, httptest.NewRequest(http.MethodPut, "/api/rsi/intent", strings.NewReader(`{"preset":"balanced"}`)))
	if recPut.Code != http.StatusOK {
		t.Fatalf("save intent: got %d", recPut.Code)
	}

	rbDone := make(chan *httptest.ResponseRecorder, 1)
	go func() {
		rec := httptest.NewRecorder()
		h.RollbackHandler(rec, httptest.NewRequest(http.MethodPost, "/api/rsi/rollback", nil))
		rbDone <- rec
	}()
	<-started

	// StopLoopHandler must return 409 Conflict and leave the rollback untouched.
	recStop := httptest.NewRecorder()
	h.StopLoopHandler(recStop, httptest.NewRequest(http.MethodPost, "/api/rsi/loop/stop", nil))
	if recStop.Code != http.StatusConflict {
		t.Fatalf("StopLoopHandler during rollback got %d body=%s, want 409 Conflict", recStop.Code, recStop.Body.String())
	}

	// A concurrent rollback request must also return 409 Conflict.
	recSecondRb := httptest.NewRecorder()
	h.RollbackHandler(recSecondRb, httptest.NewRequest(http.MethodPost, "/api/rsi/rollback", nil))
	if recSecondRb.Code != http.StatusConflict {
		t.Fatalf("concurrent RollbackHandler got %d body=%s, want 409 Conflict", recSecondRb.Code, recSecondRb.Body.String())
	}

	close(release)
	rbRec := <-rbDone
	if rbRec.Code != http.StatusOK {
		t.Fatalf("RollbackHandler after Stop got %d body=%s, want 200 OK", rbRec.Code, rbRec.Body.String())
	}
	if ctxErrDuringRollback != nil {
		t.Fatalf("rollback context was canceled by StopLoopHandler: %v", ctxErrDuringRollback)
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
