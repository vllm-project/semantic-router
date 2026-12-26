package handlers

import (
	"bytes"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// A live loop that the default SIGTERM disposition kills (Python without a
// handler) must not report the stop as a loop failure.
func TestRSIHandler_StopLoopDoesNotRecordTerminationAsError(t *testing.T) {
	dir := t.TempDir()
	script := filepath.Join(dir, "loop.sh")
	// exec so the process that receives SIGTERM has the default disposition.
	if err := os.WriteFile(script, []byte("#!/bin/sh\nexec sleep 60\n"), 0o755); err != nil {
		t.Fatalf("write loop script: %v", err)
	}
	h := NewRSIHandler(RSIOptions{Workdir: filepath.Join(dir, "rsi"), PythonBin: script})
	defer func() { _ = h.Close() }()

	put := httptest.NewRecorder()
	h.SaveIntentHandler(put, httptest.NewRequest(http.MethodPut, "/api/rsi/intent", bytes.NewReader([]byte(`{"preset":"balanced"}`))))
	if put.Code != http.StatusOK {
		t.Fatalf("PUT intent: got %d body=%s", put.Code, put.Body.String())
	}
	start := httptest.NewRecorder()
	h.StartLoopHandler(start, httptest.NewRequest(http.MethodPost, "/api/rsi/loop/start", nil))
	if start.Code != http.StatusOK {
		t.Fatalf("StartLoopHandler: got %d body=%s", start.Code, start.Body.String())
	}
	time.Sleep(100 * time.Millisecond)

	stop := httptest.NewRecorder()
	h.StopLoopHandler(stop, httptest.NewRequest(http.MethodPost, "/api/rsi/loop/stop", nil))
	if stop.Code != http.StatusOK {
		t.Fatalf("StopLoopHandler: got %d body=%s", stop.Code, stop.Body.String())
	}

	status := h.buildStatus()
	if status.Loop.Running {
		t.Fatal("loop still running after stop")
	}
	if status.Loop.LastError != "" {
		t.Fatalf("loop.last_error = %q after a requested stop, want empty", status.Loop.LastError)
	}
}
