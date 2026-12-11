package benchmark

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestInventoryRejectsMissingAndUnregisteredMeasurements(t *testing.T) {
	path := filepath.Join(t.TempDir(), "inventory.json")
	if err := os.WriteFile(path, []byte(`{"version":1,"benchmarks":["BenchmarkA","BenchmarkB"]}`), 0o600); err != nil {
		t.Fatal(err)
	}
	complete := &Baseline{Benchmarks: map[string]BenchmarkMetric{"BenchmarkA": {}, "BenchmarkB": {}}}
	missing := &Baseline{Benchmarks: map[string]BenchmarkMetric{"BenchmarkA": {}}}
	extra := &Baseline{Benchmarks: map[string]BenchmarkMetric{"BenchmarkA": {}, "BenchmarkB": {}, "BenchmarkUnknown": {}}}
	for _, tc := range []struct {
		name              string
		current, baseline *Baseline
		wantError         string
	}{
		{"complete", complete, complete, ""},
		{"current omission", missing, complete, "current missing"},
		{"both omit same case", missing, missing, "missing required"},
		{"missing baseline", complete, missing, "baseline missing"},
		{"unreviewed workload", extra, complete, "unregistered"},
		{"stale baseline", complete, extra, "unregistered"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := ValidateInventory(path, tc.current, tc.baseline)
			if tc.wantError == "" {
				if err != nil {
					t.Fatal(err)
				}
			} else if err == nil || !strings.Contains(err.Error(), tc.wantError) {
				t.Fatalf("got %v, want %q", err, tc.wantError)
			}
		})
	}
}

func TestInventoryRejectsDuplicateNames(t *testing.T) {
	path := filepath.Join(t.TempDir(), "inventory.json")
	if err := os.WriteFile(path, []byte(`{"version":1,"benchmarks":["BenchmarkA","BenchmarkA"]}`), 0o600); err != nil {
		t.Fatal(err)
	}
	result := &Baseline{Benchmarks: map[string]BenchmarkMetric{"BenchmarkA": {}}}
	if err := ValidateInventory(path, result, result); err == nil || !strings.Contains(err.Error(), "duplicate") {
		t.Fatalf("duplicate inventory accepted: %v", err)
	}
}

func TestBenchmarkProgressCheckpoint(t *testing.T) {
	bash, err := exec.LookPath("bash")
	if err != nil {
		t.Skip("benchmark progress checkpoints require bash")
	}
	out, lookErr := exec.Command(bash, "-c", "command -v python3").CombinedOutput()
	if lookErr != nil || len(bytes.TrimSpace(out)) == 0 {
		t.Skipf("bash cannot run the checkpoint script: %v", lookErr)
	}
	script, err := filepath.Abs(filepath.Join("..", "..", "scripts", "benchmark-progress.sh"))
	if err != nil {
		t.Fatal(err)
	}
	script = filepath.ToSlash(script)
	output := t.TempDir()
	command := exec.Command(bash, script, output, "cache", "--", bash, "-c", "echo BenchmarkProgress-8 1 10 ns/op; sleep 2")
	command.Env = append(os.Environ(), "PERF_RESOURCE_INTERVAL_SECONDS=1")
	raw, err := command.CombinedOutput()
	if err != nil {
		t.Fatalf("progress command: %v\n%s", err, raw)
	}
	progress, err := os.ReadFile(filepath.Join(output, "progress.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	var records []struct {
		Group      string   `json:"group"`
		Phase      string   `json:"phase"`
		Status     *int     `json:"status"`
		Benchmarks []string `json:"benchmarks"`
	}
	for _, line := range bytes.Split(bytes.TrimSpace(progress), []byte("\n")) {
		var record struct {
			Group      string   `json:"group"`
			Phase      string   `json:"phase"`
			Status     *int     `json:"status"`
			Benchmarks []string `json:"benchmarks"`
		}
		if unmarshalErr := json.Unmarshal(line, &record); unmarshalErr != nil {
			t.Fatal(unmarshalErr)
		}
		records = append(records, record)
	}
	if len(records) < 2 || records[0].Phase != "running" || records[0].Status != nil {
		t.Fatalf("missing running heartbeat: %+v", records)
	}
	finished := records[len(records)-1]
	if finished.Group != "cache" || finished.Phase != "finished" || finished.Status == nil || *finished.Status != 0 || len(finished.Benchmarks) == 0 {
		t.Fatalf("checkpoint = %+v", records)
	}
	record := finished
	resources, err := os.ReadFile(filepath.Join(output, "resources.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	samples := bytes.Split(bytes.TrimSpace(resources), []byte("\n"))
	if len(samples) < 2 {
		t.Fatalf("resource sampling was not periodic:\n%s", resources)
	}
	checkpoint, err := os.ReadFile(filepath.Join(output, "groups", "cache.txt"))
	if err != nil || !bytes.Contains(checkpoint, []byte(record.Benchmarks[0])) {
		t.Fatalf("group checkpoint does not retain its result: %v", err)
	}
}

func TestBenchmarkProgressRetainsFailedGroupWithoutPassing(t *testing.T) {
	bash, err := exec.LookPath("bash")
	if err != nil {
		t.Skip("benchmark progress checkpoints require bash")
	}
	script, err := filepath.Abs(filepath.Join("..", "..", "scripts", "benchmark-progress.sh"))
	if err != nil {
		t.Fatal(err)
	}
	output := t.TempDir()
	command := exec.Command(bash, filepath.ToSlash(script), output, "cache", "--", bash, "-c", "echo BenchmarkMissing-8 1 10 ns/op; exit 7")
	command.Env = append(os.Environ(), "PERF_RESOURCE_INTERVAL_SECONDS=3600")
	raw, err := command.CombinedOutput()
	var exitErr *exec.ExitError
	if !errors.As(err, &exitErr) || exitErr.ExitCode() != 7 {
		t.Fatalf("failed group status = %v\n%s", err, raw)
	}
	progress, err := os.ReadFile(filepath.Join(output, "progress.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	lines := bytes.Split(bytes.TrimSpace(progress), []byte("\n"))
	var finished struct {
		Phase  string `json:"phase"`
		Status *int   `json:"status"`
	}
	if unmarshalErr := json.Unmarshal(lines[len(lines)-1], &finished); unmarshalErr != nil {
		t.Fatal(unmarshalErr)
	}
	if finished.Phase != "finished" || finished.Status == nil || *finished.Status != 7 {
		t.Fatalf("failed checkpoint = %+v", finished)
	}
	checkpoint, err := os.ReadFile(filepath.Join(output, "groups", "cache.txt"))
	if err != nil || !bytes.Contains(checkpoint, []byte("BenchmarkMissing")) {
		t.Fatalf("failed group output was not retained: %v", err)
	}
}

func TestParserRejectsRepeatedResult(t *testing.T) {
	line := "BenchmarkA-8 1 10 ns/op 0 B/op 0 allocs/op\n"
	if _, err := ParseBenchOutput(strings.NewReader(line + line)); err == nil {
		t.Fatal("repeated benchmark silently replaced an earlier result")
	}
}

func TestBaselineDirectoryRejectsDuplicateResult(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{"first.json", "second.json"} {
		writeBaselineFile(t, filepath.Join(dir, name), `{"benchmarks":{"BenchmarkA":{"ns_per_op":10}}}`)
	}
	if _, err := LoadBaselineDir(dir); err == nil || !strings.Contains(err.Error(), "duplicate") {
		t.Fatalf("duplicate suite baseline accepted: %v", err)
	}
}
