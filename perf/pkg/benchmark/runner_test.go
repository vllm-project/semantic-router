package benchmark

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/vllm-project/semantic-router/perf/pkg/profiler"
)

func TestRunnerRunBenchmarksProfilesAndHonorsCancellation(t *testing.T) {
	outDir := t.TempDir()
	runner := &Runner{
		config: &Config{
			Profiling: ProfilingConfig{
				EnableCPU:       true,
				EnableMemory:    true,
				EnableGoroutine: true,
				OutputDir:       outDir,
			},
		},
		profiler:  profiler.New(outDir),
		collector: NewMetricsCollector(),
	}

	results, err := runner.RunBenchmarks(context.Background(), []string{"suite-a"})
	if err != nil {
		t.Fatalf("RunBenchmarks failed: %v", err)
	}
	if results.BaselineMetrics == nil || results.FinalMetrics == nil {
		t.Fatalf("expected baseline and final metrics, got %+v", results)
	}

	matches, err := filepath.Glob(filepath.Join(outDir, "cpu-*.prof"))
	if err != nil || len(matches) != 1 {
		t.Fatalf("expected one CPU profile in %s, got %v (err=%v)", outDir, matches, err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := runner.RunBenchmarks(ctx, []string{"suite-b"}); !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled for canceled context, got %v", err)
	}

	blocker := filepath.Join(t.TempDir(), "not-a-dir")
	if err := os.WriteFile(blocker, []byte("x"), 0o600); err != nil {
		t.Fatalf("write blocker file: %v", err)
	}
	badRunner := &Runner{
		config: &Config{
			Profiling: ProfilingConfig{
				EnableCPU: true,
				OutputDir: blocker,
			},
		},
		profiler:  profiler.New(blocker),
		collector: NewMetricsCollector(),
	}
	if _, err := badRunner.RunBenchmarks(context.Background(), nil); err == nil {
		t.Fatal("expected error when CPU profiler output dir is a file")
	}
}
