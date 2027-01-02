package benchmark

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestReportSaveMarkdownAndHTML(t *testing.T) {
	generatedAt := time.Date(2027, 1, 2, 12, 0, 0, 0, time.UTC)
	report := GenerateReport(
		[]ComparisonResult{
			{
				BenchmarkName:      "BenchmarkClassify",
				Baseline:           BenchmarkMetric{NsPerOp: 100.0, P95LatencyMs: 2.5, ThroughputQPS: 500.0},
				Current:            BenchmarkMetric{NsPerOp: 120.0, P95LatencyMs: 3.0, ThroughputQPS: 450.0},
				NsPerOpChange:      20.0,
				P95LatencyChange:   20.0,
				ThroughputChange:   -10.0,
				RegressionDetected: true,
			},
			{
				BenchmarkName: "BenchmarkCache",
				Baseline:      BenchmarkMetric{NsPerOp: 200.0},
				Current:       BenchmarkMetric{NsPerOp: 180.0},
				NsPerOpChange: -10.0,
			},
			{
				BenchmarkName: "BenchmarkEvaluate",
				Baseline:      BenchmarkMetric{NsPerOp: 50.0},
				Current:       BenchmarkMetric{NsPerOp: 51.0},
				NsPerOpChange: 2.0,
			},
		},
		ReportMetadata{
			GeneratedAt: generatedAt,
			GitCommit:   "deadbeef",
			GitBranch:   "main",
			GoVersion:   "go1.26.12",
		},
	)

	outDir := t.TempDir()
	mdPath := filepath.Join(outDir, "report.md")
	if err := report.SaveMarkdown(mdPath); err != nil {
		t.Fatalf("SaveMarkdown failed: %v", err)
	}
	mdBytes, err := os.ReadFile(mdPath)
	if err != nil {
		t.Fatalf("read markdown report: %v", err)
	}
	md := string(mdBytes)
	for _, want := range []string{
		"**Generated:** 2027-01-02T12:00:00Z",
		"**Git Commit:** deadbeef",
		"- **Total Benchmarks:** 3",
		"- **Regressions:** 1",
		"- **Improvements:** 1",
		"- **No Change:** 1",
		"WARNING: Performance regressions detected!",
		"| BenchmarkClassify | ns/op | 100.0 | 120.0 | +20.00% | ⚠️ REGRESSION |",
		"|  | P95 Latency | 2.50ms | 3.00ms | +20.00% | |",
		"|  | Throughput | 500.00 qps | 450.00 qps | -10.00% | |",
		"| BenchmarkCache | ns/op | 200.0 | 180.0 | -10.00% | 🚀 IMPROVED |",
		"| BenchmarkEvaluate | ns/op | 50.0 | 51.0 | +2.00% | OK |",
	} {
		if !strings.Contains(md, want) {
			t.Errorf("markdown report missing %q\nfull output:\n%s", want, md)
		}
	}

	htmlPath := filepath.Join(outDir, "report.html")
	if err = report.SaveHTML(htmlPath); err != nil {
		t.Fatalf("SaveHTML failed: %v", err)
	}
	htmlBytes, err := os.ReadFile(htmlPath)
	if err != nil {
		t.Fatalf("read html report: %v", err)
	}
	html := string(htmlBytes)
	for _, want := range []string{
		"<strong>Generated:</strong> 2027-01-02T12:00:00Z",
		"<h3>3</h3><p>Total Benchmarks</p>",
		`<td class="regression">REGRESSION</td>`,
		`<td class="improvement">IMPROVED</td>`,
		`<td class="ok">OK</td>`,
	} {
		if !strings.Contains(html, want) {
			t.Errorf("html report missing %q", want)
		}
	}
}
