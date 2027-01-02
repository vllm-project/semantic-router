package lexical

import (
	"fmt"
	"strings"
	"testing"
)

// The scenarios of the binding comparison in the stores performance record:
// thirty single-keyword rules that never match a long prompt (nothing
// short-circuits), so every rule scores the whole text.
func benchmarkRules(b *testing.B, ngram bool, text string) {
	matchers := make([]func(*Text) (Match, bool), 30)
	for i := range matchers {
		rule := Rule{Name: fmt.Sprintf("rule_%02d", i), Operator: "OR", Keywords: []string{fmt.Sprintf("keyword%02d", i)}, Threshold: 0.1}
		if ngram {
			rule.Threshold = 0.4
			m, err := NewNgram(rule, 3)
			if err != nil {
				b.Fatal(err)
			}
			matchers[i] = m.Match
		} else {
			m, err := NewBM25(rule)
			if err != nil {
				b.Fatal(err)
			}
			matchers[i] = m.Match
		}
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		analysis := NewText(text)
		for _, match := range matchers {
			_, _ = match(analysis)
		}
	}
}

var longEnglish = strings.Repeat("Please help me debug this function because the deployment is urgent and the service keeps failing. ", 20)

// distinctProse is a non-repetitive technical prompt with ~180 distinct words
// so benchmarks measure both repeated-phrase and high-cardinality inputs.
const distinctProse = "During yesterday afternoon canary rollout across our primary inference cluster, " +
	"latency percentiles spiked sharply after Envoy refreshed dynamic upstream endpoints. " +
	"Operators inspected Prometheus histograms, Grafana dashboards, distributed Jaeger spans, " +
	"and kernel socket counters before isolating a subtle connection pool exhaustion condition " +
	"triggered whenever streaming clients disconnect mid-generation. " +
	"Meanwhile, background batch workers queued thousands of embedding payloads against regional " +
	"object storage buckets while autoscaler controllers awaited metric stabilization windows. " +
	"Please outline systematic diagnostic commands using kubectl, ss, tcpdump, and pprof profiles " +
	"to confirm whether keepalive timeouts, TLS handshake retries, DNS caching TTLs, or Go garbage " +
	"collection pauses amplify tail jitter under bursty multi-tenant traffic. " +
	"Also recommend safe mitigation parameters such as circuit breakers, hedge budgets, graceful " +
	"drain intervals, priority shedding thresholds, and canary rollback guardrails that preserve " +
	"availability without retraining downstream routing classifiers or modifying client SDK contracts."

const shortEnglish = "What is the time complexity of binary search?"

func BenchmarkBM25ThirtyRulesLongEnglish(b *testing.B)    { benchmarkRules(b, false, longEnglish) }
func BenchmarkNgramThirtyRulesLongEnglish(b *testing.B)   { benchmarkRules(b, true, longEnglish) }
func BenchmarkBM25ThirtyRulesDistinctProse(b *testing.B)  { benchmarkRules(b, false, distinctProse) }
func BenchmarkNgramThirtyRulesDistinctProse(b *testing.B) { benchmarkRules(b, true, distinctProse) }
func BenchmarkNgramThirtyRulesShortEnglish(b *testing.B)  { benchmarkRules(b, true, shortEnglish) }
