package promptcompression

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// Counts measured on each fixture with the mmBERT classifier tokenizer
// (jhu-clsp/mmBERT-base, without special tokens) and tiktoken's cl100k_base.
var tokenCountFixtures = []struct {
	file   string
	mmBERT int
	cl100k int
}{
	{"tool_catalog.json", 612, 588},
	{"handler.go.txt", 514, 371},
	{"english.txt", 244, 242},
	{"chinese.txt", 160, 256},
	{"chinese_with_code.txt", 152, 161},
}

func readTokenCountFixture(t *testing.T, file string) string {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("testdata", "token_count", file))
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}
	return string(data)
}

// An undercount skips compression or overruns the budget, so the estimate may
// fall at most a quarter below the smaller measured count. An overcount only
// compresses sooner, so it may reach twice the larger one.
func TestCountTokensApproxStaysNearTokenizerCounts(t *testing.T) {
	for _, tt := range tokenCountFixtures {
		t.Run(tt.file, func(t *testing.T) {
			lo := min(tt.mmBERT, tt.cl100k) * 3 / 4
			hi := max(tt.mmBERT, tt.cl100k) * 2
			if got := CountTokensApprox(readTokenCountFixture(t, tt.file)); got < lo || got > hi {
				t.Errorf("CountTokensApprox = %d, want %d..%d (mmBERT %d, cl100k_base %d)",
					got, lo, hi, tt.mmBERT, tt.cl100k)
			}
		})
	}
}

func TestCompressAppliesBudgetToJSONAndCode(t *testing.T) {
	const budget = 256
	tests := []struct {
		file     string
		prefix   string
		suffix   string
		measured int // smaller tokenizer count for the fixture alone
	}{
		{"tool_catalog.json", "Choose the tool that answers the question at the end. ", " Which tool reads a file from disk?", 588},
		{"handler.go.txt", "Explain why this handler can time out. ", " What should change?", 371},
	}
	for _, tt := range tests {
		t.Run(tt.file, func(t *testing.T) {
			prompt := tt.prefix + readTokenCountFixture(t, tt.file) + tt.suffix
			result := Compress(prompt, DefaultConfig(budget))
			if result.Ratio >= 1 {
				t.Fatalf("Compress kept the prompt at an estimated %d tokens; the fixture alone measures %d, over the %d-token budget",
					result.OriginalTokens, tt.measured, budget)
			}
			if result.CompressedTokens > budget {
				t.Errorf("CompressedTokens = %d, want at most %d", result.CompressedTokens, budget)
			}
		})
	}
}

func TestCompressAppliesBudgetToChinesePrefixAndCompactJSON(t *testing.T) {
	// The prefix shares a whitespace-delimited field with the JSON, so counting
	// only pure non-CJK fields would treat the entire payload as one word.
	payload := strings.Repeat(`{"id":"req_0001","status":"ok","latency_ms":157},`, 60)
	const budget = 256
	const measuredJSONTokens = 1021 // cl100k_base, without the Chinese prefix
	prompt := "请检查" + payload + "。 请列出请求编号。"

	if got := CountTokensApprox(prompt); got < measuredJSONTokens*3/4 {
		t.Fatalf("mixed prompt estimated at %d tokens; JSON alone measures %d", got, measuredJSONTokens)
	}
	result := Compress(prompt, DefaultConfig(budget))
	if result.Ratio >= 1 {
		t.Fatalf("Compress kept the mixed prompt at an estimated %d tokens, over the %d-token budget",
			result.OriginalTokens, budget)
	}
	if result.CompressedTokens > budget {
		t.Errorf("CompressedTokens = %d, want at most %d", result.CompressedTokens, budget)
	}
}

// The parts of separate texts add up to those of the text they are joined to.
func TestTokenPartsAddUp(t *testing.T) {
	texts := []string{"", "word", "Python函数", "中", "数据", `{"id":7}`, "...", "🙂", "a b c", "ab12,cd", "\xff"}
	for _, first := range texts {
		for _, second := range texts {
			for _, separator := range []string{" ", "\n", "\t\r\n", "\u3000"} {
				joined := first + separator + second + separator + second
				parts := CountTokenParts(first).Add(CountTokenParts(second), 2)
				if got, want := parts.Tokens(), CountTokensApprox(joined); got != want {
					t.Errorf("parts of %q count %d tokens, want %d", joined, got, want)
				}
			}
		}
	}
	if parts := CountTokenParts("word"); parts.Add(CountTokenParts("中"), 0) != parts {
		t.Error("no copies changed the parts")
	}
}
