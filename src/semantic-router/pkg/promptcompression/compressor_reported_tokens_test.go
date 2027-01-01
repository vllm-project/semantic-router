package promptcompression

import (
	"strings"
	"testing"
)

// repeatSentence joins count copies of sentence with single spaces, the shape
// the reported budget bug was measured on.
func repeatSentence(sentence string, count int) string {
	return strings.TrimSpace(strings.Repeat(sentence+" ", count))
}

// repeatCycle joins count copies of a sentence cycle with single spaces.
func repeatCycle(cycle []string, count int) string {
	var b strings.Builder
	for i := 0; i < count; i++ {
		for _, sentence := range cycle {
			if b.Len() > 0 {
				b.WriteByte(' ')
			}
			b.WriteString(sentence)
		}
	}
	return b.String()
}

var variedThreeWordCycle = []string{
	"Check invoice totals.",
	"Review outstanding invoices.",
	"Match payment dates.",
	"Flag overdue accounts.",
	"Update account records.",
}

// The table in issue #8991: every row reported fewer tokens than a fresh
// CountTokensApprox of the text Compress returned, because the reported total
// summed per-sentence estimates that each round down while the count of the
// joined text truncates once. The reported figure has to be the count of the
// output, and it has to stay inside the budget it was chosen for.
func TestCompressReportsTheCountOfTheOutputItReturns(t *testing.T) {
	tests := []struct {
		name       string
		text       string
		budget     int
		original   int // estimate of the input, from the issue's table
		wantWithin bool
	}{
		{"16 three-word sentences", repeatSentence("Check invoice totals.", 16), 64, 62, true},
		{"17 three-word sentences", repeatSentence("Check invoice totals.", 17), 64, 66, true},
		{"40 three-word sentences", repeatSentence("Check invoice totals.", 40), 64, 156, true},
		{"40 varied three-word sentences", repeatCycle(variedThreeWordCycle, 8), 64, 156, true},
		{"60 three-word sentences", repeatSentence("Check invoice totals.", 60), 128, 234, true},
		{"20 ten-word sentences", repeatSentence("Check all of the invoice lines then compare their totals.", 20), 64, 260, true},
		{"80 one-word sentences", repeatSentence("Review.", 80), 64, 104, true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := Compress(tt.text, DefaultConfig(tt.budget))

			if result.OriginalTokens != tt.original {
				t.Errorf("OriginalTokens = %d, want %d", result.OriginalTokens, tt.original)
			}
			if got := CountTokensApprox(result.Compressed); got != result.CompressedTokens {
				t.Errorf("CompressedTokens = %d, but the returned text counts %d",
					result.CompressedTokens, got)
			}
			if tt.wantWithin && result.CompressedTokens > tt.budget {
				t.Errorf("CompressedTokens = %d, want at most the %d-token budget",
					result.CompressedTokens, tt.budget)
			}
			if result.OriginalTokens > 0 {
				want := float64(result.CompressedTokens) / float64(result.OriginalTokens)
				if result.Ratio != want {
					t.Errorf("Ratio = %v, want %v", result.Ratio, want)
				}
			}
		})
	}
}

// The worst row of that table: 21 short sentences were reported as 63 tokens
// while the text they joined counts 81, so the budget of 64 was overrun by the
// router's own estimate.
func TestCompressKeepsShortSentenceOutputInsideTheBudget(t *testing.T) {
	const budget = 64
	text := repeatSentence("Check invoice totals.", 40)

	result := Compress(text, DefaultConfig(budget))

	if result.CompressedTokens > budget {
		t.Fatalf("CompressedTokens = %d for a %d-token budget, compressed %q",
			result.CompressedTokens, budget, result.Compressed)
	}
	if got := CountTokensApprox(result.Compressed); got > budget {
		t.Fatalf("the returned text counts %d tokens for a %d-token budget", got, budget)
	}
	if result.CompressedTokens != CountTokensApprox(result.Compressed) {
		t.Fatalf("CompressedTokens = %d, but the returned text counts %d",
			result.CompressedTokens, CountTokensApprox(result.Compressed))
	}
}
