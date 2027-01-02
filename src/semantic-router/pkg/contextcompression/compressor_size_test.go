package contextcompression

import (
	"encoding/json"
	"fmt"
	"math/rand"
	"runtime"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

// Eight times the input is about eight times the work. The work is measured
// in allocated bytes, which do not depend on the machine: reading the kept
// text or the query again for each chunk allocates sixty-four times as much.
func TestCompressionWorkGrowsWithTheInput(t *testing.T) {
	numbered := func(count int, format string) string {
		var text strings.Builder
		for i := range count {
			fmt.Fprintf(&text, format, i, i*7)
		}
		return text.String()
	}
	const log = "00:%d INFO request took %d ms\n"
	for _, tc := range []struct {
		name   string
		input  func(scale int) (content string, query string)
		target int
	}{
		{"lines", func(scale int) (string, string) { return numbered(400*scale, log), "slow request" }, 1000},
		{"words on one line", func(scale int) (string, string) { return numbered(1500*scale, "word%d value%d "), "slow request" }, 1000},
		{"one line without spaces", func(scale int) (string, string) { return strings.Repeat("QUJDREVG", 1000*scale), "slow request" }, 500},
		{"a long query", func(scale int) (string, string) {
			return numbered(400*scale, log), numbered(200*scale, "step_%d = run(%d)\n")
		}, 100},
		{"a long query and many strings", func(scale int) (string, string) {
			rows := make([]string, 40*scale)
			for i := range rows {
				rows[i] = numbered(2, "row %d has a long note with the value %d ")
			}
			encoded, err := json.Marshal(map[string]any{"rows": rows})
			require.NoError(t, err)
			return string(encoded), numbered(200*scale, "step_%d = run(%d)\n")
		}, 400},
	} {
		t.Run(tc.name, func(t *testing.T) {
			work := func(scale int) float64 {
				content, query := tc.input(scale)
				var before, after runtime.MemStats
				runtime.ReadMemStats(&before)
				result := CompressToolOutput(content, query, 1, tc.target*scale)
				runtime.ReadMemStats(&after)
				require.True(t, result.Applied)
				return float64(after.TotalAlloc - before.TotalAlloc)
			}
			growth := work(8) / work(1)
			t.Logf("growth %.1f", growth)
			require.Less(t, growth, 24.0)
		})
	}
}

// A chunk is kept exactly when the text it would be part of fits the target.
func TestSelectionKeepsTheChunksWhoseJoinedTextFits(t *testing.T) {
	words := []string{"a", "word", "x1,y2", "{}", "中文", "数据:ok", "🙂", "\xff", "one two three"}
	random := rand.New(rand.NewSource(1))
	kept, dropped := 0, 0
	for range 300 {
		chunks := make([]scoredChunk, 1+random.Intn(40))
		for index := range chunks {
			text := words[random.Intn(len(words))]
			for range random.Intn(4) {
				text += " " + words[random.Intn(len(words))]
			}
			chunks[index] = scoredChunk{index: index, text: text, size: sizeOfText(text)}
		}
		target := 1 + random.Intn(200)
		selection := newChunkSelection(len(chunks), target)
		for _, index := range random.Perm(len(chunks)) {
			joined, _ := joinSelectedChunks(append(selection.chunks[:len(selection.chunks):len(selection.chunks)], chunks[index]), len(chunks))
			selection.addIfFits(chunks[index])
			require.Equal(t, estimateTokens(joined) <= target, selection.kept[index], "target %d, %q", target, joined)
			if selection.kept[index] {
				kept++
			} else {
				dropped++
			}
		}
	}
	require.NotZero(t, kept)
	require.NotZero(t, dropped)
}

// A long line is cut where the next word or character would not fit.
func TestLongLinesAreCutAtTheChunkSize(t *testing.T) {
	const limit = 9
	line := strings.Repeat("ab12,中文字🙂x", 40)
	runes := []rune(line)
	at := 0
	for _, chunk := range splitRunes(runes, limit) {
		require.LessOrEqual(t, estimateTokens(chunk), limit)
		if at += len([]rune(chunk)); at < len(runes) {
			require.Greater(t, estimateTokens(chunk+string(runes[at])), limit)
		}
	}
	require.Equal(t, len(runes), at)

	words := strings.Fields(strings.Repeat("ab12 x, 中文 a much-longer-word:than=the[limit]of{one}chunk(is) y ", 40))
	at = 0
	for _, chunk := range splitWords(words, limit) {
		count := len(strings.Fields(chunk))
		if count > 1 {
			require.LessOrEqual(t, estimateTokens(chunk), limit)
		}
		if at += count; at < len(words) {
			require.Greater(t, estimateTokens(chunk+" "+words[at]), limit)
		}
	}
	require.Equal(t, len(words), at)
}
