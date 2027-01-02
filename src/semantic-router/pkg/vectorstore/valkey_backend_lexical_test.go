package vectorstore

import (
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestValkeyLexicalQueryStaysWithinServerLimits(t *testing.T) {
	for name, text := range map[string]string{
		"many words":        "refund" + strings.Repeat(" a", 20000),
		"many long words":   "refund" + strings.Repeat(" internationalization", 20000),
		"an oversized word": "explain " + strings.Repeat("a", 20000) + " refund",
	} {
		t.Run(name, func(t *testing.T) {
			query, err := valkeyLexicalQuery(tokenize(text), []string{"file-1"})
			require.NoError(t, err)
			require.LessOrEqual(t, len(query), 10240)
			words, filter, _ := strings.Cut(strings.TrimPrefix(query, "@terms:("), ")")
			require.Contains(t, strings.Split(words, "|"), "refund")
			require.LessOrEqual(t, len(strings.Split(words, "|")), 499)
			require.Equal(t, ` @file_id:{file\-1}=>{$weight:0}`, filter)
		})
	}
}

func TestValkeyLexicalQueryIsEmptyWhenNoWordFits(t *testing.T) {
	for length, want := range map[int]int{0: 0, 10231: 10240, 10232: 0} {
		query, err := valkeyLexicalQuery(tokenize(strings.Repeat("a", length)), nil)
		require.NoError(t, err)
		require.Len(t, query, want)
	}
}

func TestValkeyLexicalQueryRejectsFileIDsThatFillIt(t *testing.T) {
	_, err := valkeyLexicalQuery([]string{"refund"}, slices.Repeat([]string{"file-1"}, 2000))
	require.ErrorContains(t, err, "list fewer files")
}

func TestValkeyLexicalResultsRankByScoreThenKey(t *testing.T) {
	document := func(score, filename string) []interface{} {
		return []interface{}{score, map[string]interface{}{
			"file_id": "f1", "filename": filename, "content": "text", "chunk_index": "0",
		}}
	}
	results := parseLexicalResults([]interface{}{int64(6), map[string]interface{}{
		"key:1": document("0.5", "low.md"),
		"key:2": document("1.5", "first tie.md"),
		"key:3": document("1.5", "second tie.md"),
		"key:4": document("2.5", "best.md"),
		"key:5": document("not a number", "bad score.md"),
		"key:6": []interface{}{"3.5"},
	}}, 1)

	var filenames []string
	for _, result := range results {
		filenames = append(filenames, result.Filename)
	}
	require.Equal(t, []string{"best.md", "first tie.md", "second tie.md"}, filenames)
}

func TestValkeyLexicalSearchErrors(t *testing.T) {
	timeout := errors.New("request timed out")
	require.ErrorIs(t, lexicalSearchError("vs_docs", timeout), timeout)

	for reply, advice := range map[string]string{
		"Unexpected: argument `WITHSCORES`": "upgrade the Valkey server",
		"An error was signalled by the server: unknown command 'FT.SEARCH', with args beginning with: '@terms:(private|": "upgrade the Valkey server",
		"Invalid: filter expression: `@terms:(private)`. Index does not have any text field":                             "create a new vector store",
		"Invalid: filter expression: `@terms:(the|private)`. Invalid Query Syntax":                                       "create a new vector store",
		"Invalid: filter expression: `@terms:(private)`. Query string is too complex":                                    "search.query-string-terms-count",
	} {
		err := lexicalSearchError("vs_docs", errors.New(reply))
		require.ErrorContains(t, err, advice)
		require.NotContains(t, err.Error(), "private")
	}
}
