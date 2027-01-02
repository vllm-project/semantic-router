/*
Copyright 2025 vLLM Semantic Router.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package vectorstore

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"
)

// Valkey accepts 10,240 query bytes and 1,000 query terms by default. A word counts as two terms, and a file filter needs the rest.
const (
	valkeyMaxQueryBytes = 10240
	valkeyMaxQueryWords = 499
)

// LexicalSearch ranks the collection's chunks by BM25. Implements LexicalSearcher.
func (v *ValkeyBackend) LexicalSearch(
	ctx context.Context, vectorStoreID, query string,
	topK int, threshold float32, filter map[string]interface{},
) ([]SearchResult, error) {
	fileIDs, err := safeFilterFileIDs(filter)
	if err != nil {
		return nil, err
	}
	expression, err := valkeyLexicalQuery(tokenize(query), fileIDs)
	if err != nil || expression == "" {
		return nil, err
	}

	result, err := v.client.CustomCommand(ctx, []string{
		"FT.SEARCH", v.indexName(vectorStoreID), expression,
		"WITHSCORES",
		"RETURN", "4", "file_id", "filename", "content", "chunk_index",
		"LIMIT", "0", strconv.Itoa(topK),
		"DIALECT", "2",
	})
	if err != nil {
		return nil, lexicalSearchError(vectorStoreID, err)
	}
	return parseLexicalResults(result, threshold), nil
}

// valkeyLexicalQuery matches any of the words, within Valkey's limits. It is empty when no word fits.
func valkeyLexicalQuery(words, fileIDs []string) (string, error) {
	filter := ""
	if len(fileIDs) > 0 {
		// Without a weight of 0, the filter adds to the BM25 score.
		filter = " " + valkeyFileIDFilter(fileIDs) + "=>{$weight:0}"
	}
	room := valkeyMaxQueryBytes - len("@terms:()") - len(filter)
	if room <= 0 {
		return "", fmt.Errorf("file_ids fill the %d bytes Valkey accepts in a query; list fewer files", valkeyMaxQueryBytes)
	}
	var kept []string
	for _, word := range words {
		if len(kept) < valkeyMaxQueryWords && len(word) <= room {
			kept = append(kept, word)
			room -= len(word) + len("|")
		}
	}
	if len(kept) == 0 {
		return "", nil
	}
	return "@terms:(" + strings.Join(kept, "|") + ")" + filter, nil
}

// Some Valkey errors repeat the query, which must stay out of the logs, so those are not wrapped.
func lexicalSearchError(vectorStoreID string, err error) error {
	switch message := err.Error(); {
	case strings.Contains(message, "WITHSCORES"), strings.Contains(message, "unknown command"):
		return errors.New("bm25 recall needs valkey-search 1.3.0 or later; upgrade the Valkey server, or recall with embedding")
	case strings.Contains(message, "too complex"):
		return errors.New("the query is too complex for the Valkey server; set search.query-string-terms-count and search.query-string-depth to at least 1000, or recall with embedding")
	case strings.Contains(message, "filter expression"):
		return fmt.Errorf("vector store %s has no bm25 index; create a new vector store and attach its files again, or recall with embedding", vectorStoreID)
	}
	return fmt.Errorf("failed to search vector store %s by bm25: %w", vectorStoreID, err)
}

func parseLexicalResults(result any, threshold float32) []SearchResult {
	documents := documentsByKey(result)
	var results []SearchResult
	for _, key := range slices.Sorted(maps.Keys(documents)) {
		scored, _ := documents[key].([]interface{})
		if len(scored) != 2 {
			continue
		}
		score, scoreOK := parseValkeyFloat(scored[0])
		fields, _ := scored[1].(map[string]interface{})
		chunk, chunkOK := parseChunkFields(fields)
		if !scoreOK || !chunkOK || score < float64(threshold) {
			continue
		}
		chunk.Score, chunk.BM25Score = score, &score
		results = append(results, chunk)
	}
	slices.SortStableFunc(results, func(a, b SearchResult) int { return cmp.Compare(b.Score, a.Score) })
	return results
}
