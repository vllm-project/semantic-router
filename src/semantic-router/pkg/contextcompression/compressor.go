package contextcompression

import (
	"encoding/json"
	"io"
	"maps"
	"math"
	"slices"
	"sort"
	"strings"
	"unicode"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/promptcompression"
)

const omissionMarker = "\n[... context omitted by route compression ...]\n"

// Result describes one extractive tool-output compression.
type Result struct {
	Content          string
	OriginalTokens   int
	CompressedTokens int
	Applied          bool
	Format           string
	OmittedChunks    int
}

type scoredChunk struct {
	index int
	text  string
	score float64
	size  textSize
}

// CompressToolOutput keeps query-relevant, leading, and trailing chunks within
// a target token budget. JSON objects and arrays are compressed through string
// leaves so the resulting payload remains valid JSON with the same structure.
func CompressToolOutput(content string, query string, minTokens int, targetTokens int) Result {
	return compressToolOutput(content, query, estimateTokens(content), minTokens, targetTokens)
}

// compressToolOutput takes a precomputed engine estimate so callers count each text once.
func compressToolOutput(content string, query string, originalTokens int, minTokens int, targetTokens int) Result {
	minTokens, targetTokens = normalizeTokenBudget(minTokens, targetTokens)
	if originalTokens < minTokens || targetTokens <= 0 || targetTokens >= originalTokens {
		return unchangedResult(content, originalTokens)
	}

	if isJSONObjectOrArray(content) {
		if result, ok := compressJSON(content, newQueryTerms(query), originalTokens, targetTokens); ok {
			return result
		}
		return unchangedResult(content, originalTokens)
	}

	if decoded, ok := jsonStringScalar(content); ok {
		return compressJSONString(content, decoded, query, originalTokens, targetTokens)
	}
	if isJSONScalar(content) {
		// A number, boolean or null carries no chunk structure to drop, and
		// chunking one would emit a document that no longer parses.
		return unchangedResult(content, originalTokens)
	}

	return compressText(content, newQueryTerms(query), originalTokens, targetTokens)
}

// jsonStringScalar reports whether content is a JSON string document and
// returns its decoded value.
func jsonStringScalar(content string) (string, bool) {
	if !strings.HasPrefix(strings.TrimSpace(content), "\"") {
		return "", false
	}
	var decoded string
	if err := json.Unmarshal([]byte(content), &decoded); err != nil {
		return "", false
	}
	return decoded, true
}

// isJSONScalar reports whether content is a valid JSON document that is
// neither an object nor an array.
func isJSONScalar(content string) bool {
	if isJSONObjectOrArray(content) {
		return false
	}
	return json.Valid([]byte(content))
}

// compressJSONString compresses the decoded text of a JSON string document and
// re-encodes the survivor, so a valid JSON input stays valid JSON.
func compressJSONString(content string, decoded string, query string, originalTokens int, targetTokens int) Result {
	inner := compressText(decoded, newQueryTerms(query), estimateTokens(decoded), targetTokens)
	if !inner.Applied {
		return unchangedResult(content, originalTokens)
	}
	encoded, err := json.Marshal(inner.Content)
	if err != nil {
		return unchangedResult(content, originalTokens)
	}
	compressed := string(encoded)
	compressedTokens := estimateTokens(compressed)
	if compressedTokens > targetTokens || compressedTokens >= originalTokens {
		return unchangedResult(content, originalTokens)
	}
	return Result{
		Content:          compressed,
		OriginalTokens:   originalTokens,
		CompressedTokens: compressedTokens,
		Applied:          true,
		Format:           "json",
		OmittedChunks:    inner.OmittedChunks,
	}
}

func compressText(content string, query *queryTerms, originalTokens int, targetTokens int) Result {
	chunks := chunkText(content, targetTokens)
	if len(chunks) < 2 {
		return unchangedResult(content, originalTokens)
	}

	scored := scoreChunks(chunks, query)
	sort.SliceStable(scored, func(left, right int) bool {
		return scored[left].score > scored[right].score
	})
	selected := selectChunks(scored, targetTokens)
	if len(selected) == 0 {
		return unchangedResult(content, originalTokens)
	}
	compressed, omitted := joinSelectedChunks(selected, len(chunks))
	compressedTokens := estimateTokens(compressed)
	if compressedTokens > targetTokens || compressedTokens >= originalTokens {
		return unchangedResult(content, originalTokens)
	}
	return Result{
		Content:          compressed,
		OriginalTokens:   originalTokens,
		CompressedTokens: compressedTokens,
		Applied:          true,
		Format:           "text",
		OmittedChunks:    omitted,
	}
}

func normalizeTokenBudget(minTokens int, targetTokens int) (int, int) {
	if minTokens <= 0 {
		minTokens = 2000
	}
	if targetTokens <= 0 {
		targetTokens = minTokens / 2
	}
	return minTokens, targetTokens
}

func unchangedResult(content string, originalTokens int) Result {
	return Result{
		Content:          content,
		OriginalTokens:   originalTokens,
		CompressedTokens: originalTokens,
		Format:           "text",
	}
}

func scoreChunks(chunks []string, query *queryTerms) []scoredChunk {
	documentTerms := make([][]string, len(chunks))
	documentFrequency := make(map[string]int)
	totalDocumentLength := 0
	for index, chunk := range chunks {
		terms := tokenizeTerms(chunk)
		documentTerms[index] = terms
		totalDocumentLength += len(terms)
		seen := make(map[string]struct{}, len(terms))
		for _, term := range terms {
			if _, ok := seen[term]; ok {
				continue
			}
			seen[term] = struct{}{}
			documentFrequency[term]++
		}
	}
	averageDocumentLength := float64(totalDocumentLength) / float64(max(1, len(chunks)))

	scored := make([]scoredChunk, 0, len(chunks))
	for index, chunk := range chunks {
		score := bm25Score(
			query,
			documentTerms[index],
			documentFrequency,
			len(chunks),
			averageDocumentLength,
		)
		if index == 0 || index == len(chunks)-1 {
			score += 0.35
		}
		scored = append(scored, scoredChunk{
			index: index,
			text:  chunk,
			score: score,
			size:  sizeOfText(chunk),
		})
	}
	return scored
}

func selectChunks(scored []scoredChunk, targetTokens int) []scoredChunk {
	selection := newChunkSelection(len(scored), targetTokens)

	// Reserve the strongest relevance match before adding boundaries. Adding
	// both boundaries first can consume the budget with two omission markers
	// and starve the only chunk that answers the user's query.
	if len(scored) > 0 {
		selection.addIfFits(scored[0])
	}

	// Preserve boundaries when they still fit. The final relevance pass fills
	// the remaining budget without allowing omission markers to exceed it.
	for _, boundary := range []int{0, max(0, len(scored)-1)} {
		for _, candidate := range scored {
			if candidate.index != boundary {
				continue
			}
			selection.addIfFits(candidate)
			break
		}
	}
	for _, candidate := range scored {
		if candidate.size.tokens() <= 0 {
			continue
		}
		selection.addIfFits(candidate)
	}
	return selection.chunks
}

// chunkSelection is the chunks kept so far and the size of their joined text,
// kept up to date so that a candidate is checked without joining them again.
type chunkSelection struct {
	chunks       []scoredChunk
	kept         []bool   // by chunk index
	stretches    int      // of consecutive kept chunks; an omission marker joins two
	size         textSize // of the kept chunks, without the markers
	marker       textSize
	targetTokens int
}

func newChunkSelection(totalChunks int, targetTokens int) *chunkSelection {
	return &chunkSelection{
		chunks:       make([]scoredChunk, 0, totalChunks),
		kept:         make([]bool, totalChunks),
		marker:       sizeOfText(omissionMarker),
		targetTokens: targetTokens,
	}
}

// addIfFits keeps the candidate when the text joinSelectedChunks makes of it
// and the chunks kept so far is within the target.
func (s *chunkSelection) addIfFits(candidate scoredChunk) {
	if s.kept[candidate.index] {
		return
	}
	stretches := s.stretches + 1
	if candidate.index > 0 && s.kept[candidate.index-1] {
		stretches--
	}
	if candidate.index+1 < len(s.kept) && s.kept[candidate.index+1] {
		stretches--
	}
	size := s.size.add(candidate.size, 1)
	if size.add(s.marker, stretches-1).tokens() > s.targetTokens {
		return
	}
	s.chunks = append(s.chunks, candidate)
	s.kept[candidate.index] = true
	s.stretches, s.size = stretches, size
}

func joinSelectedChunks(selected []scoredChunk, totalChunks int) (string, int) {
	ordered := append([]scoredChunk(nil), selected...)
	sort.Slice(ordered, func(left, right int) bool {
		return ordered[left].index < ordered[right].index
	})
	parts := make([]string, 0, len(ordered)*2)
	previous := -1
	omitted := 0
	for _, candidate := range ordered {
		if previous >= 0 && candidate.index > previous+1 {
			parts = append(parts, omissionMarker)
			omitted += candidate.index - previous - 1
		}
		parts = append(parts, candidate.text)
		previous = candidate.index
	}
	if len(ordered) > 0 {
		omitted += ordered[0].index
		omitted += totalChunks - ordered[len(ordered)-1].index - 1
	}
	return strings.Join(parts, "\n"), omitted
}

func chunkText(content string, targetTokens int) []string {
	lines := strings.Split(content, "\n")
	chunks := make([]string, 0, len(lines))
	maxChunkTokens := max(8, targetTokens/4)
	for _, line := range lines {
		trimmed := strings.TrimSpace(line)
		if trimmed != "" {
			chunks = append(chunks, splitBoundedChunk(trimmed, maxChunkTokens)...)
		}
	}
	if len(chunks) == 0 && strings.TrimSpace(content) != "" {
		return splitBoundedChunk(strings.TrimSpace(content), maxChunkTokens)
	}
	return chunks
}

func splitBoundedChunk(text string, maxTokens int) []string {
	if estimateTokens(text) <= maxTokens {
		return []string{text}
	}
	words := strings.Fields(text)
	if len(words) > 1 {
		return splitWords(words, maxTokens)
	}
	return splitRunes([]rune(text), maxTokens)
}

func splitWords(words []string, maxTokens int) []string {
	chunks := make([]string, 0, len(words))
	start := 0
	var size textSize
	for index, word := range words {
		wordSize := sizeOfText(word)
		trial := size.add(wordSize, 1)
		if index > start && trial.tokens() > maxTokens {
			chunks = append(chunks, strings.Join(words[start:index], " "))
			start, trial = index, wordSize
		}
		size = trial
	}
	if start < len(words) {
		chunks = append(chunks, strings.Join(words[start:], " "))
	}
	return chunks
}

func splitRunes(runes []rune, maxTokens int) []string {
	chunks := make([]string, 0)
	for start := 0; start < len(runes); {
		// A longer prefix never estimates to fewer tokens, and a token is at
		// most four bytes, so the longest one that fits can be searched for.
		longest := min(len(runes)-start, 4*max(1, maxTokens))
		size := sort.Search(longest, func(shorter int) bool {
			return estimateTokens(string(runes[start:start+shorter+1])) > maxTokens
		})
		stop := start + max(1, size)
		chunks = append(chunks, string(runes[start:stop]))
		start = stop
	}
	return chunks
}

func tokenizeTerms(text string) []string {
	lower := []rune(strings.ToLower(text))
	terms := make([]string, 0, len(lower))
	word := make([]rune, 0)
	flushWord := func() {
		if len(word) > 1 {
			terms = append(terms, string(word))
		}
		word = word[:0]
	}
	var previousCJK rune
	for _, value := range lower {
		switch {
		case isCJK(value):
			flushWord()
			terms = append(terms, string(value))
			if previousCJK != 0 {
				terms = append(terms, string([]rune{previousCJK, value}))
			}
			previousCJK = value
		case unicode.IsLetter(value) || unicode.IsDigit(value) || value == '_':
			previousCJK = 0
			word = append(word, value)
		case unicode.IsSymbol(value):
			flushWord()
			previousCJK = 0
			terms = append(terms, string(value))
		default:
			flushWord()
			previousCJK = 0
		}
	}
	flushWord()
	return terms
}

func isCJK(value rune) bool {
	return unicode.In(value, unicode.Han, unicode.Hiragana, unicode.Katakana, unicode.Hangul)
}

// queryTerms are a query's distinct terms, each with the position it first
// takes. The strings of one JSON document share their query's terms, and each
// key adds its own.
type queryTerms struct {
	outer     *queryTerms
	positions map[string]int // of the terms outer lacks
	count     int            // with outer's
}

func newQueryTerms(query string) *queryTerms {
	return (*queryTerms)(nil).with(query)
}

// with is the terms of the query followed by text.
func (q *queryTerms) with(text string) *queryTerms {
	added := &queryTerms{outer: q, positions: map[string]int{}}
	if q != nil {
		added.count = q.count
	}
	for _, term := range tokenizeTerms(text) {
		if _, seen := added.position(term); !seen {
			added.positions[term] = added.count
			added.count++
		}
	}
	if q != nil && len(added.positions) == 0 {
		return q
	}
	return added
}

func (q *queryTerms) position(term string) (int, bool) {
	for ; q != nil; q = q.outer {
		if position, ok := q.positions[term]; ok {
			return position, true
		}
	}
	return 0, false
}

func bm25Score(
	query *queryTerms,
	documentTerms []string,
	documentFrequency map[string]int,
	documentCount int,
	averageDocumentLength float64,
) float64 {
	termFrequency := make(map[string]int, len(documentTerms))
	matched := map[int]string{}
	for _, term := range documentTerms {
		termFrequency[term]++
		if termFrequency[term] > 1 {
			continue
		}
		if position, ok := query.position(term); ok {
			matched[position] = term
		}
	}
	score := 0.0
	const k1 = 1.2
	const b = 0.75
	// The order of the query keeps a sum of floats the same on every run.
	for _, position := range slices.Sorted(maps.Keys(matched)) {
		term := matched[position]
		tf := float64(termFrequency[term])
		df := float64(documentFrequency[term])
		idf := math.Log(1 + (float64(documentCount)-df+0.5)/(df+0.5))
		lengthRatio := float64(len(documentTerms)) / maxFloat(1, averageDocumentLength)
		score += idf * (tf * (k1 + 1)) / (tf + k1*(1-b+b*lengthRatio))
	}
	return score
}

func estimateTokens(text string) int {
	return sizeOfText(text).tokens()
}

// textSize is what estimateTokens measures of a text, or of texts joined by
// one byte of whitespace each.
type textSize struct {
	parts promptcompression.TokenParts
	bytes int
	texts int
}

func sizeOfText(text string) textSize {
	return textSize{parts: promptcompression.CountTokenParts(text), bytes: len(text), texts: 1}
}

// add is the size of s and n copies of other joined.
func (s textSize) add(other textSize, n int) textSize {
	return textSize{
		parts: s.parts.Add(other.parts, n),
		bytes: s.bytes + n*other.bytes,
		texts: s.texts + n*other.texts,
	}
}

func (s textSize) tokens() int {
	separators := max(0, s.texts-1)
	return max(s.parts.Tokens(), (s.bytes+separators+3)/4)
}

// EstimateTokens returns the conservative local token estimate used when no
// model/provider counter is available.
func EstimateTokens(text string) int {
	return estimateTokens(text)
}

func isJSONObjectOrArray(content string) bool {
	trimmed := strings.TrimSpace(content)
	return strings.HasPrefix(trimmed, "{") || strings.HasPrefix(trimmed, "[")
}

func compressJSON(
	content string,
	query *queryTerms,
	originalTokens int,
	targetTokens int,
) (Result, bool) {
	value, ok := decodeJSONContainer(content)
	if !ok {
		return Result{}, false
	}
	skeletonTokens, ok := jsonSkeletonTokens(value)
	if !ok || skeletonTokens >= targetTokens {
		return Result{}, false
	}
	totalStringTokens := countJSONStringTokens(value)
	if totalStringTokens == 0 {
		return Result{}, false
	}

	available := targetTokens - skeletonTokens
	var compressedValue interface{}
	var omitted int
	for range 3 {
		compressedValue, omitted = compressJSONStringLeaves(value, query, available, totalStringTokens)
		compressedBytes, marshalErr := json.Marshal(compressedValue)
		if marshalErr != nil {
			return Result{}, false
		}
		compressedTokens := estimateTokens(string(compressedBytes))
		if compressedTokens <= targetTokens && compressedTokens < originalTokens {
			return Result{
				Content:          string(compressedBytes),
				OriginalTokens:   originalTokens,
				CompressedTokens: compressedTokens,
				Applied:          true,
				Format:           "json",
				OmittedChunks:    omitted,
			}, true
		}
		available = max(1, int(float64(available)*float64(targetTokens)/float64(max(1, compressedTokens))))
	}
	return Result{}, false
}

func decodeJSONContainer(content string) (interface{}, bool) {
	decoder := json.NewDecoder(strings.NewReader(content))
	decoder.UseNumber()
	var value interface{}
	if err := decoder.Decode(&value); err != nil {
		return nil, false
	}
	var trailing interface{}
	if err := decoder.Decode(&trailing); err != io.EOF {
		return nil, false
	}
	switch value.(type) {
	case map[string]interface{}, []interface{}:
		return value, true
	default:
		return nil, false
	}
}

// jsonSkeletonTokens estimates a JSON value with its string leaves emptied:
// the smallest size string-leaf compression can reach.
func jsonSkeletonTokens(value interface{}) (int, bool) {
	skeletonBytes, err := json.Marshal(stripJSONStringLeaves(value))
	if err != nil {
		return 0, false
	}
	return estimateTokens(string(skeletonBytes)), true
}

func stripJSONStringLeaves(value interface{}) interface{} {
	switch typed := value.(type) {
	case map[string]interface{}:
		result := make(map[string]interface{}, len(typed))
		for key, child := range typed {
			result[key] = stripJSONStringLeaves(child)
		}
		return result
	case []interface{}:
		result := make([]interface{}, len(typed))
		for index, child := range typed {
			result[index] = stripJSONStringLeaves(child)
		}
		return result
	case string:
		return ""
	default:
		return typed
	}
}

func countJSONStringTokens(value interface{}) int {
	switch typed := value.(type) {
	case map[string]interface{}:
		total := 0
		for _, child := range typed {
			total += countJSONStringTokens(child)
		}
		return total
	case []interface{}:
		total := 0
		for _, child := range typed {
			total += countJSONStringTokens(child)
		}
		return total
	case string:
		return estimateTokens(typed)
	default:
		return 0
	}
}

func compressJSONStringLeaves(
	value interface{},
	query *queryTerms,
	availableTokens int,
	totalStringTokens int,
) (interface{}, int) {
	switch typed := value.(type) {
	case map[string]interface{}:
		result := make(map[string]interface{}, len(typed))
		omitted := 0
		for key, child := range typed {
			compressedChild, childOmitted := compressJSONStringLeaves(
				child,
				query.with(key),
				availableTokens,
				totalStringTokens,
			)
			result[key] = compressedChild
			omitted += childOmitted
		}
		return result, omitted
	case []interface{}:
		result := make([]interface{}, len(typed))
		omitted := 0
		for index, child := range typed {
			compressedChild, childOmitted := compressJSONStringLeaves(
				child,
				query,
				availableTokens,
				totalStringTokens,
			)
			result[index] = compressedChild
			omitted += childOmitted
		}
		return result, omitted
	case string:
		originalTokens := estimateTokens(typed)
		if originalTokens == 0 {
			return typed, 0
		}
		budget := max(1, availableTokens*originalTokens/max(1, totalStringTokens))
		if originalTokens <= budget {
			return typed, 0
		}
		result := compressText(typed, query, originalTokens, budget)
		if !result.Applied {
			return typed, 0
		}
		return result.Content, result.OmittedChunks
	default:
		return typed, 0
	}
}

func maxFloat(left float64, right float64) float64 {
	if left > right {
		return left
	}
	return right
}
