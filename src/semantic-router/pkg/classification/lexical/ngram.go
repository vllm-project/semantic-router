package lexical

import (
	"cmp"
	"math"
	"slices"
	"strings"
	"unicode/utf8"
)

// ngramResultLimit is the number of corpus matches a search keeps, as the
// binding searched with a limit of 10.
const ngramResultLimit = 10

// Ngram matches text words against a rule's keywords by character n-gram
// similarity (ngrammatic's warp-2 similarity with space padding), which
// tolerates typos.
type Ngram struct {
	rule   Rule
	arity  int
	pad    string
	corpus []ngramEntry
	// grams indexes the corpus: gram -> entries containing it, with counts.
	grams       map[string][]gramPosting
	gramList    []ngramGram
	minQueryLen int
	maxQueryLen int
}

// ngramEntry is one distinct normalized keyword.
type ngramEntry struct {
	text        string
	length      int // characters of the padded text
	minQueryLen int
	maxQueryLen int
	keywords    []int // indexes of the rule keywords with this text
}

type gramPosting struct {
	entry int
	count int
}

type ngramGram struct {
	text     string
	postings []gramPosting
}

// NewNgram indexes a rule's keywords. The threshold is a similarity in [0, 1];
// arities below 2 use 2.
func NewNgram(rule Rule, arity int) (*Ngram, error) {
	if err := rule.validate(); err != nil {
		return nil, err
	}
	if arity < 2 {
		arity = 2
	}
	m := &Ngram{
		rule:        rule,
		arity:       arity,
		pad:         strings.Repeat(" ", arity-1),
		minQueryLen: math.MaxInt,
		maxQueryLen: 0,
	}
	byText := make(map[string]int, len(rule.Keywords))
	gramIndex := make(map[string]int)
	for i, keyword := range rule.Keywords {
		text := rule.normalizedKeyword(keyword)
		if entry, ok := byText[text]; ok {
			m.corpus[entry].keywords = append(m.corpus[entry].keywords, i)
			continue
		}
		entry := len(m.corpus)
		byText[text] = entry
		padded := m.pad + text + m.pad
		paddedLen := utf8.RuneCountInString(padded)
		minQ, maxQ := ngramLengthBounds(paddedLen, arity, rule.Threshold)
		if minQ < m.minQueryLen {
			m.minQueryLen = minQ
		}
		if maxQ > m.maxQueryLen {
			m.maxQueryLen = maxQ
		}
		m.corpus = append(m.corpus, ngramEntry{
			text:        text,
			length:      paddedLen,
			minQueryLen: minQ,
			maxQueryLen: maxQ,
			keywords:    []int{i},
		})
		for _, gram := range countGrams(padded, arity) {
			posting := gramPosting{entry: entry, count: gram.count}
			if idx, ok := gramIndex[gram.text]; ok {
				m.gramList[idx].postings = append(m.gramList[idx].postings, posting)
			} else {
				gramIndex[gram.text] = len(m.gramList)
				m.gramList = append(m.gramList, ngramGram{
					text:     gram.text,
					postings: []gramPosting{posting},
				})
			}
		}
	}
	m.grams = make(map[string][]gramPosting, len(m.gramList))
	for i := range m.gramList {
		m.grams[m.gramList[i].text] = m.gramList[i].postings
	}
	return m, nil
}

// ngramLengthBounds returns conservative inclusive padded-rune-length bounds
// [minLen, maxLen] for any query that could reach threshold under warp-2
// similarity against an entry of padded rune length entryLen.
func ngramLengthBounds(entryLen, arity int, threshold float32) (int, int) {
	if math.IsNaN(float64(threshold)) {
		return 0, math.MaxInt
	}
	t := float64(threshold) - 1e-5
	if t <= 0 {
		return 0, math.MaxInt
	}
	if t > 1 {
		return math.MaxInt, 0
	}
	entryGrams := entryLen - arity + 1
	if entryGrams <= 0 {
		return 0, math.MaxInt
	}
	// With query gram count Nq and entry gram count Ne, max similarity occurs at
	// shared = m = min(Nq, Ne), all = M = max(Nq, Ne):
	//   1 - (1 - m/M)^2 >= t  <=>  m/M >= 1 - sqrt(1 - t) = t / (1 + sqrt(1 - t)).
	minRatio := t / (1 + math.Sqrt(1-t))
	minGrams := int(math.Floor(float64(entryGrams)*minRatio)) - 1
	if minGrams < 1 {
		minGrams = 1
	}
	maxLen := math.MaxInt
	maxGramsFloat := math.Ceil(float64(entryGrams)/minRatio) + 1
	if maxGramsFloat < float64(math.MaxInt/2) {
		maxLen = int(maxGramsFloat) + arity - 1
	}
	return minGrams + arity - 1, maxLen
}

type gramCount struct {
	text  string
	count int
}

// countGrams returns the distinct character n-grams of padded with their
// counts, in first-occurrence order. Like ngrammatic, a text shorter in bytes
// than the arity has no grams.
func countGrams(padded string, arity int) []gramCount {
	if arity > len(padded) {
		return nil
	}
	starts := make([]int, 0, len(padded)+1)
	for i := range padded {
		starts = append(starts, i)
	}
	starts = append(starts, len(padded))
	var grams []gramCount
	var index map[string]int
	for i := 0; i+arity < len(starts); i++ {
		gram := padded[starts[i]:starts[i+arity]]
		if index != nil {
			if at, ok := index[gram]; ok {
				grams[at].count++
				continue
			}
		} else if at := findGram(grams, gram); at >= 0 {
			grams[at].count++
			continue
		}
		grams = append(grams, gramCount{text: gram, count: 1})
		if index == nil && len(grams) > 32 {
			index = make(map[string]int, len(grams)*2)
			for at, g := range grams {
				index[g.text] = at
			}
		} else if index != nil {
			index[gram] = len(grams) - 1
		}
	}
	return grams
}

func findGram(grams []gramCount, gram string) int {
	for i := range grams {
		if grams[i].text == gram {
			return i
		}
	}
	return -1
}

// ngramArityIndex indexes the unique words of one Text for a single n-gram
// arity so each rule intersects only its own grams against the prompt instead
// of rescanning every prompt word's grams.
type ngramArityIndex struct {
	arity      int
	wordLens   []int
	allPadded  string
	postings   map[string]gramBucket
	nodes      []wordGramNode
	fullLen    int
	fullReady  bool
	fullCounts map[string]int
}

type gramBucket struct {
	head int
	tail int
}

type wordGramNode struct {
	wordIdx int
	count   int
	next    int
}

func (idx *ngramArityIndex) addWordGram(gram string, wordIdx int) {
	b := idx.postings[gram]
	if b.tail != 0 && idx.nodes[b.tail].wordIdx == wordIdx {
		idx.nodes[b.tail].count++
		return
	}
	nodeID := len(idx.nodes)
	idx.nodes = append(idx.nodes, wordGramNode{wordIdx: wordIdx, count: 1})
	if b.head == 0 {
		b.head = nodeID
	} else {
		idx.nodes[b.tail].next = nodeID
	}
	b.tail = nodeID
	idx.postings[gram] = b
}

func buildNgramArityIndex(input string, words []string, arity int) *ngramArityIndex {
	padLen := arity - 1
	fullLen := utf8.RuneCountInString(input) + 2*padLen
	if len(words) == 0 {
		return &ngramArityIndex{arity: arity, fullLen: fullLen}
	}
	pad := strings.Repeat(" ", padLen)
	totalBytes := 0
	for _, w := range words {
		totalBytes += len(w) + 2*padLen
	}
	var sb strings.Builder
	sb.Grow(totalBytes)
	for _, w := range words {
		sb.WriteString(pad)
		sb.WriteString(w)
		sb.WriteString(pad)
	}
	allPadded := sb.String()
	estGrams := totalBytes - len(words)*padLen
	if estGrams < 1 {
		estGrams = 1
	}
	mapHint := estGrams
	if mapHint > 64 {
		mapHint /= 2
	}
	idx := &ngramArityIndex{
		arity:     arity,
		wordLens:  make([]int, len(words)),
		allPadded: allPadded,
		postings:  make(map[string]gramBucket, mapHint),
		nodes:     make([]wordGramNode, 1, estGrams+1),
		fullLen:   fullLen,
	}
	var starts []int
	off := 0
	for wi, w := range words {
		paddedBytes := len(w) + 2*padLen
		padded := allPadded[off : off+paddedBytes]
		off += paddedBytes
		if isASCIIString(w) {
			idx.wordLens[wi] = paddedBytes
			for j := 0; j+arity <= paddedBytes; j++ {
				idx.addWordGram(padded[j:j+arity], wi)
			}
			continue
		}
		starts = starts[:0]
		for j := range padded {
			starts = append(starts, j)
		}
		starts = append(starts, len(padded))
		idx.wordLens[wi] = len(starts) - 1
		if arity <= len(padded) {
			for j := 0; j+arity < len(starts); j++ {
				idx.addWordGram(padded[starts[j]:starts[j+arity]], wi)
			}
		}
	}
	return idx
}

func (idx *ngramArityIndex) getFullCounts(input, pad string) map[string]int {
	if idx.fullReady {
		return idx.fullCounts
	}
	idx.fullReady = true
	padded := pad + input + pad
	if idx.arity > len(padded) {
		return nil
	}
	if isASCIIString(input) {
		est := len(padded) - idx.arity + 1
		counts := make(map[string]int, est)
		for j := 0; j+idx.arity <= len(padded); j++ {
			counts[padded[j:j+idx.arity]]++
		}
		idx.fullCounts = counts
		return counts
	}
	starts := make([]int, 0, idx.fullLen+1)
	for j := range padded {
		starts = append(starts, j)
	}
	starts = append(starts, len(padded))
	est := len(starts) - 1 - idx.arity + 1
	if est < 1 {
		est = 1
	}
	counts := make(map[string]int, est)
	for j := 0; j+idx.arity < len(starts); j++ {
		counts[padded[starts[j]:starts[j+idx.arity]]]++
	}
	idx.fullCounts = counts
	return counts
}

type ngramResult struct {
	entry      int
	similarity float32
}

type pairHit struct {
	wordIdx int
	entry   int
	shared  int
}

func sortNgramResults(results []ngramResult) []ngramResult {
	if len(results) > 1 {
		slices.SortStableFunc(results, func(a, b ngramResult) int {
			if a.similarity > b.similarity {
				return -1
			}
			if a.similarity < b.similarity {
				return 1
			}
			return 0
		})
		if len(results) > ngramResultLimit {
			results = results[:ngramResultLimit]
		}
	}
	return results
}

type ngramCollector struct {
	corpus       []ngramEntry
	keywords     []string
	matched      []bool
	found        []string
	similarities []float32
}

func (c *ngramCollector) add(results []ngramResult) {
	for _, result := range results {
		for _, ki := range c.corpus[result.entry].keywords {
			if c.matched == nil {
				c.matched = make([]bool, len(c.keywords))
			}
			if !c.matched[ki] {
				c.matched[ki] = true
				c.found = append(c.found, c.keywords[ki])
				c.similarities = append(c.similarities, result.similarity)
			}
		}
	}
}

func (m *Ngram) matchWords(idx *ngramArityIndex, col *ngramCollector) {
	var hitBuf [32]pairHit
	hits := hitBuf[:0]

	if len(m.gramList) <= len(idx.postings) {
		for i := range m.gramList {
			g := &m.gramList[i]
			b := idx.postings[g.text]
			if b.head == 0 {
				continue
			}
			for id := b.head; id != 0; id = idx.nodes[id].next {
				node := idx.nodes[id]
				wLen := idx.wordLens[node.wordIdx]
				if wLen < m.minQueryLen || wLen > m.maxQueryLen {
					continue
				}
				for _, ep := range g.postings {
					e := &m.corpus[ep.entry]
					if wLen < e.minQueryLen || wLen > e.maxQueryLen {
						continue
					}
					hits = append(hits, pairHit{
						wordIdx: node.wordIdx,
						entry:   ep.entry,
						shared:  min(node.count, ep.count),
					})
				}
			}
		}
	} else {
		for gram, b := range idx.postings {
			epostings := m.grams[gram]
			if len(epostings) == 0 {
				continue
			}
			for id := b.head; id != 0; id = idx.nodes[id].next {
				node := idx.nodes[id]
				wLen := idx.wordLens[node.wordIdx]
				if wLen < m.minQueryLen || wLen > m.maxQueryLen {
					continue
				}
				for _, ep := range epostings {
					e := &m.corpus[ep.entry]
					if wLen < e.minQueryLen || wLen > e.maxQueryLen {
						continue
					}
					hits = append(hits, pairHit{
						wordIdx: node.wordIdx,
						entry:   ep.entry,
						shared:  min(node.count, ep.count),
					})
				}
			}
		}
	}

	if len(hits) == 0 {
		return
	}

	slices.SortFunc(hits, func(a, b pairHit) int {
		if a.wordIdx != b.wordIdx {
			return cmp.Compare(a.wordIdx, b.wordIdx)
		}
		return cmp.Compare(a.entry, b.entry)
	})

	var resBuf [16]ngramResult
	for i := 0; i < len(hits); {
		wi := hits[i].wordIdx
		wLen := idx.wordLens[wi]
		results := resBuf[:0]
		for i < len(hits) && hits[i].wordIdx == wi {
			entry := hits[i].entry
			shared := hits[i].shared
			i++
			for i < len(hits) && hits[i].wordIdx == wi && hits[i].entry == entry {
				shared += hits[i].shared
				i++
			}
			all := 0
			if wLen >= m.arity && m.corpus[entry].length >= m.arity {
				all = wLen + m.corpus[entry].length - 2*m.arity + 2 - shared
			}
			if sim := ngramSimilarity(shared, all); sim >= m.rule.Threshold {
				results = append(results, ngramResult{entry: entry, similarity: sim})
			}
		}
		if len(results) == 0 {
			continue
		}
		col.add(sortNgramResults(results))
		if len(col.found) == len(col.keywords) {
			return
		}
	}
}

func (m *Ngram) matchFullText(idx *ngramArityIndex, input string, col *ngramCollector) {
	fullCounts := idx.getFullCounts(input, m.pad)
	if len(fullCounts) == 0 {
		return
	}
	var sameBuf [16]int
	var same []int
	if len(m.corpus) <= len(sameBuf) {
		same = sameBuf[:len(m.corpus)]
	} else {
		same = make([]int, len(m.corpus))
	}
	var touchedBuf [16]int
	touched := touchedBuf[:0]
	fullLen := idx.fullLen

	if len(m.gramList) <= len(fullCounts) {
		for i := range m.gramList {
			g := &m.gramList[i]
			qCount := fullCounts[g.text]
			if qCount == 0 {
				continue
			}
			for _, ep := range g.postings {
				e := &m.corpus[ep.entry]
				if fullLen < e.minQueryLen || fullLen > e.maxQueryLen {
					continue
				}
				if same[ep.entry] == 0 {
					touched = append(touched, ep.entry)
				}
				same[ep.entry] += min(qCount, ep.count)
			}
		}
	} else {
		for gram, qCount := range fullCounts {
			for _, ep := range m.grams[gram] {
				e := &m.corpus[ep.entry]
				if fullLen < e.minQueryLen || fullLen > e.maxQueryLen {
					continue
				}
				if same[ep.entry] == 0 {
					touched = append(touched, ep.entry)
				}
				same[ep.entry] += min(qCount, ep.count)
			}
		}
	}

	if len(touched) == 0 {
		return
	}
	slices.Sort(touched)
	var resBuf [16]ngramResult
	results := resBuf[:0]
	for _, entry := range touched {
		shared := same[entry]
		all := 0
		if fullLen >= m.arity && m.corpus[entry].length >= m.arity {
			all = fullLen + m.corpus[entry].length - 2*m.arity + 2 - shared
		}
		if sim := ngramSimilarity(shared, all); sim >= m.rule.Threshold {
			results = append(results, ngramResult{entry: entry, similarity: sim})
		}
	}
	if len(results) > 0 {
		col.add(sortNgramResults(results))
	}
}

// ngramSimilarity is ngrammatic's similarity with warp 2:
// (all² − (all − same)²) / all², in float32.
func ngramSimilarity(same, all int) float32 {
	if all == 0 {
		return 0
	}
	allGrams := float32(all)
	diffGrams := allGrams - float32(same)
	squared := allGrams * allGrams
	return (squared - diffGrams*diffGrams) / squared
}

// Match searches every word of the text, then the whole text when keywords
// remain unmatched, and applies the rule operator. Keywords are reported in
// the order they first match.
func (m *Ngram) Match(text *Text) (Match, bool) {
	keywords := m.rule.Keywords
	if m.minQueryLen > m.maxQueryLen {
		return m.rule.decide(nil, nil)
	}
	idx := text.ngramIndex(m.rule.CaseSensitive, m.arity)
	col := ngramCollector{
		corpus:   m.corpus,
		keywords: keywords,
	}
	if len(idx.postings) > 0 && len(m.gramList) > 0 {
		m.matchWords(idx, &col)
	}
	if len(col.found) < len(keywords) && idx.fullLen >= m.minQueryLen && idx.fullLen <= m.maxQueryLen {
		m.matchFullText(idx, text.input(m.rule.CaseSensitive), &col)
	}
	return m.rule.decide(col.found, col.similarities)
}
