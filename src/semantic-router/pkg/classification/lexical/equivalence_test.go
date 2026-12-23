package lexical

import (
	"math"
	"math/rand/v2"
	"sort"
	"strings"
	"testing"
	"unicode"
	"unicode/utf8"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification/lexical/internal/deunicode"
)

// Reference implementations copied from pre-optimization main to verify
// bit-exact float32 score and match-order equivalence across edge cases.

type refBM25 struct {
	rule     Rule
	postings map[string][]bm25Posting
}

func newRefBM25(rule Rule) *refBM25 {
	documents := make([][]string, len(rule.Keywords))
	total := 0
	for i, keyword := range rule.Keywords {
		documents[i] = refTokenize(refNormKeyword(rule, keyword))
		total += len(documents[i])
	}
	avgdl := float32(float64(total) / float64(len(documents)))
	if avgdl <= 0 {
		avgdl = fallbackAvgdl
	}
	frequency := make(map[string]int)
	for _, document := range documents {
		for i, token := range document {
			if firstOccurrence(document, i) {
				frequency[token]++
			}
		}
	}
	corpus := float32(len(documents))
	postings := make(map[string][]bm25Posting, len(frequency))
	for keyword, document := range documents {
		length := float32(len(document))
		for i, token := range document {
			if !firstOccurrence(document, i) {
				continue
			}
			weight := float32(idf(corpus, float32(frequency[token])) * termWeight(occurrences(document, token), length, avgdl))
			postings[token] = append(postings[token], bm25Posting{keyword: keyword, weight: weight})
		}
	}
	return &refBM25{rule: rule, postings: postings}
}

func (m *refBM25) match(raw string) (Match, bool) {
	input := raw
	if !m.rule.CaseSensitive {
		input = refToLowerRust(raw)
	}
	keywords := m.rule.Keywords
	var scores []float32
	var hit []bool
	for _, token := range refTokenize(input) {
		postings := m.postings[token]
		if len(postings) > 0 && scores == nil {
			scores, hit = make([]float32, len(keywords)), make([]bool, len(keywords))
		}
		for _, posting := range postings {
			scores[posting.keyword] += posting.weight
			hit[posting.keyword] = true
		}
	}
	if scores == nil {
		return m.rule.decide(nil, nil)
	}
	order := make([]int, 0, len(keywords))
	for i := range keywords {
		if hit[i] {
			order = append(order, i)
		}
	}
	sort.SliceStable(order, func(a, b int) bool { return scores[order[a]] > scores[order[b]] })
	var matched []string
	var matchedScores []float32
	for _, i := range order {
		if scores[i] >= m.rule.Threshold {
			matched = append(matched, keywords[i])
			matchedScores = append(matchedScores, scores[i])
		}
	}
	return m.rule.decide(matched, matchedScores)
}

type refNgram struct {
	rule   Rule
	arity  int
	pad    string
	corpus []ngramEntry
	grams  map[string][]gramPosting
}

func newRefNgram(rule Rule, arity int) *refNgram {
	if arity < 2 {
		arity = 2
	}
	m := &refNgram{rule: rule, arity: arity, pad: strings.Repeat(" ", arity-1), grams: make(map[string][]gramPosting)}
	byText := make(map[string]int)
	for i, keyword := range rule.Keywords {
		text := refNormKeyword(rule, keyword)
		if entry, ok := byText[text]; ok {
			m.corpus[entry].keywords = append(m.corpus[entry].keywords, i)
			continue
		}
		entry := len(m.corpus)
		byText[text] = entry
		padded := m.pad + text + m.pad
		m.corpus = append(m.corpus, ngramEntry{text: text, length: utf8.RuneCountInString(padded), keywords: []int{i}})
		for _, gram := range countGrams(padded, arity) {
			m.grams[gram.text] = append(m.grams[gram.text], gramPosting{entry: entry, count: gram.count})
		}
	}
	return m
}

func (m *refNgram) search(query string, same []int) []ngramResult {
	padded := m.pad + query + m.pad
	length := utf8.RuneCountInString(padded)
	grams := countGrams(padded, m.arity)
	var touched []int
	for _, gram := range grams {
		for _, posting := range m.grams[gram.text] {
			if same[posting.entry] == 0 {
				touched = append(touched, posting.entry)
			}
			same[posting.entry] += min(gram.count, posting.count)
		}
	}
	sort.Ints(touched)
	var results []ngramResult
	for _, entry := range touched {
		shared := same[entry]
		same[entry] = 0
		all := 0
		if length >= m.arity && m.corpus[entry].length >= m.arity {
			all = length + m.corpus[entry].length - 2*m.arity + 2 - shared
		}
		if similarity := ngramSimilarity(shared, all); similarity >= m.rule.Threshold {
			results = append(results, ngramResult{entry: entry, similarity: similarity})
		}
	}
	sort.SliceStable(results, func(i, j int) bool { return results[i].similarity > results[j].similarity })
	if len(results) > ngramResultLimit {
		results = results[:ngramResultLimit]
	}
	return results
}

func (m *refNgram) match(raw string) (Match, bool) {
	input := raw
	if !m.rule.CaseSensitive {
		input = refToLowerRust(raw)
	}
	keywords := m.rule.Keywords
	same := make([]int, len(m.corpus))
	matched := make([]bool, len(keywords))
	var found []string
	var similarities []float32
	collect := func(results []ngramResult) {
		for _, result := range results {
			for _, i := range m.corpus[result.entry].keywords {
				if !matched[i] {
					matched[i] = true
					found = append(found, keywords[i])
					similarities = append(similarities, result.similarity)
				}
			}
		}
	}
	for _, word := range refSplitNgramWords(input) {
		collect(m.search(word, same))
	}
	if len(found) < len(keywords) {
		collect(m.search(input, same))
	}
	return m.rule.decide(found, similarities)
}

func refNormKeyword(rule Rule, keyword string) string {
	if rule.CaseSensitive {
		return keyword
	}
	return refToLowerRust(keyword)
}

func refToLowerRust(s string) string {
	var out strings.Builder
	out.Grow(len(s))
	for i, r := range s {
		switch r {
		case 'İ':
			out.WriteString("i\u0307")
		case 'Σ':
			if finalSigma(s, i) {
				out.WriteRune('ς')
			} else {
				out.WriteRune('σ')
			}
		default:
			out.WriteRune(unicode.ToLower(r))
		}
	}
	return out.String()
}

func refTokenize(text string) []string {
	normalized := strings.ToLower(deunicode.Transliterate(text))
	var words []string
	forEachASCIIWord(normalized, func(w string) {
		if _, stop := englishStopWords[w]; !stop {
			words = append(words, stemEnglish(w))
		}
	})
	return words
}

func refSplitNgramWords(s string) []string {
	var words []string
	start := -1
	for i, r := range s {
		if isAlphanumericRust(r) || r == '_' || r == '-' {
			if start < 0 {
				start = i
			}
		} else if start >= 0 {
			words = append(words, s[start:i])
			start = -1
		}
	}
	if start >= 0 {
		words = append(words, s[start:])
	}
	return words
}

func assertMatchBitExact(t *testing.T, label string, got Match, gotOK bool, want Match, wantOK bool) {
	t.Helper()
	if gotOK != wantOK {
		t.Fatalf("%s: matched=%v, want %v (got=%+v want=%+v)", label, gotOK, wantOK, got, want)
	}
	if !gotOK {
		return
	}
	if got.MatchCount != want.MatchCount || got.TotalKeywords != want.TotalKeywords {
		t.Fatalf("%s: counts=(%d/%d), want (%d/%d)", label, got.MatchCount, got.TotalKeywords, want.MatchCount, want.TotalKeywords)
	}
	if len(got.Keywords) != len(want.Keywords) || len(got.Scores) != len(want.Scores) {
		t.Fatalf("%s: len=(%d,%d), want (%d,%d)", label, len(got.Keywords), len(got.Scores), len(want.Keywords), len(want.Scores))
	}
	for i := range want.Keywords {
		if got.Keywords[i] != want.Keywords[i] {
			t.Fatalf("%s: keyword[%d]=%q, want %q (got=%v want=%v)", label, i, got.Keywords[i], want.Keywords[i], got.Keywords, want.Keywords)
		}
		if math.Float32bits(got.Scores[i]) != math.Float32bits(want.Scores[i]) {
			t.Fatalf("%s: score[%d]=%.9g (0x%08x), want %.9g (0x%08x)", label, i, got.Scores[i], math.Float32bits(got.Scores[i]), want.Scores[i], math.Float32bits(want.Scores[i]))
		}
	}
}

func TestNgramLengthBoundsSoundness(t *testing.T) {
	thresholds := []float32{
		-0.5, 0, 1e-6, 0.01, 0.25, 0.4, 0.5, 0.75, 0.9, 0.99,
		0.9999, 1.0, math.Nextafter32(1, 2), 1.0001, 2.0, float32(math.NaN()),
	}
	for _, arity := range []int{2, 3, 4} {
		for entryLen := arity; entryLen <= 80; entryLen++ {
			ne := entryLen - arity + 1
			for _, thr := range thresholds {
				minL, maxL := ngramLengthBounds(entryLen, arity, thr)
				for queryLen := arity; queryLen <= 80; queryLen++ {
					nq := queryLen - arity + 1
					maxShared := min(nq, ne)
					all := nq + ne - maxShared
					maxSim := ngramSimilarity(maxShared, all)
					if maxSim >= thr {
						if queryLen < minL || queryLen > maxL {
							t.Fatalf("arity=%d entryLen=%d queryLen=%d thr=%g: maxSim=%g >= thr but queryLen outside [%d, %d]",
								arity, entryLen, queryLen, thr, maxSim, minL, maxL)
						}
					}
				}
			}
		}
	}
}

func TestBM25AndNgramEquivalenceEdgeCases(t *testing.T) {
	rules := []Rule{
		{Name: "empty-kw", Operator: "OR", Keywords: []string{""}, Threshold: 0.0},
		{Name: "dup-kw-or", Operator: "OR", Keywords: []string{"router", "Router", "cache", "router"}, Threshold: 0.4},
		{Name: "multi-term-interleaved", Operator: "OR", Keywords: []string{"alpha beta gamma", "beta delta", "gamma alpha"}, Threshold: 0.1},
		{Name: "single-term-and", Operator: "AND", Keywords: []string{"latency"}, Threshold: 0.05},
		{Name: "nor-match", Operator: "NOR", Keywords: []string{"forbidden", "blocked"}, Threshold: 0.5},
		{Name: "case-sensitive", Operator: "OR", Keywords: []string{"CUDA", "Triton", "vLLM"}, Threshold: 0.35, CaseSensitive: true},
		{Name: "unicode-sigma-dotted", Operator: "OR", Keywords: []string{"İstanbul", "ΟΣΟΣ", "路由", "kv_cache-v2"}, Threshold: 0.3},
		{Name: "over-limit-12", Operator: "OR", Keywords: []string{
			"alpha01", "alpha02", "alpha03", "alpha04", "alpha05", "alpha06",
			"alpha07", "alpha08", "alpha09", "alpha10", "alpha11", "alpha12",
		}, Threshold: 0.25},
		{Name: "full-text-phrase", Operator: "OR", Keywords: []string{"semantic router cache", "prompt compression"}, Threshold: 0.45},
		{Name: "impossible-threshold", Operator: "NOR", Keywords: []string{"anything"}, Threshold: 1.5},
		{Name: "zero-threshold", Operator: "OR", Keywords: []string{"abc", "def"}, Threshold: 0.0},
	}

	inputs := []string{
		"",
		"   ... --- !!!   ",
		"the and of to in a is",
		"alpha beta gamma alpha delta beta gamma alpha",
		"latency",
		"latency latency latency latency latency latency latency latency latency",
		"CUDA and triton and vllm on Linux\x7fwith\xffinvalid",
		"İstanbul ΟΣΟΣ ΟΣΣ 路由 kv_cache-v2",
		"alpha01 alpha07 alpha12 alpha00",
		"semantic router cache",
		"semantic router cache with extra words before and after",
		strings.Repeat("alpha beta gamma delta epsilon zeta eta theta ", 40),
		"short prompt with 4 tokens",
	}

	arities := []int{2, 3, 4}

	for _, rule := range rules {
		optBM25, err := NewBM25(rule)
		if err != nil {
			t.Fatalf("NewBM25(%s): %v", rule.Name, err)
		}
		refB := newRefBM25(rule)

		optNgrams := make([]*Ngram, len(arities))
		refNgrams := make([]*refNgram, len(arities))
		for ai, arity := range arities {
			ng, err := NewNgram(rule, arity)
			if err != nil {
				t.Fatalf("NewNgram(%s, %d): %v", rule.Name, arity, err)
			}
			optNgrams[ai] = ng
			refNgrams[ai] = newRefNgram(rule, arity)
		}

		for ii, raw := range inputs {
			text := NewText(raw)
			gotB, gotBOK := optBM25.Match(text)
			wantB, wantBOK := refB.match(raw)
			assertMatchBitExact(t, rule.Name+"/bm25/input", gotB, gotBOK, wantB, wantBOK)

			for ai, arity := range arities {
				gotN, gotNOK := optNgrams[ai].Match(text)
				wantN, wantNOK := refNgrams[ai].match(raw)
				label := rule.Name + "/ngram"
				_ = ii
				_ = arity
				assertMatchBitExact(t, label, gotN, gotNOK, wantN, wantNOK)
			}
		}
	}
}

func TestBM25AndNgramEquivalenceRandomized(t *testing.T) {
	rng := rand.New(rand.NewPCG(20261223, 42))
	vocab := []string{
		"router", "routing", "routed", "cache", "caching", "cached",
		"latency", "prompt", "compress", "compression", "semantic",
		"token", "tokens", "tokenized", "kernel", "triton", "cuda",
		"kv_cache", "foo-bar", "İzmir", "ΟΣΟΣ", "模型", "推理", "the", "and",
		"alpha", "beta", "gamma", "delta", "a1b2", "x", "yy",
	}
	operators := []string{"OR", "AND", "NOR"}

	for trial := 0; trial < 200; trial++ {
		nKW := 1 + rng.IntN(14)
		keywords := make([]string, nKW)
		for k := range keywords {
			words := 1 + rng.IntN(3)
			parts := make([]string, words)
			for w := range parts {
				parts[w] = vocab[rng.IntN(len(vocab))]
			}
			keywords[k] = strings.Join(parts, " ")
		}
		rule := Rule{
			Name:          "rand",
			Operator:      operators[rng.IntN(len(operators))],
			Keywords:      keywords,
			Threshold:     float32(rng.IntN(11)) * 0.1,
			CaseSensitive: rng.IntN(2) == 1,
		}
		optB, err := NewBM25(rule)
		if err != nil {
			t.Fatal(err)
		}
		refB := newRefBM25(rule)
		arity := 2 + rng.IntN(3)
		optN, err := NewNgram(rule, arity)
		if err != nil {
			t.Fatal(err)
		}
		refN := newRefNgram(rule, arity)

		nWords := rng.IntN(35)
		parts := make([]string, nWords)
		for w := range parts {
			parts[w] = vocab[rng.IntN(len(vocab))]
		}
		raw := strings.Join(parts, " ")
		text := NewText(raw)

		gotB, gotBOK := optB.Match(text)
		wantB, wantBOK := refB.match(raw)
		assertMatchBitExact(t, "rand/bm25", gotB, gotBOK, wantB, wantBOK)

		gotN, gotNOK := optN.Match(text)
		wantN, wantNOK := refN.match(raw)
		assertMatchBitExact(t, "rand/ngram", gotN, gotNOK, wantN, wantNOK)
	}
}
