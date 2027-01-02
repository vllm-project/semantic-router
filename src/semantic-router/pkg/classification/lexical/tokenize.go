package lexical

import (
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification/lexical/internal/deunicode"
)

// tokenize is the bm25 crate's English tokenizer: transliterate to ASCII,
// lowercase, split into Unicode words, drop NLTK English stop words and stem.
func tokenize(text string) []string {
	tokens, _ := tokenizeInternal(text)
	return tokens
}

func tokenizeInternal(text string) ([]string, int) {
	if text == "" {
		return nil, 0
	}
	normalized := asciiLower(deunicode.Transliterate(text))
	var tokens []string
	var stems map[string]string
	useCache := len(normalized) > 64
	forEachASCIIWord(normalized, func(word string) {
		if _, stop := englishStopWords[word]; stop {
			return
		}
		if tokens == nil {
			tokens = make([]string, 0, min(len(normalized)/5+1, 256))
		}
		if !useCache {
			tokens = append(tokens, stemEnglish(word))
			return
		}
		if stems == nil {
			stems = make(map[string]string, min(len(normalized)/8+1, 128))
		}
		stem, ok := stems[word]
		if !ok {
			stem = stemEnglish(word)
			stems[word] = stem
		}
		tokens = append(tokens, stem)
	})
	return tokens, len(stems)
}

func tokenizeWithCounts(text string) bm25Query {
	tokens, distinctWords := tokenizeInternal(text)
	if len(tokens) <= 8 {
		return bm25Query{tokens: tokens}
	}
	hint := distinctWords
	if hint == 0 || hint > len(tokens) {
		hint = len(tokens)
	}
	counts := make(map[string]int, hint)
	for _, token := range tokens {
		counts[token]++
	}
	return bm25Query{tokens: tokens, counts: counts}
}

func asciiLower(s string) string {
	for i := 0; i < len(s); i++ {
		if 'A' <= s[i] && s[i] <= 'Z' {
			return asciiLowerFrom(s, i)
		}
	}
	return s
}

func asciiLowerFrom(s string, firstUpper int) string {
	buf := make([]byte, len(s))
	copy(buf, s[:firstUpper])
	for i := firstUpper; i < len(s); i++ {
		c := s[i]
		if 'A' <= c && c <= 'Z' {
			c += 'a' - 'A'
		}
		buf[i] = c
	}
	return string(buf)
}

func isASCIIString(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] >= utf8.RuneSelf {
			return false
		}
	}
	return true
}

// Word-break classes of ASCII characters (Unicode Standard Annex #29).
type wordBreak uint8

const (
	wbOther wordBreak = iota
	wbCR
	wbLF
	wbNewline
	wbSpace
	wbLetter
	wbNumeric
	wbMidLetter    // :
	wbMidNum       // , ;
	wbMidNumLet    // .
	wbSingleQuote  // '
	wbExtendNumLet // _
)

var (
	asciiWordBreakTable = func() [256]wordBreak {
		var t [256]wordBreak
		for c := 'a'; c <= 'z'; c++ {
			t[c] = wbLetter
		}
		for c := 'A'; c <= 'Z'; c++ {
			t[c] = wbLetter
		}
		for c := '0'; c <= '9'; c++ {
			t[c] = wbNumeric
		}
		t['\r'] = wbCR
		t['\n'] = wbLF
		t['\v'] = wbNewline
		t['\f'] = wbNewline
		t[' '] = wbSpace
		t[':'] = wbMidLetter
		t[','] = wbMidNum
		t[';'] = wbMidNum
		t['.'] = wbMidNumLet
		t['\''] = wbSingleQuote
		t['_'] = wbExtendNumLet
		return t
	}()

	asciiNgramWordTable = func() [128]bool {
		var t [128]bool
		for c := 'a'; c <= 'z'; c++ {
			t[c] = true
		}
		for c := 'A'; c <= 'Z'; c++ {
			t[c] = true
		}
		for c := '0'; c <= '9'; c++ {
			t[c] = true
		}
		t['_'] = true
		t['-'] = true
		return t
	}()
)

func isMidLetterQ(w wordBreak) bool {
	return w == wbMidLetter || w == wbMidNumLet || w == wbSingleQuote
}

func isMidNumQ(w wordBreak) bool {
	return w == wbMidNum || w == wbMidNumLet || w == wbSingleQuote
}

// forEachASCIIWord splits ASCII text at Unicode word boundaries and calls fn
// for each segment that contains a letter or digit, as unicode-segmentation's
// unicode_words does.
func forEachASCIIWord(text string, fn func(string)) {
	n := len(text)
	if n == 0 {
		return
	}
	before := wbOther
	prev := asciiWordBreakTable[text[0]]
	hasAlnum := prev == wbLetter || prev == wbNumeric
	start := 0
	for i := 1; i < n; i++ {
		cur := asciiWordBreakTable[text[i]]
		after := wbOther
		if i+1 < n {
			after = asciiWordBreakTable[text[i+1]]
		}
		if wordBoundaryClasses(before, prev, cur, after) {
			if hasAlnum {
				fn(text[start:i])
			}
			start = i
			hasAlnum = cur == wbLetter || cur == wbNumeric
		} else if cur == wbLetter || cur == wbNumeric {
			hasAlnum = true
		}
		before = prev
		prev = cur
	}
	if hasAlnum {
		fn(text[start:n])
	}
}

// wordBoundaryClasses reports whether rules WB3 to WB999 break between prev and cur.
func wordBoundaryClasses(before, prev, cur, after wordBreak) bool {
	switch {
	case prev == wbCR && cur == wbLF: // WB3
		return false
	case prev == wbCR || prev == wbLF || prev == wbNewline, // WB3a
		cur == wbCR || cur == wbLF || cur == wbNewline: // WB3b
		return true
	case prev == wbSpace && cur == wbSpace: // WB3d
		return false
	case prev == wbLetter && cur == wbLetter: // WB5
		return false
	case prev == wbLetter && isMidLetterQ(cur) && after == wbLetter: // WB6
		return false
	case before == wbLetter && isMidLetterQ(prev) && cur == wbLetter: // WB7
		return false
	case (prev == wbNumeric || prev == wbLetter) && (cur == wbNumeric || cur == wbLetter): // WB8-WB10
		return false
	case before == wbNumeric && isMidNumQ(prev) && cur == wbNumeric: // WB11
		return false
	case prev == wbNumeric && isMidNumQ(cur) && after == wbNumeric: // WB12
		return false
	case (prev == wbLetter || prev == wbNumeric || prev == wbExtendNumLet) && cur == wbExtendNumLet: // WB13a
		return false
	case prev == wbExtendNumLet && (cur == wbLetter || cur == wbNumeric): // WB13b
		return false
	}
	return true // WB999
}

// extractUniqueNgramWords splits s into runs of characters matching
// isAlphanumericRust(r) || r == '_' || r == '-' and returns the unique words
// in first-occurrence order.
func extractUniqueNgramWords(s string) []string {
	var words []string
	var seen map[string]struct{}
	addWord := func(word string) {
		if seen != nil {
			if _, ok := seen[word]; ok {
				return
			}
			seen[word] = struct{}{}
			words = append(words, word)
			return
		}
		for _, existing := range words {
			if existing == word {
				return
			}
		}
		words = append(words, word)
		if len(words) == 16 {
			seen = make(map[string]struct{}, 32)
			for _, existing := range words {
				seen[existing] = struct{}{}
			}
		}
	}

	start := -1
	for i := 0; i < len(s); {
		b := s[i]
		if b < utf8.RuneSelf {
			if asciiNgramWordTable[b] {
				if start < 0 {
					start = i
				}
			} else if start >= 0 {
				addWord(s[start:i])
				start = -1
			}
			i++
			continue
		}
		r, size := utf8.DecodeRuneInString(s[i:])
		if isAlphanumericRust(r) {
			if start < 0 {
				start = i
			}
		} else if start >= 0 {
			addWord(s[start:i])
			start = -1
		}
		i += size
	}
	if start >= 0 {
		addWord(s[start:])
	}
	return words
}

// toLowerRust is Rust's str::to_lowercase: full lowercase mappings (İ becomes
// "i̇") and a word-final capital sigma becomes ς.
func toLowerRust(s string) string {
	firstUpper := -1
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c >= utf8.RuneSelf {
			return toLowerRustUnicode(s)
		}
		if firstUpper < 0 && 'A' <= c && c <= 'Z' {
			firstUpper = i
		}
	}
	if firstUpper < 0 {
		return s
	}
	return asciiLowerFrom(s, firstUpper)
}

func toLowerRustUnicode(s string) string {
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

// finalSigma applies the Final_Sigma condition to the Σ at byte offset i.
func finalSigma(s string, i int) bool {
	before := s[:i]
	for before != "" {
		r, size := utf8.DecodeLastRuneInString(before)
		before = before[:len(before)-size]
		if caseIgnorable(r) {
			continue
		}
		if !cased(r) {
			return false
		}
		after := s[i+len("Σ"):]
		for after != "" {
			r, size := utf8.DecodeRuneInString(after)
			after = after[size:]
			if caseIgnorable(r) {
				continue
			}
			return !cased(r)
		}
		return true
	}
	return false
}

func cased(r rune) bool {
	return unicode.In(r, unicode.Lu, unicode.Ll, unicode.Lt, unicode.Other_Lowercase, unicode.Other_Uppercase)
}

func caseIgnorable(r rune) bool {
	switch r {
	case '\'', '.', ':', '·', '\u0387', '\u055f', '\u05f4', '\u2018', '\u2019', '\u2024', '\u2027',
		'\ufe13', '\ufe52', '\ufe55', '\uff07', '\uff0e', '\uff1a':
		return true
	}
	return unicode.In(r, unicode.Mn, unicode.Me, unicode.Cf, unicode.Lm, unicode.Sk)
}

// isAlphanumericRust is Rust's char::is_alphanumeric: the Alphabetic
// property or a numeric general category.
func isAlphanumericRust(r rune) bool {
	if r < utf8.RuneSelf {
		return 'a' <= r && r <= 'z' || 'A' <= r && r <= 'Z' || '0' <= r && r <= '9'
	}
	return unicode.IsLetter(r) || unicode.IsNumber(r) || unicode.Is(unicode.Other_Alphabetic, r)
}
