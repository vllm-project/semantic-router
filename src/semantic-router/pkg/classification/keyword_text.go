package classification

import (
	"strings"
	"unicode"
	"unicode/utf8"
)

// keywordBoundaryMatch reports whether the text between start and end is a
// word of its own: no letter or digit of a spaced script touches it. Scripts
// written without spaces between words never join a word, so their letters do
// not block a neighbor.
func keywordBoundaryMatch(text string, start int, end int) bool {
	if start > 0 && isBoundaryBlockingRune(baseRuneBefore(text, start)) {
		return false
	}
	if end < len(text) && isBoundaryBlockingRune(runeAfterIgnorableMarks(text, end)) {
		return false
	}
	return true
}

// A combining mark belongs to the letter before it, so it joins a word as
// that letter does: Hindi "कम" is not a word of "कमी".
func isBoundaryBlockingRune(r rune) bool {
	return unicode.IsDigit(r) || ((unicode.IsLetter(r) || unicode.IsMark(r)) && !isUnspacedScript(r))
}

// baseRuneBefore returns the character that ends just before pos, looking past
// any combining marks and variation selectors to the base they attach to:
// before "urgent" in "\u26A0\uFE0Furgent" that is the warning sign, not the
// selector. A run of marks at the start of text returns its first mark.
func baseRuneBefore(text string, pos int) rune {
	r, size := utf8.DecodeLastRuneInString(text[:pos])
	for unicode.IsMark(r) && pos-size > 0 {
		prev, prevSize := utf8.DecodeLastRuneInString(text[:pos-size])
		pos -= size
		r, size = prev, prevSize
	}
	return r
}

// runeAfterIgnorableMarks returns the rune at pos, first skipping marks that
// do not change the letter they follow. Any other mark is returned as is, so
// a match ending before it still fails: "cafe" is not a word of "cafe\u0301".
func runeAfterIgnorableMarks(text string, pos int) rune {
	for pos < len(text) {
		r, size := utf8.DecodeRuneInString(text[pos:])
		if !isIgnorableMark(r) {
			return r
		}
		pos += size
	}
	return ' '
}

// isIgnorableMark reports marks that only change how the character before them
// is shown or read aloud: variation selectors, and Arabic harakat (U+064B to
// U+0652), which are usually left out of writing, so "شكراً" is the word "شكرا".
// Maddah and hamza (U+0653 to U+0655) change the letter: a decomposed "بدأ" is
// not the word "بدا".
func isIgnorableMark(r rune) bool {
	return unicode.Is(unicode.Variation_Selector, r) || (r >= '\u064B' && r <= '\u0652') || r == '\u0670'
}

// Khmer coeng and Myanmar virama are stored before the consonant they stack
// onto, so a keyword starting right after one would split that cluster.
const (
	khmerCoeng    = '\u17D2'
	myanmarVirama = '\u1039'
)

// Thai and Lao vowels written after their consonant that are letters, not
// combining marks: Thai SARA A, SARA AA, SARA AM and LAKKHANGYAO, and Lao A,
// AA, AM and SEMIVOWEL SIGN NYO. A keyword ending right before one would leave
// that vowel behind.
const followingVowels = "\u0E30\u0E32\u0E33\u0E45\u0EB0\u0EB2\u0EB3\u0EBD"

// keywordSyllableMatch reports whether a match of a keyword in an unspaced
// syllabic script counts. No edge may split a cluster: the match must not end
// before a combining mark, nor start after a preposed vowel or a stacking sign
// that belongs to the next consonant. Each edge also follows the rune of the
// keyword at that edge: a Thai or Lao edge must not end before a following
// vowel; a Latin letter, a digit or another spaced-script edge must be a word
// edge, as for a spaced-script keyword; a CJK edge has no further check.
func keywordSyllableMatch(text string, start, end int) bool {
	first, _ := utf8.DecodeRuneInString(text[start:end])
	last, _ := utf8.DecodeLastRuneInString(text[start:end])
	return keywordStartMatch(text, start, first) && keywordEndMatch(text, end, last)
}

func keywordStartMatch(text string, start int, first rune) bool {
	if start == 0 {
		return true
	}
	prev, _ := utf8.DecodeLastRuneInString(text[:start])
	if unicode.Is(unicode.Logical_Order_Exception, prev) || prev == khmerCoeng || prev == myanmarVirama {
		return false
	}
	if isCJK(first) || isSyllabicScript(first) {
		return true
	}
	return prev != '_' && !isBoundaryBlockingRune(baseRuneBefore(text, start))
}

func keywordEndMatch(text string, end int, last rune) bool {
	if end == len(text) {
		return true
	}
	next, _ := utf8.DecodeRuneInString(text[end:])
	if unicode.In(next, unicode.Mn, unicode.Mc) {
		return false
	}
	if isCJK(last) {
		return true
	}
	if isSyllabicScript(last) {
		return !strings.ContainsRune(followingVowels, next)
	}
	return next != '_' && !isBoundaryBlockingRune(next)
}

func containsUnspacedScript(text string) bool {
	for _, r := range text {
		if isUnspacedScript(r) {
			return true
		}
	}
	return false
}

func containsSyllabicScript(text string) bool {
	for _, r := range text {
		if isSyllabicScript(r) {
			return true
		}
	}
	return false
}

func isCJK(r rune) bool {
	return unicode.Is(unicode.Han, r) ||
		unicode.Is(unicode.Hiragana, r) ||
		unicode.Is(unicode.Katakana, r) ||
		unicode.Is(unicode.Hangul, r)
}

// isUnspacedScript reports runes of scripts written without spaces between
// words. isCJK stays separate because it also drives the signal-window budget.
func isUnspacedScript(r rune) bool {
	return isCJK(r) || isSyllabicScript(r)
}

// isSyllabicScript reports letters and marks of the unspaced syllabic scripts.
// Their digits are excluded so a digit or identifier keyword keeps word
// boundaries.
func isSyllabicScript(r rune) bool {
	return (unicode.IsLetter(r) || unicode.IsMark(r)) &&
		unicode.In(r, unicode.Thai, unicode.Lao, unicode.Khmer, unicode.Myanmar)
}
