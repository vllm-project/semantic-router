package classification

import (
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// The word-boundary checks look past combining marks to the base character, so
// an optional Arabic haraka on the last letter and an emoji variation selector
// before the keyword leave the match alone.
func TestKeywordClassifierLiteralBoundariesIgnorableMarks(t *testing.T) {
	for _, tc := range []struct {
		word, text string
		match      bool
	}{
		{"شكرا", "شكراً جزيلاً", true},
		{"شكرا", "قال شكراً", true},
		{"شكرا", "شكرا جزيلا", true},
		{"كتاب", "الْكتاب", false},
		{"كتاب", "الكتاب", false},
		{"urgent", "\u26A0urgent", true},
		{"urgent", "\u26A0\uFE0Furgent", true},
		{"urgent", "\u26A0\uFE0Eurgent", true},
		{"urgent", "nonurgent", false},
	} {
		t.Run(tc.word+"/"+tc.text, func(t *testing.T) {
			assertKeywordMatch(t, tc.word, tc.text, tc.match)
		})
	}
}

// A combining mark belongs to the letter before it, so a literal keyword in a
// spaced script must not match a word that only shares its base letters:
// Hindi "कम" (less) is not a word of "कमी" (shortage) or "कीमत" (price), and
// "cafe" is not a word of a decomposed "café".
func TestKeywordClassifierLiteralBoundariesCombiningMarks(t *testing.T) {
	for _, tc := range []struct {
		word, text string
		match      bool
	}{
		{"कम", "पानी की कमी है", false},
		{"मत", "इसकी कीमत क्या है", false},
		{"cafe", "a cafe\u0301 nearby", false},
		{"cafe\u0301", "a cafe\u0301 nearby", true},
		{"بدا", "بدا\u0654 العمل", false},
		{"بدا\u0654", "بدا\u0654 العمل", true},
		{"कम", "यह कम है", true},
		{"कमी", "पानी की कमी है", true},
		{"कीमत", "इसकी कीमत क्या है", true},
	} {
		t.Run(tc.word+"/"+tc.text, func(t *testing.T) {
			assertKeywordMatch(t, tc.word, tc.text, tc.match)
		})
	}
}

func assertKeywordMatch(t *testing.T, word, text string, want bool) {
	t.Helper()
	c, err := NewKeywordClassifier([]config.KeywordRule{{Name: "selected", Operator: "OR", Keywords: []string{word}}})
	if err != nil {
		t.Fatal(err)
	}
	name, _, err := c.Classify(text)
	if err != nil {
		t.Fatal(err)
	}
	if got := name == "selected"; got != want {
		t.Errorf("keyword %q in %q: matched = %v, want %v", word, text, got, want)
	}
}
