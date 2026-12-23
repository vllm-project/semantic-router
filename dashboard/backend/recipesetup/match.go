package recipesetup

import (
	"regexp"
	"strings"
)

// releaseSuffix is a dated or tagged release of a model name that a source
// may list or answer with: a snapshot (-2024-08-06, -20250929, @20240620) or
// the latest tag (:latest, -latest).
var releaseSuffix = regexp.MustCompile(`(-\d{4}-\d{2}-\d{2}|[-@]\d{8}|[-:]latest)$`)

func canonicalModelName(name string) string {
	name = strings.TrimPrefix(strings.ToLower(strings.TrimSpace(name)), "models/")
	for {
		trimmed := releaseSuffix.ReplaceAllString(name, "")
		if trimmed == name {
			return name
		}
		name = trimmed
	}
}

// SameModel reports whether two names are one model as sources spell it:
// equal but for case, a dated or tagged release, or a namespace only one of
// them carries (openai/gpt-4o and gpt-4o).
func SameModel(a, b string) bool {
	left, right := canonicalModelName(a), canonicalModelName(b)
	if left == "" || right == "" {
		return false
	}
	if left == right {
		return true
	}
	leftCut := strings.LastIndex(left, "/")
	rightCut := strings.LastIndex(right, "/")
	if (leftCut < 0) == (rightCut < 0) {
		return false
	}
	return left[leftCut+1:] == right[rightCut+1:]
}

// ListedAs returns the id a source's model list carries a model under.
func ListedAs(models []string, name string) (string, bool) {
	for _, listed := range models {
		if listed == name {
			return listed, true
		}
	}
	for _, listed := range models {
		if SameModel(listed, name) {
			return listed, true
		}
	}
	return "", false
}

// Listing says whether a source lists a model.
type Listing string

const (
	// ListingListed: the source's model list has it.
	ListingListed Listing = "listed"
	// ListingNotListed: the source lists its models, and this isn't one.
	ListingNotListed Listing = "not_listed"
	// ListingUnknown: the source gave no model list to compare with.
	ListingUnknown Listing = "unknown"
)

// ListingOf says whether a connection lists a model.
func ListingOf(connection Connection, model string) Listing {
	if len(connection.Models) == 0 {
		return ListingUnknown
	}
	if _, ok := ListedAs(connection.Models, model); ok {
		return ListingListed
	}
	return ListingNotListed
}

// OtherAnswerer is the model a test reply says answered when it isn't the one
// asked for: the reply's model field, else the x-vsr-selected-model header.
func OtherAnswerer(test TestResult, asked string) (string, bool) {
	for _, name := range []string{test.ReplyModel, test.SelectedModel} {
		if strings.TrimSpace(name) != "" && !SameModel(name, asked) {
			return name, true
		}
	}
	return "", false
}

// AnsweredAsAsked reports a test reply that names the model asked for, and
// no other.
func AnsweredAsAsked(test TestResult, asked string) bool {
	if _, other := OtherAnswerer(test, asked); other {
		return false
	}
	return strings.TrimSpace(test.ReplyModel) != "" || strings.TrimSpace(test.SelectedModel) != ""
}
