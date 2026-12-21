package memory

import (
	"slices"
	"strings"
)

type factAnchor struct {
	subject  string
	pair     wordPair
	location bool
	value    string
}

// factAnchors binds a lexical match to the speaker or to the thing the
// speaker changed. A move can replace a residence; denying residence in one
// place can replace only that value, never a work location or a different city.
func factAnchors(words []string, subject string) []factAnchor {
	if subject == "" {
		return nil
	}
	activity := userActivity(words)
	if activity.complement == "place" || activity.complement == "kind of place" {
		key := factAnchor{subject: subject, pair: wordPair{activity.verb, activity.complement}, location: true}
		var anchors []factAnchor
		if !slices.Contains(words, "no") && !slices.ContainsFunc(words, func(w string) bool { return negations[w] }) {
			anchors = append(anchors, key)
		}
		if activity.place != "" {
			key.value = activity.place
			anchors = append(anchors, key)
		}
		return anchors
	}
	pairs := anchorPairs(words)
	anchors := make([]factAnchor, len(pairs))
	for i, pair := range pairs {
		anchors[i] = factAnchor{subject: subject, pair: pair}
	}
	if (subject == "i" || subject == "we") && len(words) >= 4 && words[0] == subject &&
		(words[1] == "have" || words[1] == "own") && (words[2] == "a" || words[2] == "an") {
		owner := "my "
		if subject == "we" {
			owner = "our "
		}
		noun := words[len(words)-1]
		// These breed nouns can be the object of "my dog changed from X to Y"
		// without the older statement also containing the word "dog".
		switch noun {
		case "terrier", "hound", "retriever", "beagle", "poodle":
			noun = "dog"
		}
		anchors = append(anchors, factAnchor{subject: owner + noun, value: strings.Join(words[3:], " ")})
	}
	return anchors
}

func correctionAnchors(words []string, subject string) []factAnchor {
	anchors := factAnchors(withoutNewValue(words), subject)
	// A change from X to Y names the previous value of this possession.
	// Match the whole value: another terrier, or a terrier logo, can remain.
	from, to := slices.Index(words, "from"), slices.Index(words, "to")
	if (strings.HasPrefix(subject, "my ") || strings.HasPrefix(subject, "our ")) &&
		from >= 0 && to > from+2 && to+1 < len(words) && (words[from+1] == "a" || words[from+1] == "an") {
		anchors = append(anchors, factAnchor{subject: subject, value: strings.Join(words[from+2:to], " ")})
	}
	return anchors
}

// In "I changed my job and now work as a nurse", the first clause changes
// "my job", but the subject inherited by "now work" is still "I".
func factSubject(words []string, inherited string) (subject, speaker string) {
	for i, word := range words {
		if subject == "" && (word == "my" || word == "our") && i+1 < len(words) &&
			(speaker == "" || (i > 0 && changeVerbs[words[i-1]])) {
			subject = word + " " + words[i+1]
		}
		if speaker == "" && firstPersonSubjects[word] {
			speaker, _, _ = strings.Cut(word, "'")
		}
	}
	if speaker == "" && describesUser(words) {
		speaker = inherited
	}
	if subject == "" {
		subject = speaker
	}
	return subject, speaker
}

type activityPredicate struct {
	verb, complement, place string
}

func (a activityPredicate) differsFrom(other activityPredicate) bool {
	return a.verb != "" && other.verb != "" && (a.verb != other.verb || a.complement != other.complement)
}

// userActivity identifies an explicit personal predicate, including its
// complement. An indefinite place describes the kind of setting ("in a
// hospital"), not where it is ("in Boston").
func userActivity(words []string) activityPredicate {
	for i, word := range words {
		startsPredicate := firstPersonSubjects[word] || word == "you" || (i == 0 && word == "now")
		if !startsPredicate {
			continue
		}
		j := i + 1
		for j < len(words) && (leadsVerb(words[j]) || words[j] == "no" || words[j] == "do" || words[j] == "currently") {
			j++
		}
		if j >= len(words) || !elidedSubjectVerbs[words[j]] {
			continue
		}
		complement := complementOf(words[j+1:])
		if complement == "place" && j+2 < len(words) && (words[j+2] == "a" || words[j+2] == "an") {
			complement = "kind of place"
		}
		activity := activityPredicate{verb: words[j], complement: complement}
		if complement == "place" || complement == "kind of place" {
			activity.place = namedPlace(words[j+1:])
		}
		return activity
	}
	return activityPredicate{}
}

// Keep every word of a named place, including prepositions in names such as
// "Port of Spain". A deictic "there" has no comparable value on its own.
func namedPlace(words []string) string {
	if words[0] == "here" || words[0] == "there" {
		return ""
	}
	end := len(words)
	switch {
	case end >= 2 && words[end-2] == "any" && words[end-1] == "more":
		end -= 2
	case words[end-1] == "now" || words[end-1] == "anymore":
		end--
	}
	if end <= 1 {
		return ""
	}
	return strings.Join(words[:end], " ")
}
