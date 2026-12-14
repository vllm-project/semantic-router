package memory

import "strings"

type factAnchor struct {
	subject  string
	pair     wordPair
	location bool
}

// factAnchors binds a lexical match to the speaker or to the thing the
// speaker changed. In a location statement the place is the value, not an
// anchor: "I live in Boston" and "I work in Boston" describe different facts.
func factAnchors(words []string, subject string) []factAnchor {
	if subject == "" {
		return nil
	}
	activity := userActivity(words)
	if activity.complement == "place" || activity.complement == "kind of place" {
		return []factAnchor{{subject: subject, pair: wordPair{activity.verb, activity.complement}, location: true}}
	}
	pairs := anchorPairs(words)
	anchors := make([]factAnchor, len(pairs))
	for i, pair := range pairs {
		anchors[i] = factAnchor{subject: subject, pair: pair}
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
	verb, complement string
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
		return activityPredicate{words[j], complement}
	}
	return activityPredicate{}
}
