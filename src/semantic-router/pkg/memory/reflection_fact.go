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
		if !activity.negated {
			anchors = append(anchors, key)
		}
		if activity.place != "" {
			key.value = activity.place
			anchors = append(anchors, key)
		}
		return anchors
	}
	if activity.negated && activity.verb == "work" && activity.complement == "as" {
		return roleValues(words, subject, activity) // never match a denial on "work/as" alone
	}
	pairs := anchorPairs(words)
	anchors := make([]factAnchor, 0, len(pairs)+2)
	for _, pair := range pairs {
		anchors = append(anchors, factAnchor{subject: subject, pair: pair})
	}
	anchors = append(anchors, roleValues(words, subject, activity)...)
	// "My dog Biscuit is a Boston terrier" supplies an entity and its value;
	// "My dog Biscuit weighs 12 kg" does not assert the same property.
	if ownsSubject(subject) && len(words) >= 4 && subject == words[0]+" "+words[1] {
		if is := slices.Index(words[2:], "is"); is >= 0 {
			is += 2
			if key, ok := ownedValue(words[:is], words[is+1:]); ok {
				anchors = append(anchors, key)
			}
		}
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
	if subject == "" {
		return nil
	}
	from, to := slices.Index(words, "from"), slices.Index(words, "to")
	if ownsSubject(subject) && from >= 0 && to > from+1 && to+1 < len(words) {
		owner := slices.IndexFunc(words[:from], func(w string) bool { return w == "my" || w == "our" })
		if owner >= 0 {
			entity := words[owner:from]
			// An explicit old value is the match, never the entity alone.
			if key, ok := ownedValue(entity, words[from+1:to]); ok {
				return []factAnchor{key}
			}
			return nil
		}
	}
	return factAnchors(withoutNewValue(words), subject)
}

func ownsSubject(subject string) bool {
	return strings.HasPrefix(subject, "my ") || strings.HasPrefix(subject, "our ")
}

func ownedValue(entity, description []string) (factAnchor, bool) {
	if len(description) > 0 && (description[0] == "a" || description[0] == "an") {
		description = description[1:]
	}
	if len(entity) < 2 || len(description) == 0 {
		return factAnchor{}, false
	}
	return factAnchor{subject: strings.Join(entity, " "), value: strings.Join(description, " ")}, true
}

// A statement about a role at a particular site also establishes the role.
// In the other direction a denial qualified by a site excludes only that site.
func roleValues(words []string, subject string, activity activityPredicate) []factAnchor {
	if activity.verb != "work" || activity.complement != "as" {
		return nil
	}
	value := withoutTimeSuffix(words[activity.verbIndex+2:])
	if len(value) > 0 && (value[0] == "a" || value[0] == "an") {
		value = value[1:]
	}
	if len(value) == 0 {
		return nil
	}
	key := factAnchor{subject: subject, pair: wordPair{"work", "as"}, value: strings.Join(value, " ")}
	if stop := slices.IndexFunc(value, func(w string) bool { return placeWords[w] }); !activity.negated && stop > 0 {
		role := key
		role.value = strings.Join(value[:stop], " ")
		return []factAnchor{key, role}
	}
	return []factAnchor{key}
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
	verbIndex               int
	negated                 bool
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
		negated := false
		for j < len(words) && (leadsVerb(words[j]) || words[j] == "no" || words[j] == "do" || words[j] == "currently") {
			negated = negated || words[j] == "no" || negations[words[j]]
			j++
		}
		if j >= len(words) || !elidedSubjectVerbs[words[j]] {
			continue
		}
		complement := complementOf(words[j+1:])
		if complement == "place" && j+2 < len(words) && (words[j+2] == "a" || words[j+2] == "an") {
			complement = "kind of place"
		}
		activity := activityPredicate{verb: words[j], complement: complement, verbIndex: j, negated: negated}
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
	words = withoutTimeSuffix(words)
	if len(words) <= 1 {
		return ""
	}
	return strings.Join(words, " ")
}

func withoutTimeSuffix(words []string) []string {
	n := len(words)
	switch {
	case n >= 2 && words[n-2] == "any" && words[n-1] == "more":
		return words[:n-2]
	case n > 0 && (words[n-1] == "now" || words[n-1] == "anymore"):
		return words[:n-1]
	}
	return words
}
