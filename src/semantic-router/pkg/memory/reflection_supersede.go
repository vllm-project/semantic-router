package memory

import (
	"regexp"
	"slices"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

// Similarity alone can't tell a correction from a second, still-true fact about
// the same subject (https://github.com/vllm-project/semantic-router/issues/4161),
// so a turn supersedes an older one only when one of its sentences says the user
// changed something ("I moved", "we've switched", "I'm no longer", "I don't ...
// anymore") and the clause reporting the change shares a word pair with the
// older statement. Questions and changes made by someone else, negated,
// hypothetical or still planned don't count.
var (
	changeVerbs           = vocabulary("moved relocated changed switched raised lowered increased decreased reduced")
	firstPersonSubjects   = vocabulary("i we i've we've i'm we're")
	changeModifiers       = vocabulary("just recently finally already also actually have am are")
	tentativeMarkers      = vocabulary("if wish unless whether will would could should might may")
	subordinateMarkers    = vocabulary("while because although though whereas")
	negations             = vocabulary("not don't doesn't can't never")
	elidedSubjectVerbs    = vocabulary("work live drive study teach own rent use run manage lead stay")
	verbParticles         = vocabulary("as out up off down away back for with from to into about like over")
	placeWords            = vocabulary("in at near on by there here")
	destinationWords      = vocabulary("to into from back closer in at near on by there here")
	determiners           = vocabulary("a an the this that these those my our your his her their")
	qualifierPrepositions = vocabulary("for of")
	auxiliaries           = vocabulary("is are was were be been has have had will would can could should may might must do does did")
	functionWords         = vocabulary(`a an the this that these those some any all each every no
		and or but so if then than because while
		of to in on at for from with by as about into onto near over under after before
		since until around through during without within
		i me my mine myself you your yours we us our ours he him his she her hers it its
		they them their theirs who whom whose which what where when why how
		am is are was were be been being do does did done have has had having
		will would shall should can could may might must get got
		not yes just now still also very really too there here more most much many
		other such only own same again ever never already yet longer anymore`)
	qualifierLeads = vocabulary(`of to in on at for from with by as about into onto near next close over under
		after before since until around through during without within off across along behind beside between past
		which who whom whose where when`)
)

// vocabulary splits only on whitespace, so contractions such as "don't" stay
// whole and match statementWords. wordSet splits them into dedup text units.
func vocabulary(words string) map[string]bool {
	fields := strings.Fields(words)
	set := make(map[string]bool, len(fields))
	for _, word := range fields {
		set[word] = true
	}
	return set
}

type retrievedTurn struct {
	text        string
	statementID int
	anchors     []factAnchor
	correction  []factAnchor
	latest      *Memory // supplies the original creation time, or the window's upper bound
	dated       bool
	// Only a one-sentence, single-fact statement is hidden, since clauses such
	// as "and work as a nurse" can hold facts the correction doesn't mention.
	// A correction qualifies only when all its clauses belong to the change.
	hideable bool
}

type turnRef struct {
	memory int
	turn   int
}

type wordPair [2]string

// supersession records, for each turn of each retrieved memory, the newer
// retrieved turns that correct it.
type supersession struct {
	index      map[*RetrieveResult]int
	turns      [][]retrievedTurn
	correctors [][][]turnRef
}

// newSupersession returns nil when no retrieved turn corrects another.
func newSupersession(memories []*RetrieveResult) *supersession {
	statementIDs := make(map[string]int)
	turns := make([][]retrievedTurn, len(memories))
	correctionsByPair := make(map[factAnchor][]turnRef)
	for i, m := range memories {
		turns[i] = parseRetrievedTurns(m.Memory, statementIDs)
		for ti, turn := range turns[i] {
			ref := turnRef{memory: i, turn: ti}
			for _, pair := range turn.correction {
				refs := correctionsByPair[pair]
				if len(refs) == 0 || refs[len(refs)-1] != ref {
					correctionsByPair[pair] = append(refs, ref)
				}
			}
		}
	}
	if len(correctionsByPair) == 0 {
		return nil
	}

	dateRetrievedTurns(memories, turns)
	s := &supersession{
		index:      make(map[*RetrieveResult]int, len(memories)),
		turns:      turns,
		correctors: make([][][]turnRef, len(memories)),
	}
	found := false
	for i, m := range memories {
		s.index[m] = i
		s.correctors[i] = make([][]turnRef, len(turns[i]))
		for ti := range turns[i] {
			s.correctors[i][ti] = correctorsOf(memories, turns, correctionsByPair, turnRef{memory: i, turn: ti})
			found = found || len(s.correctors[i][ti]) != 0
		}
	}
	if !found {
		return nil
	}
	return s
}

// corrects reports whether newer corrects any turn of older.
func (s *supersession) corrects(newer *RetrieveResult, older *RetrieveResult) bool {
	if s == nil {
		return false
	}
	newerIndex, olderIndex := s.index[newer], s.index[older]
	for _, correctors := range s.correctors[olderIndex] {
		if slices.ContainsFunc(correctors, func(c turnRef) bool { return c.memory == newerIndex }) {
			return true
		}
	}
	return false
}

// hideCorrected drops each turn that a surviving injected turn corrects, so a
// turn disappears only when its correction reaches the prompt too. A session
// chunk loses only those turns, and stored records are never modified. After a
// trim, the returned set identifies results still carrying a needed correction.
func (s *supersession) hideCorrected(injected []*RetrieveResult) ([]*RetrieveResult, map[*RetrieveResult]bool) {
	if s == nil {
		return injected, nil
	}
	inPrompt := make(map[int]bool, len(injected))
	for _, m := range injected {
		inPrompt[s.index[m]] = true
	}
	var refs []turnRef
	dependents := make(map[turnRef][]turnRef)
	for _, m := range injected {
		i := s.index[m]
		for ti := range s.turns[i] {
			ref := turnRef{memory: i, turn: ti}
			refs = append(refs, ref)
			for _, c := range s.correctors[i][ti] {
				if inPrompt[c.memory] {
					dependents[c] = append(dependents[c], ref)
				}
			}
		}
	}
	// A corrector is always newer than the turn it corrects, so deciding the
	// newest turns first tells each turn which of its correctors survive.
	sort.Slice(refs, func(a, b int) bool {
		ra, rb := refs[a], refs[b]
		ta, tb := s.turns[ra.memory][ra.turn].latest.CreatedAt, s.turns[rb.memory][rb.turn].latest.CreatedAt
		if !ta.Equal(tb) {
			return ta.After(tb)
		}
		if ra.memory != rb.memory {
			return ra.memory < rb.memory
		}
		return ra.turn > rb.turn
	})
	hiddenTurns := make(map[turnRef]bool)
	hidingCorrections := make(map[turnRef][]factAnchor)
	for _, ref := range refs {
		if !s.turns[ref.memory][ref.turn].hideable {
			continue
		}
		// Hiding a correction also drops what it said about the turns it
		// corrects, so its own corrector must correct those turns directly.
		for _, corrector := range s.correctors[ref.memory][ref.turn] {
			if !inPrompt[corrector.memory] || hiddenTurns[corrector] || !s.correctsAll(corrector, dependents[ref]) {
				continue
			}
			hiddenTurns[ref] = true
			hidingCorrections[ref] = append(hidingCorrections[ref], s.turns[corrector.memory][corrector.turn].correction...)
		}
	}

	if len(hiddenTurns) == 0 {
		return injected, nil
	}
	protected := make(map[*RetrieveResult]bool)
	kept := make([]*RetrieveResult, 0, len(injected))
	for _, m := range injected {
		i := s.index[m]
		live := make([]string, 0, len(s.turns[i]))
		memoryChanged := false
		carriesCorrection := false
		for ti, turn := range s.turns[i] {
			ref := turnRef{memory: i, turn: ti}
			if hiddenTurns[ref] {
				logging.Debugf("ReflectionGate: turn %d of memory id=%s superseded", ti, m.Memory.ID)
				memoryChanged = true
				_, answer, _ := strings.Cut(turn.text, "\n"+turnAnswerPrefix)
				codec := m.Memory.turnEscapes()
				if keptAnswer := independentAssistantAnswer(codec.decode(userStatement(turn.text)), codec.decode(answer), hidingCorrections[ref]); keptAnswer != "" {
					live = append(live, turnAnswerPrefix+codec.encode(keptAnswer))
				}
				continue
			}
			carriesCorrection = carriesCorrection || len(dependents[ref]) != 0
			live = append(live, turn.text)
		}
		if len(live) == 0 {
			continue
		}
		if memoryChanged {
			trimmed := *m.Memory
			trimmed.Content = strings.Join(live, sessionTurnSeparator)
			m = &RetrieveResult{Memory: &trimmed, Score: m.Score}
		}
		if carriesCorrection {
			protected[m] = true
		}
		kept = append(kept, m)
	}
	return kept, protected
}

func independentAssistantAnswer(question, answer string, corrections []factAnchor) string {
	if strings.TrimSpace(answer) == "" {
		return ""
	}

	originalWords := statementWords(question)
	originalActivity := userActivity(originalWords)
	originalContentWords := make(map[string]bool, len(originalWords))
	for _, word := range originalWords {
		if isContentWord(word) {
			originalContentWords[word] = true
		}
	}
	originalPairs := make(map[wordPair]bool)
	for _, sentence := range statementSentences(question) {
		clauses, _ := sentenceClauses(sentence.text)
		for _, clause := range clauses {
			for _, pair := range anchorPairs(clause) {
				originalPairs[pair] = true
			}
		}
	}

	var independent []string
	for _, sentence := range answerSentences(answer) {
		if text := filterAssistantSentence(sentence, originalContentWords, originalPairs, originalActivity, corrections); text != "" {
			independent = append(independent, text)
		}
	}
	return strings.Join(independent, " ")
}

var assistantClauseSeparator = regexp.MustCompile(`(?i)\s*,\s*(?:(?:and|but)\s+)?|\s+(?:and|but)\s+`)

type assistantClause struct {
	text      string
	words     []string
	separator string
	elidedYou bool
}

func filterAssistantSentence(
	sentence statementSentence,
	originalContentWords map[string]bool,
	originalPairs map[wordPair]bool,
	originalActivity activityPredicate,
	corrections []factAnchor,
) string {
	clauses := splitAssistantClauses(sentence.text)
	keep := make([]bool, len(clauses))
	kept := 0
	var keptWords []string
	previousYou := false
	for i, clause := range clauses {
		join := strings.Trim(strings.ToLower(clause.separator), " ,\t\n\r")
		if previousYou && (join == "and" || join == "but") && elidedSubjectVerbs[clause.words[0]] &&
			(len(clause.words) == 1 || !auxiliaries[clause.words[1]]) {
			clause.words = append([]string{"you"}, clause.words...)
			clauses[i].elidedYou = true
		}
		previousYou = clause.words[0] == "you"
		activity := userActivity(clause.words)
		if !activity.differsFrom(originalActivity) &&
			restatesOriginal(clause.text, clause.words, originalContentWords, originalPairs) {
			continue
		}
		words := slices.Clone(clause.words)
		for wi, word := range words {
			switch word {
			case "you":
				words[wi] = "i"
			case "your":
				words[wi] = "my"
			}
		}
		subject, _ := factSubject(words, "i")
		answerPairs := factAnchors(words, subject)
		if slices.ContainsFunc(corrections, func(correction factAnchor) bool {
			return slices.Contains(answerPairs, correction)
		}) {
			continue
		}
		// A fragment such as "Biscuit" in "Biscuit and Luna" has no pairs of
		// its own, so only the kept text as a whole must state something.
		keep[i] = true
		kept++
		keptWords = append(keptWords, words...)
	}
	if kept == 0 || len(anchorPairs(keptWords)) == 0 {
		return ""
	}
	if kept == len(clauses) {
		text := strings.TrimSpace(sentence.text)
		if sentence.ending != 0 {
			text += string(sentence.ending)
		}
		return text
	}

	var filtered strings.Builder
	filtered.Grow(len(sentence.text) + utf8.RuneLen(sentence.ending))
	first := true
	for i, clause := range clauses {
		if !keep[i] {
			continue
		}
		text := clause.text
		if clause.elidedYou && !keep[i-1] {
			text = "you " + text
		}
		if first {
			if i > 0 {
				text = capitalizeFirstLetter(text)
			}
			first = false
		} else {
			filtered.WriteString(clause.separator)
		}
		filtered.WriteString(text)
	}
	if sentence.ending != 0 {
		filtered.WriteRune(sentence.ending)
	}
	return filtered.String()
}

func splitAssistantClauses(sentence string) []assistantClause {
	matches := assistantClauseSeparator.FindAllStringIndex(sentence, -1)
	clauses := make([]assistantClause, 0, len(matches)+1)
	start := 0
	separator := ""
	appendClause := func(end int) {
		text := strings.TrimSpace(sentence[start:end])
		words := statementWords(text)
		if len(words) > 0 {
			clauses = append(clauses, assistantClause{text: text, words: words, separator: separator})
		}
	}
	for _, match := range matches {
		if groupsDigits(sentence, match[0]) {
			continue
		}
		appendClause(match[0])
		separator = sentence[match[0]:match[1]]
		start = match[1]
	}
	appendClause(len(sentence))
	return clauses
}

// groupsDigits reports a bare comma between digits, as in "$1,200", which
// groups thousands rather than ending a clause.
func groupsDigits(sentence string, i int) bool {
	return sentence[i] == ',' && unicode.IsDigit(runeBefore(sentence, i)) && unicode.IsDigit(runeAfter(sentence, i, ','))
}

func capitalizeFirstLetter(text string) string {
	for i, r := range text {
		if !unicode.IsLetter(r) {
			continue
		}
		upper := unicode.ToUpper(r)
		if upper == r {
			return text
		}
		return text[:i] + string(upper) + text[i+utf8.RuneLen(r):]
	}
	return text
}

var secondPersonWords = vocabulary("you you're you've you'd you'll your yours yourself")

// restatesOriginal reports that an assistant clause repeats the corrected
// statement: it shares a word with it and either speaks to the user, as in
// "you live in Boston", or repeats one of its word pairs, as "welcome to
// Chicago" repeats "moved to Chicago". A clause such as "Biscuit is a Boston
// terrier" may state a separate fact, so it is kept.
func restatesOriginal(
	clauseText string,
	clause []string,
	originalContentWords map[string]bool,
	originalPairs map[wordPair]bool,
) bool {
	if namesAnotherSubject(clauseText, clause, originalContentWords) {
		return false
	}
	sharesWord := slices.ContainsFunc(clause, func(word string) bool {
		return isContentWord(word) && originalContentWords[word]
	})
	if !sharesWord {
		return false
	}
	if onlyModifiesNewNouns(clause, originalContentWords) &&
		!slices.ContainsFunc(anchorPairs(clause), func(pair wordPair) bool { return originalPairs[pair] }) {
		return false
	}
	if slices.ContainsFunc(clause, func(word string) bool { return secondPersonWords[word] }) {
		return true
	}
	return slices.ContainsFunc(anchorPairs(clause), func(pair wordPair) bool { return originalPairs[pair] })
}

// Shared place words followed by a new content word can name a different fact,
// unless the place word follows a destination preposition.
func onlyModifiesNewNouns(clause []string, originalContentWords map[string]bool) bool {
	for i, word := range clause {
		if !isContentWord(word) || !originalContentWords[word] {
			continue
		}
		if (i > 0 && destinationWords[clause[i-1]]) ||
			i+1 == len(clause) || !isContentWord(clause[i+1]) || originalContentWords[clause[i+1]] {
			return false
		}
	}
	return true
}

// namesAnotherSubject accepts an explicit name or "your <subject>" only when
// that subject is absent from the corrected statement. A pronoun alone can't
// establish another subject.
func namesAnotherSubject(clauseText string, clause []string, originalContentWords map[string]bool) bool {
	if len(clause) < 2 {
		return false
	}
	if clause[0] == "your" {
		return !originalContentWords[clause[1]]
	}
	return !originalContentWords[clause[0]] && startsWithNamedSubject(clauseText, clause)
}

func startsWithNamedSubject(clauseText string, clause []string) bool {
	if isFunctionSubject(clause[0]) || (!auxiliaries[clause[1]] && !isContentWord(clause[1])) {
		return false
	}
	for _, r := range clauseText {
		if unicode.IsLetter(r) {
			return unicode.IsUpper(r)
		}
	}
	return false
}

func isFunctionSubject(word string) bool {
	if functionWords[word] {
		return true
	}
	base, _, contracted := strings.Cut(word, "'")
	return contracted && functionWords[base]
}

func (s *supersession) correctsAll(corrector turnRef, turns []turnRef) bool {
	for _, t := range turns {
		if !slices.Contains(s.correctors[t.memory][t.turn], corrector) {
			return false
		}
	}
	return true
}

// correctorsOf returns the newer turns that correct the given turn.
func correctorsOf(
	memories []*RetrieveResult,
	turns [][]retrievedTurn,
	correctionsByPair map[factAnchor][]turnRef,
	older turnRef,
) []turnRef {
	var found []turnRef
	seenPairs := make(map[factAnchor]bool)
	checked := make(map[turnRef]bool)
	for _, pair := range turns[older.memory][older.turn].anchors {
		if seenPairs[pair] {
			continue
		}
		seenPairs[pair] = true
		for _, newer := range correctionsByPair[pair] {
			if !checked[newer] && sameFactScope(memories[newer.memory].Memory, memories[older.memory].Memory) && supersedes(turns, newer, older) {
				found = append(found, newer)
			}
			checked[newer] = true
		}
	}
	return found
}

func sameFactScope(a, b *Memory) bool {
	return a.UserID == b.UserID && a.ProjectID == b.ProjectID
}

func supersedes(turns [][]retrievedTurn, newer turnRef, older turnRef) bool {
	a, b := turns[newer.memory][newer.turn], turns[older.memory][older.turn]
	// A session chunk repeats its turns, so an identical statement is a copy, not a correction.
	if a.statementID == b.statementID {
		return false
	}
	if newer.memory == older.memory {
		return newer.turn > older.turn
	}
	if !a.dated || b.latest.CreatedAt.IsZero() {
		return false
	}
	if a.latest.CreatedAtSecondsOnly || b.latest.CreatedAtSecondsOnly {
		return a.latest.CreatedAt.Unix() > b.latest.CreatedAt.Unix()
	}
	return a.latest.CreatedAt.After(b.latest.CreatedAt)
}

// A window dates its last turn, not every turn it repeats. Date a historical
// turn only from a unique retrieved standalone copy of the complete exchange
// in the same scope. Otherwise its next dated turn is just an upper bound.
func dateRetrievedTurns(memories []*RetrieveResult, turns [][]retrievedTurn) {
	type identity struct {
		user, project, conversation, question, answer string
		hasAnswer, legacyQuestionEscape               bool
	}
	key := func(m *Memory, text string) identity {
		question, answer, hasAnswer := strings.Cut(text, "\n"+turnAnswerPrefix)
		codec := m.turnEscapes()
		// Compare the roles separately across formats. A question escape in
		// an older record could have been a literal backslash instead.
		ambiguous := codec != lineEscapes && strings.Contains(text, sessionTurnSeparator+`\`+turnQuestionPrefix)
		return identity{m.UserID, m.ProjectID, m.ConversationID, codec.decode(question), codec.decode(answer), hasAnswer, ambiguous}
	}
	originals := make(map[identity]*Memory)
	for _, result := range memories {
		m := result.Memory
		if isTurnChunk(m.Source) {
			k := key(m, m.Content)
			if _, duplicate := originals[k]; duplicate {
				originals[k] = nil
			} else {
				originals[k] = m
			}
		}
	}
	for i, result := range memories {
		m := result.Memory
		latest := m
		// Older writers truncated the window's tail at a UTF-8 boundary. At
		// that limit the last visible turn need not be the one that was saved.
		window := isTrustedWindow(m.Source) || m.Source == "session_window"
		knownTail := !window || len(m.Content) <= maxMemoryContentBytes-utf8.UTFMax
		for j := len(turns[i]) - 1; j >= 0; j-- {
			t := &turns[i][j]
			t.dated = j == len(turns[i])-1 && knownTail && !latest.CreatedAt.IsZero()
			if !t.dated && isTrustedWindow(m.Source) {
				if original := originals[key(m, t.text)]; original != nil && !original.CreatedAt.IsZero() && !original.CreatedAt.After(latest.CreatedAt) {
					latest, t.dated = original, true
				}
			}
			t.latest = latest
		}
	}
}

func parseRetrievedTurns(m *Memory, statementIDs map[string]int) []retrievedTurn {
	// A stored single turn has no turn boundaries, even where its text quotes one.
	segments := []string{m.Content}
	if !isTurnChunk(m.Source) {
		segments = splitSessionTurns(m.Content)
	}
	// Only windows written with escaped quotes have boundaries a quoted reply
	// can't forge, so turns split from any other record never correct another.
	trusted := len(segments) == 1 || isTrustedWindow(m.Source)
	turns := make([]retrievedTurn, 0, len(segments))
	for _, segment := range segments {
		turn := retrievedTurn{text: segment}
		var statement []string
		question := userStatement(segment)
		unquoted := withoutBlockquotes(question)
		sentences := statementSentences(unquoted)
		otherFacts := 0
		for _, sentence := range sentences {
			unquotedText := withoutQuotedContent(sentence.text)
			clauses, joined := sentenceClauses(unquotedText)
			var subject, speaker string
			changed := false
			for ci, clause := range clauses {
				statement = append(statement, clause...)
				if sub := slices.IndexFunc(clause, func(w string) bool { return subordinateMarkers[w] }); sub >= 0 && sub+1 < len(clause) {
					otherFacts++
					clause = clause[:sub]
					if len(clause) == 0 {
						continue
					}
				}
				subject, speaker = factSubject(clause, speaker)
				turn.anchors = append(turn.anchors, factAnchors(clause, subject)...)
				if trusted && !sentence.question && reportsCorrection(clause, changed) {
					changed = true
					turn.correction = append(turn.correction, correctionAnchors(clause, subject)...)
				} else if ci == 0 || joined[ci] || statesAnotherFact(clause) {
					otherFacts++
				}
			}
		}
		allowedOtherFacts := 1
		if len(turn.correction) > 0 {
			allowedOtherFacts = 0
		}
		turn.hideable = question == unquoted && len(sentences) == 1 && otherFacts <= allowedOtherFacts
		key := strings.Join(statement, " ")
		id, seen := statementIDs[key]
		if !seen {
			id = len(statementIDs)
			statementIDs[key] = id
		}
		turn.statementID = id
		turns = append(turns, turn)
	}
	return turns
}

// Strip quoted paragraphs before punctuation or quote marks inside them can
// affect sentence splitting. Plain continuation lines need not repeat the '>'.
func withoutBlockquotes(text string) string {
	if !strings.Contains(text, ">") {
		return text
	}
	var b strings.Builder
	quotedParagraph := false
	for line := range strings.Lines(text) {
		trimmed := strings.TrimLeft(line, " ")
		if len(line)-len(trimmed) <= 3 && strings.HasPrefix(trimmed, ">") {
			quotedParagraph = strings.TrimSpace(strings.TrimLeft(trimmed, " >")) != ""
			continue
		}
		first, _ := utf8.DecodeRuneInString(strings.TrimSpace(line))
		if quotedParagraph && isWordRune(first) {
			continue
		}
		quotedParagraph = false
		b.WriteString(line)
	}
	return b.String()
}

// After the user's own change, a later clause can say what is true now, as in
// "I moved to Denver, and I live there now", but not "and I still work there".
func reportsCorrection(clause []string, changed bool) bool {
	return reportsOwnChange(clause) ||
		(changed && slices.Contains(clause, "now") && describesUser(clause) && !reaffirms(clause) &&
			!slices.ContainsFunc(clause, func(w string) bool { return tentativeMarkers[w] }))
}

var reaffirmingWords = vocabulary("still continue continues continued remain remains remained stay stays stayed")

// reaffirms reports that a clause keeps a fact as it was, as in "I moved
// apartments, and I still work as a nurse now" or "and I continue to work as a
// nurse now". Saying a fact still holds reports no change, so the clause neither
// anchors a correction nor rides out with the turn that reports one.
func reaffirms(clause []string) bool {
	for _, word := range clause {
		if reaffirmingWords[word] {
			return true
		}
	}
	return false
}

// statesAnotherFact treats a comma clause as its own fact, as in "my dog is
// Biscuit" or "I'm married", unless it is the single word that can't state one
// ("Massachusetts") or it qualifies the clause before it ("near the Charles
// River", "which I love").
func statesAnotherFact(clause []string) bool {
	return len(clause) >= 2 && !qualifierLeads[clause[0]]
}

// withoutNewValue cuts a change clause at its destination. "Moved to Denver"
// names the new value, which older facts about Denver share without being
// corrected.
func withoutNewValue(clause []string) []string {
	for i, word := range clause {
		if !changeVerbs[word] || !endsWithOwnSubject(clause[:i]) {
			continue
		}
		for j := i + 1; j < len(clause); j++ {
			if destinationWords[clause[j]] {
				return clause[:j]
			}
		}
		break
	}
	return clause
}

// describesUser accepts a clause whose subject is the user, either named or
// left out before a verb such as "work" in "and now work as a paramedic".
func describesUser(clause []string) bool {
	if firstPersonSubjects[clause[0]] {
		return true
	}
	if clause[0] != "now" || len(clause) < 2 {
		return false
	}
	if firstPersonSubjects[clause[1]] {
		return true
	}
	// "now work is closer" uses "work" as a noun.
	return elidedSubjectVerbs[clause[1]] && (len(clause) == 2 || !auxiliaries[clause[2]])
}

// A turn boundary includes the next turn's question prefix, so a "---" line
// inside a message, as in multi-document YAML, doesn't split that turn.
func splitSessionTurns(content string) []string {
	segments := strings.Split(content, sessionTurnSeparator+turnQuestionPrefix)
	for i := 1; i < len(segments); i++ {
		segments[i] = turnQuestionPrefix + segments[i]
	}
	return segments
}

// userStatement returns the user's half of a stored turn, or the whole text
// for memories written in another format.
func userStatement(turn string) string {
	if strings.HasPrefix(turn, turnAnswerPrefix) {
		return ""
	}
	question, found := strings.CutPrefix(turn, turnQuestionPrefix)
	if !found {
		return turn
	}
	question, _, _ = strings.Cut(question, "\n"+turnAnswerPrefix)
	return question
}

type statementSentence struct {
	text     string
	question bool
	ending   rune
}

// quoteTracker shares quote state between sentence splitting and quote
// stripping. Straight and curly single quotes inside words are apostrophes,
// not quote boundaries. A straight quote opens a span only before a word,
// so a trailing plural possessive outside a span stays literal. Curly
// quotes have distinct opening and closing marks.
type quoteTracker struct {
	inDouble, inSmart, inSmartSingle, inSingle, inBacktick bool
}

func (q *quoteTracker) inQuote() bool {
	return q.inDouble || q.inSmart || q.inSmartSingle || q.inSingle || q.inBacktick
}

// advance updates quote state for rune r at byte offset i of s and reports
// whether r is itself a quote mark, which callers drop rather than keep as text.
func (q *quoteTracker) advance(s string, i int, r rune) bool {
	switch r {
	case '"':
		q.inDouble = !q.inDouble
		return true
	case '“':
		q.inSmart = true
		return true
	case '”':
		q.inSmart = false
		return true
	case '‘':
		q.inSmartSingle = true
		return true
	case '`':
		q.inBacktick = !q.inBacktick
		return true
	case '\'', '’':
		before, after := runeBefore(s, i), runeAfter(s, i, r)
		switch {
		case isWordRune(before) && isWordRune(after):
			return false
		case r == '’':
			if !q.inSmartSingle || (isWordRune(before) && closesLater(s, i, r)) {
				return false
			}
			q.inSmartSingle = false
			return true
		case q.inSingle:
			if isWordRune(before) && closesLater(s, i, r) {
				return false
			}
			q.inSingle = false
			return true
		case isWordRune(after):
			q.inSingle = true
			return true
		default:
			return false
		}
	}
	return false
}

// Only an s-ending word can take a trailing possessive apostrophe. A later
// possessive outside the quote ("'greetings'. My parents' house ...") is
// not evidence that the quote continues beyond sentence punctuation.
func closesLater(s string, i int, r rune) bool {
	if unicode.ToLower(runeBefore(s, i)) != 's' {
		return false
	}
	beforePunctuation := strings.ContainsRune(".,;:!?", runeAfter(s, i, r))
	for j, c := range s[i+utf8.RuneLen(r):] {
		k := i + utf8.RuneLen(r) + j
		before, after := runeBefore(s, k), runeAfter(s, k, c)
		switch {
		case r == '’' && c == '‘':
			return false
		case c != r || (isWordRune(before) && isWordRune(after)):
			continue
		case r == '\'' && !isWordRune(before) && isWordRune(after):
			return false
		case beforePunctuation && unicode.ToLower(before) == 's' && unicode.IsSpace(after):
			continue
		default:
			return true
		}
	}
	return false
}

// runeBefore and runeAfter return 0 (not a letter or digit) past either end
// of s; utf8.DecodeRuneInString and DecodeLastRuneInString already resolve
// an empty slice to RuneError, so no bounds check is needed here.
func runeBefore(s string, i int) rune {
	r, _ := utf8.DecodeLastRuneInString(s[:i])
	return r
}

func runeAfter(s string, i int, r rune) rune {
	next, _ := utf8.DecodeRuneInString(s[i+utf8.RuneLen(r):])
	return next
}

func isWordRune(r rune) bool {
	return unicode.IsLetter(r) || unicode.IsDigit(r)
}

func statementSentences(statement string) []statementSentence {
	return splitSentences(statement, func(before rune, after rune) bool {
		return unicode.IsDigit(before) && unicode.IsDigit(after)
	})
}

// answerSentences also keeps a period between letters or digits inside its
// sentence, as in "vetclinic.com" or "config.yaml". Generated replies put a
// space after a sentence's period, while a user may type "boston.i work" for
// two sentences.
func answerSentences(answer string) []statementSentence {
	return splitSentences(answer, func(before rune, after rune) bool {
		return isWordRune(before) && isWordRune(after)
	})
}

func splitSentences(text string, inToken func(before rune, after rune) bool) []statementSentence {
	var sentences []statementSentence
	start := 0
	var q quoteTracker
	for i, r := range text {
		q.advance(text, i, r)
		if q.inQuote() {
			continue
		}
		if r == '.' && inToken(runeBefore(text, i), runeAfter(text, i, r)) {
			continue
		}
		if r != '.' && r != '!' && r != '?' && r != ';' && r != '\n' {
			continue
		}
		if sentence := text[start:i]; strings.TrimSpace(sentence) != "" {
			sentences = append(sentences, statementSentence{text: sentence, question: r == '?', ending: r})
		}
		start = i + utf8.RuneLen(r)
	}
	if sentence := text[start:]; strings.TrimSpace(sentence) != "" {
		sentences = append(sentences, statementSentence{text: sentence})
	}
	return sentences
}

// withoutQuotedContent returns text with quoted substrings stripped, so quotes
// enclosing examples, translations or tasks don't introduce false corrections.
func withoutQuotedContent(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	var q quoteTracker
	for i, r := range s {
		if isMark := q.advance(s, i, r); isMark {
			continue
		}
		if q.inQuote() {
			continue
		}
		b.WriteRune(r)
	}
	return b.String()
}

// sentenceClauses splits a sentence at commas and at "and" or "but", and
// reports which clauses a conjunction starts.
func sentenceClauses(sentence string) ([][]string, []bool) {
	var clauses [][]string
	var joined []bool
	start := 0
	for i := 0; i <= len(sentence); i++ {
		if i < len(sentence) && (sentence[i] != ',' || groupsDigits(sentence, i)) {
			continue
		}
		part := sentence[start:i]
		start = i + 1
		var clause []string
		startsWithConjunction := false
		for _, word := range statementWords(part) {
			if word != "and" && word != "but" {
				clause = append(clause, word)
				continue
			}
			if len(clause) > 0 {
				clauses = append(clauses, clause)
				joined = append(joined, startsWithConjunction)
			}
			clause = nil
			startsWithConjunction = true
		}
		if len(clause) > 0 {
			clauses = append(clauses, clause)
			joined = append(joined, startsWithConjunction)
		}
	}
	return clauses, joined
}

func statementWords(sentence string) []string {
	sentence = strings.ReplaceAll(strings.ToLower(sentence), "’", "'")
	return strings.FieldsFunc(sentence, func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsDigit(r) && r != '\''
	})
}

func reportsOwnChange(words []string) bool {
	for i, word := range words {
		switch {
		case changeVerbs[word]:
			if endsWithOwnSubject(words[:i]) {
				return true
			}
		case word == "longer" && i > 0 && words[i-1] == "no":
			if endsWithOwnSubject(words[:i-1]) {
				return true
			}
		case word == "anymore" || (word == "more" && i > 0 && words[i-1] == "any"):
			if negatesOwnState(words[:i]) {
				return true
			}
		}
	}
	return false
}

// endsWithOwnSubject accepts "I", "we've just" or "I am" right before the
// change, so "my partner moved", "I haven't moved" and "if someday I moved"
// don't count.
func endsWithOwnSubject(before []string) bool {
	for i := len(before) - 1; i >= 0 && i >= len(before)-3; i-- {
		if firstPersonSubjects[before[i]] {
			return !slices.ContainsFunc(before[:i], isHypotheticalMarker)
		}
		if !changeModifiers[before[i]] {
			return false
		}
	}
	return false
}

func isHypotheticalMarker(word string) bool {
	return tentativeMarkers[word] || word == "had" || word == "have" || word == "has"
}

// negatesOwnState finds "I don't", "I'm not" or "I do not" earlier in the clause.
func negatesOwnState(before []string) bool {
	for i := 0; i+1 < len(before); i++ {
		if !firstPersonSubjects[before[i]] || slices.ContainsFunc(before[:i], isHypotheticalMarker) {
			continue
		}
		next := before[i+1]
		if negations[next] || ((next == "do" || next == "am" || next == "are") && i+2 < len(before) && negations[before[i+2]]) {
			return true
		}
	}
	return false
}

func anchorPairs(words []string) []wordPair {
	pairs := make([]wordPair, 0, len(words))
	previousIsContent := false
	for i, word := range words {
		isContent := isContentWord(word)
		if i > 0 && (previousIsContent || isContent) {
			// A pair with one content word also carries what decides its
			// meaning: "I work" starts both "I work out" and "I work as a nurse",
			// and "my budget" can be for a trip or for groceries.
			second := word
			switch {
			case isContent && leadsVerb(words[i-1]):
				second += " " + complementOf(words[i+1:])
			case isContent && determiners[words[i-1]]:
				second = strings.TrimSpace(word + " " + qualifierOf(words[i+1:]))
			case previousIsContent && qualifierPrepositions[word] && (i < 2 || !leadsVerb(words[i-2])):
				second = qualifierOf(words[i:])
			}
			pairs = append(pairs, wordPair{words[i-1], second})
		}
		previousIsContent = isContent
	}
	return pairs
}

// leadsVerb accepts the subject, negation or modifier right before a verb, as
// in "I work", "now work" or "no longer work".
func leadsVerb(word string) bool {
	return firstPersonSubjects[word] || negations[word] || changeModifiers[word] ||
		word == "now" || word == "longer" || word == "still"
}

// complementOf names what a verb takes from the words after it: a particle
// such as "as" or "out", a place ("in Boston", "there"), or an object.
func complementOf(rest []string) string {
	switch {
	case len(rest) == 0:
		return ""
	case placeWords[rest[0]]:
		return "place"
	case verbParticles[rest[0]]:
		return rest[0]
	default:
		return "object"
	}
}

// qualifierOf returns the "for" or "of" phrase that says which one a noun
// means, shortened to its first content word, as in "for japan".
func qualifierOf(rest []string) string {
	if len(rest) == 0 || !qualifierPrepositions[rest[0]] {
		return ""
	}
	for _, word := range rest[1:] {
		if isContentWord(word) {
			return rest[0] + " " + word
		}
	}
	return rest[0]
}

// Contractions, possessives and single letters ("don't", "children's") would
// otherwise link unrelated statements.
func isContentWord(word string) bool {
	return utf8.RuneCountInString(word) > 1 && !functionWords[word] && !changeVerbs[word] &&
		!strings.Contains(word, "'")
}
