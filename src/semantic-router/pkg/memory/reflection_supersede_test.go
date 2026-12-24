package memory

import (
	"context"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/openai/openai-go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

var (
	bostonTurn             = formatTurnChunk("I live in Boston, near the Charles River.", "Got it, you live in Boston.")
	denverTurn             = formatTurnChunk("I just moved to Denver, and I live there now.", "Welcome to Denver!")
	nurseTurn              = formatTurnChunk("I work as a nurse at the children's hospital.", "Thanks, I'll remember you're a nurse.")
	paramedicTurn          = formatTurnChunk("I changed jobs and now work as a paramedic.", "Congratulations on the paramedic job!")
	budget4kTurn           = formatTurnChunk("My budget for the Japan trip is $4,000.", "I'll plan the Japan trip around $4,000.")
	budget6kTurn           = formatTurnChunk("I raised my budget for the Japan trip to $6,000.", "Updated, the Japan trip budget is $6,000.")
	dogTurn                = formatTurnChunk("My dog is a beagle named Biscuit.", "Biscuit the beagle, noted.")
	birthdayTurn           = formatTurnChunk("Biscuit turned three today, so I bought my dog a new toy.", "Happy birthday to Biscuit!")
	peanutsTurn            = formatTurnChunk("I'm allergic to peanuts, so keep them out of any recipe.", "Understood, no peanuts.")
	notNurseTurn           = formatTurnChunk("I no longer work as a nurse.", "Understood.")
	leftCityTurn           = formatTurnChunk("I don't live in Boston anymore.", "Thanks for letting me know.")
	contractedNotNurseTurn = formatTurnChunk("I'm no longer a nurse.", "Understood.")
	contractedMoveTurn     = formatTurnChunk("I've moved to Denver, and I live there now.", "Welcome to Denver!")
	bostonTerrierTurn      = formatTurnChunk("I live in Boston.", "Your dog Biscuit is a Boston terrier.")
	nurseAndSisterTurn     = formatTurnChunk("I work as a nurse.", "Got it, you work as a nurse. Your sister is a nurse too.")
	bostonAndParentsTurn   = formatTurnChunk("I live in Boston.", "Your parents visit often. They live in Boston too.")
	sisterNursePronounTurn = formatTurnChunk("My sister is a nurse.", "She is a nurse.")
	sisterParamedicTurn    = formatTurnChunk("I changed my sister from a nurse to a paramedic.", "Your sister is now a paramedic.")
	dogTerrierRestatedTurn = formatTurnChunk("My dog Biscuit is a Boston terrier.", "Your dog Biscuit is a Boston terrier.")
	dogBeagleTurn          = formatTurnChunk("I changed my dog Biscuit from a Boston terrier to a beagle.", "Your dog Biscuit is now a beagle.")
	budgetRestatedTurn     = formatTurnChunk("My budget for the Japan trip is 4000 dollars.", "Your budget is 4000 dollars.")
	bostonInTheFallTurn    = formatTurnChunk("I live in Boston.", "Got it, you live in Boston. Boston is lovely in the fall.")
	hopeYouLoveBostonTurn  = formatTurnChunk("I live in Boston.", "I hope you love Boston.")
	chicagoTurn            = formatTurnChunk("I moved to Chicago, and I live there now.", "Welcome to Chicago!")
	jobAndCity             = formatTurnChunk("I changed jobs and now work as a paramedic, and I live in Boston.", "Noted.")
	jobNearPark            = formatTurnChunk("I changed jobs and now work as a paramedic near Central Park.", "Congratulations!")
	leftParkTurn           = formatTurnChunk("I no longer work near Central Park.", "Noted.")
	// The reply quotes a stored session, so its "Q:" line is not the user's.
	quotedTurn                    = formatTurnChunk("What does a stored session look like?", "Like this:\n---\nQ: I moved to Denver, and I live there now")
	bostonWithAssistantFact       = formatTurnChunk("I live in Boston.", "Your dog Biscuit is a beagle.")
	bostonWithMixedAssistantFacts = formatTurnChunk(
		"I live in Boston.",
		"Your dog Biscuit is a beagle. You live in Boston.",
	)
	bostonBeforeDogTurn = formatTurnChunk(
		"I live in Boston.",
		"You live in Boston, and your dog Biscuit is a beagle.",
	)
	dogBeforeBostonTurn = formatTurnChunk(
		"I live in Boston.",
		"Your dog Biscuit is a beagle, and you live in Boston.",
	)
	aliceBostonTurn      = formatTurnChunk("I live in Boston.", "Alice lives in Boston.")
	budgetAndFlightsTurn = formatTurnChunk(
		"My budget for the Japan trip is $4,000.",
		"Your budget is $4,000, and flights from Boston start at $1,200.",
	)
	bostonAndPetsTurn    = formatTurnChunk("I live in Boston.", "You live in Boston, and Biscuit and Luna love the parks.")
	bostonAndVetSiteTurn = formatTurnChunk("I live in Boston.", "You live in Boston. Your vet's site is vetclinic.com.")
	bostonAndConfigTurn  = formatTurnChunk("I live in Boston.", "You live in Boston. Your settings live in config.yaml for now.")
	// Long enough that the correction is a near-duplicate for the default dedup threshold.
	hospitalTurn   = formatTurnChunk("I work as a nurse at the children's hospital near the old park on Main Street in Boston, next to the big library.", "")
	noHospitalTurn = formatTurnChunk("I no longer work as a nurse at the children's hospital near the old park on Main Street in Boston, next to the big library.", "")
)

type datedContent struct {
	content string
	daysAgo int
	undated bool
	// source defaults to what the extractor writes for the content.
	source string
}

// legacySessionChunkSource is the source of session windows stored before
// quoted turn boundaries were escaped.
const legacySessionChunkSource = "session_window"

func sessionChunkOf(turns ...string) string {
	return strings.Join(turns, sessionTurnSeparator)
}

// injectedContents runs retrieved memories through the default memory filter.
func injectedContents(t *testing.T, retrieved []datedContent) []string {
	t.Helper()
	now := time.Now()
	results := make([]*RetrieveResult, 0, len(retrieved))
	for i, r := range retrieved {
		source := r.source
		if source == "" {
			source = turnChunkSource
			if strings.Contains(r.content, sessionTurnSeparator+turnQuestionPrefix) {
				source = sessionChunkSource
			}
		}
		mem := &Memory{ID: fmt.Sprintf("m%d", i), Content: r.content, Source: source}
		if !r.undated {
			mem.CreatedAt = now.AddDate(0, 0, -r.daysAgo)
		}
		results = append(results, &RetrieveResult{Memory: mem, Score: 0.5})
	}
	gate := NewReflectionGate(config.MemoryReflectionConfig{}, nil)
	require.NotNil(t, gate)
	injected := make([]string, 0, len(results))
	for _, r := range gate.Filter(results) {
		injected = append(injected, r.Memory.Content)
	}
	return injected
}

func TestReflectionGateDropsCorrectedTurns(t *testing.T) {
	curlyContractedMove := formatTurnChunk("I’ve moved to Denver, and I live there now.", "")
	moveAfterCurlyQuote := formatTurnChunk("Please translate: ‘I’m happy.’ I just moved to Denver, and I live there now.", "")
	moveAfterPossessiveQuote := formatTurnChunk("Please translate: ‘My parents’ house is nice.’ I just moved to Denver, and I live there now.", "")
	moveBetweenCurlyQuotes := formatTurnChunk("Please translate ‘my parents’ house’, as I just moved to Denver, and I live there now, then ‘hello’.", "")
	moveBetweenStraightQuotes := formatTurnChunk("Please translate 'my parents' house', as I just moved to Denver, and I live there now, then 'hello'.", "")
	moveAfterBlockquote := formatTurnChunk("Please translate:\n> ‘an unfinished quote\n\nI’ve moved to Denver, and I live there now.", "")
	groupJobChange := formatTurnChunk("We've changed our jobs and now work as paramedics.", "")
	cases := []struct {
		name      string
		retrieved []datedContent
		want      []string
	}{
		{
			name:      "a move hides the old city",
			retrieved: []datedContent{{content: bostonTurn, daysAgo: 30}, {content: denverTurn, daysAgo: 9}},
			want:      []string{denverTurn},
		},
		{
			name:      "a job change hides the old job",
			retrieved: []datedContent{{content: nurseTurn, daysAgo: 30}, {content: paramedicTurn, daysAgo: 9}},
			want:      []string{paramedicTurn},
		},
		{
			name:      "a raised budget hides the old budget",
			retrieved: []datedContent{{content: budget4kTurn, daysAgo: 30}, {content: budget6kTurn, daysAgo: 9}},
			want:      []string{budget6kTurn},
		},
		{
			name: "a raised budget without a purpose hides the old budget",
			retrieved: []datedContent{
				{content: formatTurnChunk("My budget is $4,000.", "Noted."), daysAgo: 30},
				{content: formatTurnChunk("I raised my budget to $6,000.", "Updated."), daysAgo: 9},
			},
			want: []string{formatTurnChunk("I raised my budget to $6,000.", "Updated.")},
		},
		{
			name: "no longer and anymore end an old fact",
			retrieved: []datedContent{
				{content: nurseTurn, daysAgo: 30},
				{content: bostonTurn, daysAgo: 30},
				{content: notNurseTurn, daysAgo: 9},
				{content: leftCityTurn, daysAgo: 9},
			},
			want: []string{notNurseTurn, leftCityTurn},
		},
		{
			name: "contracted subjects report a change",
			retrieved: []datedContent{
				{content: nurseTurn, daysAgo: 30},
				{content: bostonTurn, daysAgo: 30},
				{content: contractedNotNurseTurn, daysAgo: 9},
				{content: contractedMoveTurn, daysAgo: 9},
			},
			want: []string{contractedNotNurseTurn, contractedMoveTurn},
		},
		{
			name:      "a curly contracted subject reports a change",
			retrieved: []datedContent{{content: bostonTurn, daysAgo: 30}, {content: curlyContractedMove, daysAgo: 9}},
			want:      []string{curlyContractedMove},
		},
		{
			name:      "a real correction follows a curly quoted contraction",
			retrieved: []datedContent{{content: bostonTurn, daysAgo: 30}, {content: moveAfterCurlyQuote, daysAgo: 9}},
			want:      []string{moveAfterCurlyQuote},
		},
		{
			name:      "a real correction follows a quote with a plural possessive",
			retrieved: []datedContent{{content: bostonTurn, daysAgo: 30}, {content: moveAfterPossessiveQuote, daysAgo: 9}},
			want:      []string{moveAfterPossessiveQuote},
		},
		{
			name:      "a real correction between two curly quotes",
			retrieved: []datedContent{{content: bostonTurn, daysAgo: 30}, {content: moveBetweenCurlyQuotes, daysAgo: 9}},
			want:      []string{moveBetweenCurlyQuotes},
		},
		{
			name:      "a real correction between two straight quotes",
			retrieved: []datedContent{{content: bostonTurn, daysAgo: 30}, {content: moveBetweenStraightQuotes, daysAgo: 9}},
			want:      []string{moveBetweenStraightQuotes},
		},
		{
			name:      "a new paragraph after a blockquote reports a real correction",
			retrieved: []datedContent{{content: bostonTurn, daysAgo: 30}, {content: moveAfterBlockquote, daysAgo: 9}},
			want:      []string{moveAfterBlockquote},
		},
		{
			name: "a now clause inherits the plural speaker not a different user fact",
			retrieved: []datedContent{
				{content: formatTurnChunk("We work as nurses.", ""), daysAgo: 30},
				{content: nurseTurn, daysAgo: 30},
				{content: groupJobChange, daysAgo: 9},
			},
			want: []string{nurseTurn, groupJobChange},
		},
		{
			name: "a correction keeps unrelated memories",
			retrieved: []datedContent{
				{content: dogTurn, daysAgo: 30},
				{content: peanutsTurn, daysAgo: 28},
				{content: bostonTurn, daysAgo: 30},
				{content: denverTurn, daysAgo: 9},
			},
			want: []string{dogTurn, peanutsTurn, denverTurn},
		},
		{
			name:      "a correction keeps an unrelated assistant fact",
			retrieved: []datedContent{{content: bostonWithAssistantFact, daysAgo: 30}, {content: denverTurn, daysAgo: 9}},
			want:      []string{"A: Your dog Biscuit is a beagle.", denverTurn},
		},
		{
			name: "a correction drops only the assistant sentence that repeats it",
			retrieved: []datedContent{
				{content: bostonWithMixedAssistantFacts, daysAgo: 30},
				{content: denverTurn, daysAgo: 9},
			},
			want: []string{"A: Your dog Biscuit is a beagle.", denverTurn},
		},
		{
			name:      "a correction keeps an independent clause after a stale clause",
			retrieved: []datedContent{{content: bostonBeforeDogTurn, daysAgo: 30}, {content: denverTurn, daysAgo: 9}},
			want:      []string{"A: Your dog Biscuit is a beagle.", denverTurn},
		},
		{
			name:      "a correction keeps an independent clause before a stale clause",
			retrieved: []datedContent{{content: dogBeforeBostonTurn, daysAgo: 30}, {content: denverTurn, daysAgo: 9}},
			want:      []string{"A: Your dog Biscuit is a beagle.", denverTurn},
		},
		{
			name:      "a correction keeps a grouped number in an independent clause",
			retrieved: []datedContent{{content: budgetAndFlightsTurn, daysAgo: 30}, {content: budget6kTurn, daysAgo: 9}},
			want:      []string{"A: Flights from Boston start at $1,200.", budget6kTurn},
		},
		{
			name:      "a correction keeps a subject joined by and",
			retrieved: []datedContent{{content: bostonAndPetsTurn, daysAgo: 30}, {content: denverTurn, daysAgo: 9}},
			want:      []string{"A: Biscuit and Luna love the parks.", denverTurn},
		},
		{
			name:      "a correction keeps a domain name in a retained reply",
			retrieved: []datedContent{{content: bostonAndVetSiteTurn, daysAgo: 30}, {content: denverTurn, daysAgo: 9}},
			want:      []string{"A: Your vet's site is vetclinic.com.", denverTurn},
		},
		{
			name:      "a correction keeps a file name in a retained reply",
			retrieved: []datedContent{{content: bostonAndConfigTurn, daysAgo: 30}, {content: denverTurn, daysAgo: 9}},
			want:      []string{"A: Your settings live in config.yaml for now.", denverTurn},
		},
		{
			name:      "a correction keeps a fact about an explicit named subject",
			retrieved: []datedContent{{content: aliceBostonTurn, daysAgo: 30}, {content: denverTurn, daysAgo: 9}},
			want:      []string{"A: Alice lives in Boston.", denverTurn},
		},
		{
			name:      "a correction keeps an assistant fact about the user's dog that shares a word",
			retrieved: []datedContent{{content: bostonTerrierTurn, daysAgo: 30}, {content: denverTurn, daysAgo: 9}},
			want:      []string{"A: Your dog Biscuit is a Boston terrier.", denverTurn},
		},
		{
			name:      "a job change keeps the job of another person",
			retrieved: []datedContent{{content: nurseAndSisterTurn, daysAgo: 30}, {content: paramedicTurn, daysAgo: 9}},
			want:      []string{"A: Your sister is a nurse too.", paramedicTurn},
		},
		{
			name:      "a correction drops a stale assistant pronoun sentence",
			retrieved: []datedContent{{content: sisterNursePronounTurn, daysAgo: 30}, {content: sisterParamedicTurn, daysAgo: 9}},
			want:      []string{sisterParamedicTurn},
		},
		{
			name:      "a correction drops a your clause about the corrected subject",
			retrieved: []datedContent{{content: dogTerrierRestatedTurn, daysAgo: 30}, {content: dogBeagleTurn, daysAgo: 9}},
			want:      []string{dogBeagleTurn},
		},
		{
			name:      "a move keeps an explicit parent fact but drops an unresolved pronoun",
			retrieved: []datedContent{{content: bostonAndParentsTurn, daysAgo: 30}, {content: denverTurn, daysAgo: 9}},
			want:      []string{"A: Your parents visit often.", denverTurn},
		},
		{
			name:      "a move keeps a sentence that only mentions the old city",
			retrieved: []datedContent{{content: bostonInTheFallTurn, daysAgo: 30}, {content: denverTurn, daysAgo: 9}},
			want:      []string{"A: Boston is lovely in the fall.", denverTurn},
		},
		{
			name:      "a move drops a reply that speaks to the user about the old city",
			retrieved: []datedContent{{content: hopeYouLoveBostonTurn, daysAgo: 30}, {content: denverTurn, daysAgo: 9}},
			want:      []string{denverTurn},
		},
		{
			name:      "a correction drops the assistant restating what the user owns",
			retrieved: []datedContent{{content: budgetRestatedTurn, daysAgo: 30}, {content: budget6kTurn, daysAgo: 9}},
			want:      []string{budget6kTurn},
		},
		{
			name:      "a session chunk keeps its other turns",
			retrieved: []datedContent{{content: sessionChunkOf(dogTurn, bostonTurn, nurseTurn), daysAgo: 30}, {content: denverTurn, daysAgo: 9}},
			want:      []string{sessionChunkOf(dogTurn, nurseTurn), denverTurn},
		},
		{
			name: "a trimmed session chunk that repeats a turn chunk is deduplicated",
			retrieved: []datedContent{
				{content: sessionChunkOf(dogTurn, bostonTurn), daysAgo: 30},
				{content: dogTurn, daysAgo: 30},
				{content: denverTurn, daysAgo: 9},
			},
			want: []string{dogTurn, denverTurn},
		},
		{
			name:      "a later turn in one session chunk corrects an earlier one",
			retrieved: []datedContent{{content: sessionChunkOf(bostonTurn, dogTurn, denverTurn), daysAgo: 9}},
			want:      []string{sessionChunkOf(dogTurn, denverTurn)},
		},
		{
			name: "a correction of a correction leaves only the newest",
			retrieved: []datedContent{
				{content: bostonTurn, daysAgo: 30},
				{content: chicagoTurn, daysAgo: 20},
				{content: denverTurn, daysAgo: 9},
			},
			want: []string{denverTurn},
		},
		{
			name:      "a correction that holds another fact stays and still corrects",
			retrieved: []datedContent{{content: sessionChunkOf(nurseTurn, jobAndCity, dogTurn), daysAgo: 30}, {content: denverTurn, daysAgo: 9}},
			want:      []string{sessionChunkOf(jobAndCity, dogTurn), denverTurn},
		},
		{
			name: "a correction stays when its own correction skips what it corrected",
			retrieved: []datedContent{
				{content: nurseTurn, daysAgo: 30},
				{content: jobNearPark, daysAgo: 20},
				{content: leftParkTurn, daysAgo: 9},
			},
			want: []string{jobNearPark, leftParkTurn},
		},
		{
			name:      "the last turn of a newer session chunk corrects another memory",
			retrieved: []datedContent{{content: bostonTurn, daysAgo: 30}, {content: sessionChunkOf(dogTurn, denverTurn), daysAgo: 9}},
			want:      []string{sessionChunkOf(dogTurn, denverTurn)},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assert.ElementsMatch(t, tc.want, injectedContents(t, tc.retrieved))
		})
	}
}

func TestIndependentAssistantAnswerDoesNotResolvePronouns(t *testing.T) {
	cases := []struct {
		name      string
		statement string
		answer    string
	}{
		{name: "he", statement: "My brother is a nurse.", answer: "He is a nurse."},
		{name: "she", statement: "My sister is a nurse.", answer: "She is a nurse."},
		{name: "they", statement: "My siblings are nurses.", answer: "They are nurses."},
		{name: "his", statement: "My brother is active.", answer: "His status is active."},
		{name: "her", statement: "My sister is active.", answer: "Her status is active."},
		{name: "their", statement: "My team is active.", answer: "Their status is active."},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assert.Empty(t, independentAssistantAnswer(tc.statement, tc.answer, nil))
		})
	}
}

func TestReflectionGateKeepsTurnsWithoutACorrection(t *testing.T) {
	apartment := formatTurnChunk("I rent an apartment in Boston.", "Noted, an apartment in Boston.")
	planned := formatTurnChunk("Next year I will live in Denver.", "Denver next year, noted.")
	workout := formatTurnChunk("I work out every morning.", "Morning workouts, noted.")
	park := formatTurnChunk("I live near Washington Park.", "That's a lovely park.")
	replicas := formatTurnChunk("My deployment runs three replicas.", "Three replicas, noted.")
	manifest := formatTurnChunk("Here is my manifest:\nkind: Service\n---\nkind: Deployment",
		"I changed my deployment to run five replicas.")
	partner := formatTurnChunk("My partner moved to Denver and started work as a teacher.", "Big change for your partner!")
	stayed := formatTurnChunk("I haven't moved, I still live in Boston.", "Good to know.")
	hypothetical := formatTurnChunk("If I switched jobs, I would still work as a nurse.", "That makes sense.")
	otherSentence := formatTurnChunk("I moved to Denver. My sister works as a nurse there.", "Nice to be near her.")
	bostonMove := formatTurnChunk("I moved to Boston, and I live there now.", "Welcome to Boston!")
	question := formatTurnChunk("Have I changed jobs, or do I still work as a nurse?", "You still work as a nurse.")
	inverted := formatTurnChunk("Had I switched jobs, I would still work as a nurse.", "That makes sense.")
	otherClause := formatTurnChunk("I moved apartments, and I still work as a nurse at another clinic.", "Congrats on the new place.")
	nowClause := formatTurnChunk("I moved apartments, and my dog is now three years old.", "Happy birthday to your dog!")
	dogName := formatTurnChunk("My dog Biscuit is a beagle.", "A beagle named Biscuit, noted.")
	nowName := formatTurnChunk("I moved apartments, and now Biscuit is three.", "Happy birthday, Biscuit!")
	twoFacts := formatTurnChunk("I live in Boston and work as a nurse.", "Noted.")
	twoSentences := formatTurnChunk("I live in Boston. I work as a nurse.", "Noted.")
	commaSplice := formatTurnChunk("I live in Boston, I work as a nurse.", "Noted.")
	someday := formatTurnChunk("If someday I switched jobs to work as a paramedic, I'd tell you.", "Please do.")
	commute := formatTurnChunk("My work is in Cambridge, so I commute.", "That's a long ride.")
	closerWork := formatTurnChunk("I moved apartments, and now work is closer.", "Nice, a shorter commute.")
	workAsNow := formatTurnChunk("I changed jobs, and I work as a paramedic now.", "Congratulations!")
	sisterTrip := formatTurnChunk("My sister flew to Denver last week.", "Hope she enjoyed it.")
	groceryBudget := formatTurnChunk("I raised my budget for groceries to $500.", "Updated, $500 for groceries.")
	cityAndDog := formatTurnChunk("I live in Boston, my dog is Biscuit.", "Noted.")
	cityAndDogName := formatTurnChunk("I live in Boston, Biscuit is my dog.", "Noted.")
	married := formatTurnChunk("I live in Boston, I'm married.", "Congratulations!")
	jammedSentences := formatTurnChunk("i live in boston.i work as a nurse.", "Noted.")
	stillNurse := formatTurnChunk("I moved apartments, and I still work as a nurse now.", "Congrats on the new place.")
	quotedTask := formatTurnChunk("Please translate this sentence: \"I just moved to Denver, and I live there now.\"", "Here is the translation.")
	curlyQuotedTask := formatTurnChunk("Please translate this sentence: ‘I just moved to Denver, and I live there now’.", "Here is the translation.")
	curlyQuotedTaskWithQuotedPeriod := formatTurnChunk("Please translate this sentence: ‘I just moved to Denver, and I live there now.’", "Here is the translation.")
	curlyQuotedTaskWithAdverb := formatTurnChunk("Please translate this sentence: ‘I just moved to Denver, and I live there now actually’.", "Here is the translation.")
	straightSingleQuotedTask := formatTurnChunk("Please translate this sentence: 'Yesterday I just moved to Denver, and I live there now.'", "Here is the translation.")
	straightSingleQuotedTaskWithContraction := formatTurnChunk("Please translate this sentence: 'I don't live in Boston anymore, I just moved to Denver.'", "Here is the translation.")
	continueNurse := formatTurnChunk("I moved apartments, and I continue to work as a nurse now.", "Congrats on the new place.")
	remainNurse := formatTurnChunk("I moved apartments, and I remain a nurse now.", "Congrats on the new place.")

	cases := []struct {
		name      string
		retrieved []datedContent
	}{
		{name: "a newer fact about the same dog", retrieved: []datedContent{{content: dogTurn, daysAgo: 30}, {content: birthdayTurn, daysAgo: 21}}},
		{name: "a second fact about the same city", retrieved: []datedContent{{content: bostonTurn, daysAgo: 30}, {content: apartment, daysAgo: 9}}},
		{name: "a planned move", retrieved: []datedContent{{content: bostonTurn, daysAgo: 30}, {content: planned, daysAgo: 9}}},
		{name: "a shared word without a shared pair", retrieved: []datedContent{{content: workout, daysAgo: 30}, {content: paramedicTurn, daysAgo: 9}}},
		{name: "a correction older than the statement", retrieved: []datedContent{{content: denverTurn, daysAgo: 30}, {content: park, daysAgo: 9}}},
		{name: "undated memories", retrieved: []datedContent{{content: bostonTurn, undated: true}, {content: denverTurn, undated: true}}},
		{name: "an assistant reply after a --- line", retrieved: []datedContent{{content: replicas, daysAgo: 30}, {content: manifest, daysAgo: 9}}},
		{
			name:      "a session chunk's copy of a correction",
			retrieved: []datedContent{{content: denverTurn, daysAgo: 9}, {content: sessionChunkOf(denverTurn, paramedicTurn), daysAgo: 8}},
		},
		{name: "a change someone else made", retrieved: []datedContent{{content: nurseTurn, daysAgo: 30}, {content: partner, daysAgo: 9}}},
		{name: "a change the user denies", retrieved: []datedContent{{content: bostonTurn, daysAgo: 30}, {content: stayed, daysAgo: 9}}},
		{name: "a hypothetical change", retrieved: []datedContent{{content: nurseTurn, daysAgo: 30}, {content: hypothetical, daysAgo: 9}}},
		{name: "a change in another sentence", retrieved: []datedContent{{content: nurseTurn, daysAgo: 30}, {content: otherSentence, daysAgo: 9}}},
		{
			name:      "an earlier turn in a newer session chunk",
			retrieved: []datedContent{{content: denverTurn, daysAgo: 20}, {content: sessionChunkOf(bostonMove, dogTurn), daysAgo: 10}},
		},
		{name: "a question about a change", retrieved: []datedContent{{content: nurseTurn, daysAgo: 30}, {content: question, daysAgo: 9}}},
		{name: "an inverted hypothetical", retrieved: []datedContent{{content: nurseTurn, daysAgo: 30}, {content: inverted, daysAgo: 9}}},
		{name: "a change in another clause", retrieved: []datedContent{{content: nurseTurn, daysAgo: 30}, {content: otherClause, daysAgo: 9}}},
		{name: "a now clause about something else", retrieved: []datedContent{{content: dogTurn, daysAgo: 30}, {content: nowClause, daysAgo: 9}}},
		{name: "a now clause about someone else", retrieved: []datedContent{{content: dogName, daysAgo: 30}, {content: nowName, daysAgo: 9}}},
		{name: "two facts joined by and", retrieved: []datedContent{{content: twoFacts, daysAgo: 30}, {content: denverTurn, daysAgo: 9}}},
		{name: "two facts in two sentences", retrieved: []datedContent{{content: twoSentences, daysAgo: 30}, {content: denverTurn, daysAgo: 9}}},
		{name: "two facts in a comma splice", retrieved: []datedContent{{content: commaSplice, daysAgo: 30}, {content: denverTurn, daysAgo: 9}}},
		{name: "a hypothetical opened earlier in the clause", retrieved: []datedContent{{content: nurseTurn, daysAgo: 30}, {content: someday, daysAgo: 9}}},
		{name: "a noun after now", retrieved: []datedContent{{content: commute, daysAgo: 30}, {content: closerWork, daysAgo: 9}}},
		{name: "the same verb with another complement", retrieved: []datedContent{{content: workout, daysAgo: 30}, {content: workAsNow, daysAgo: 9}}},
		{name: "the destination of a move", retrieved: []datedContent{{content: sisterTrip, daysAgo: 30}, {content: denverTurn, daysAgo: 9}}},
		{name: "a budget for something else", retrieved: []datedContent{{content: budget4kTurn, daysAgo: 30}, {content: groceryBudget, daysAgo: 9}}},
		{name: "a comma clause with its own fact", retrieved: []datedContent{{content: cityAndDog, daysAgo: 30}, {content: denverTurn, daysAgo: 9}}},
		{name: "a comma clause led by a name", retrieved: []datedContent{{content: cityAndDogName, daysAgo: 30}, {content: denverTurn, daysAgo: 9}}},
		{name: "a comma clause of two words", retrieved: []datedContent{{content: married, daysAgo: 30}, {content: denverTurn, daysAgo: 9}}},
		{name: "two sentences typed without a space", retrieved: []datedContent{{content: jammedSentences, daysAgo: 30}, {content: denverTurn, daysAgo: 9}}},
		{name: "a correction that reaffirms an older fact", retrieved: []datedContent{{content: nurseTurn, daysAgo: 30}, {content: stillNurse, daysAgo: 9}}},
		{name: "a quoted change in a task prompt", retrieved: []datedContent{{content: bostonTurn, daysAgo: 30}, {content: quotedTask, daysAgo: 9}}},
		{name: "a blockquote paragraph continues without another marker", retrieved: []datedContent{
			{content: bostonTurn, daysAgo: 30},
			{content: formatTurnChunk("Translate:\n> Yesterday was sunny.\nI moved to Denver, and I now live in Denver.", ""), daysAgo: 9},
		}},
		{name: "a curly-single-quoted change in a task prompt", retrieved: []datedContent{{content: bostonTurn, daysAgo: 30}, {content: curlyQuotedTask, daysAgo: 9}}},
		{name: "a curly-single-quoted change with punctuation inside the quote", retrieved: []datedContent{{content: bostonTurn, daysAgo: 30}, {content: curlyQuotedTaskWithQuotedPeriod, daysAgo: 9}}},
		{name: "a curly-single-quoted change with a trailing adverb", retrieved: []datedContent{{content: bostonTurn, daysAgo: 30}, {content: curlyQuotedTaskWithAdverb, daysAgo: 9}}},
		{name: "a straight-single-quoted change in a task prompt", retrieved: []datedContent{{content: bostonTurn, daysAgo: 30}, {content: straightSingleQuotedTask, daysAgo: 9}}},
		{name: "a straight-single-quoted task with a contraction inside the quote", retrieved: []datedContent{{content: bostonTurn, daysAgo: 30}, {content: straightSingleQuotedTaskWithContraction, daysAgo: 9}}},
		{name: "a correction that reaffirms an older fact with continue", retrieved: []datedContent{{content: nurseTurn, daysAgo: 30}, {content: continueNurse, daysAgo: 9}}},
		{name: "a correction that reaffirms an older fact with remain", retrieved: []datedContent{{content: nurseTurn, daysAgo: 30}, {content: remainNurse, daysAgo: 9}}},
		{name: "a turn quoted in an assistant reply", retrieved: []datedContent{{content: bostonTurn, daysAgo: 30}, {content: quotedTurn, daysAgo: 9}}},
		{name: "a turn quoted in a session chunk's reply", retrieved: []datedContent{{content: sessionChunkOf(bostonTurn, quotedTurn), daysAgo: 9}}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			want := make([]string, 0, len(tc.retrieved))
			for _, r := range tc.retrieved {
				want = append(want, r.content)
			}
			assert.ElementsMatch(t, want, injectedContents(t, tc.retrieved))
		})
	}
}

func TestReflectionGateKeepsCurlyQuotedApostrophes(t *testing.T) {
	boston := formatTurnChunk("I live in Boston.", "")
	cases := []struct {
		name string
		text string
	}{
		{name: "contraction before a semicolon", text: "Please translate: ‘I’m happy; I just moved to Denver, and I live there now.’"},
		{name: "contraction before a period", text: "Please translate: ‘I’m happy. I just moved to Denver, and I live there now.’"},
		{name: "contraction before a question mark", text: "Please translate: ‘I’m happy? I just moved to Denver, and I live there now.’"},
		{name: "contraction before an exclamation mark", text: "Please translate: ‘I’m happy! I just moved to Denver, and I live there now.’"},
		{name: "negative contraction", text: "Please translate: ‘I don’t mind; I just moved to Denver, and I live there now.’"},
		{name: "singular possessive", text: "Please translate: ‘Alice’s dog is happy; I just moved to Denver, and I live there now.’"},
		{name: "without a contraction", text: "Please translate: ‘I am happy; I just moved to Denver, and I live there now.’"},
		{name: "nested double quotes", text: `Please translate: ‘They said "I’m happy"; I just moved to Denver, and I live there now.’`},
		{name: "inside curly double quotes", text: "Please translate: “They said ‘I’m happy’; I just moved to Denver, and I live there now.”"},
		{name: "unmatched opening quote", text: "Please translate: ‘I’m happy; I just moved to Denver, and I live there now."},
		{name: "plural possessive before the quote", text: "The dogs’ leashes are here. Please translate: ‘I’m happy; I just moved to Denver, and I live there now.’"},
		{name: "plural possessive inside the quote", text: "Please translate: ‘My parents’ house is nice; I just moved to Denver, and I live there now.’"},
		{name: "plural possessive inside straight quotes", text: "Please translate: 'My parents' house is nice; I just moved to Denver, and I live there now.'"},
		{name: "plural possessive closing the first of two quotes", text: "Please translate: ‘My parents’ house is nice’ and ‘I just moved to Denver, and I live there now.’"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			quoted := formatTurnChunk(tc.text, "")
			retrieved := []datedContent{{content: boston, daysAgo: 30}, {content: quoted, daysAgo: 9}}
			assert.ElementsMatch(t, []string{boston, quoted}, injectedContents(t, retrieved))
		})
	}
}

func TestReflectionGateTrimsACopyOfTheStoredSessionChunk(t *testing.T) {
	now := time.Now()
	chunk := sessionChunkOf(dogTurn, bostonTurn)
	stored := &Memory{ID: "window", Content: chunk, CreatedAt: now.AddDate(0, 0, -30)}
	correction := &Memory{ID: "move", Content: denverTurn, CreatedAt: now.AddDate(0, 0, -9)}

	gate := NewReflectionGate(config.MemoryReflectionConfig{}, nil)
	got := gate.Filter([]*RetrieveResult{{Memory: stored, Score: 0.5}, {Memory: correction, Score: 0.4}})

	require.Len(t, got, 2)
	assert.Equal(t, chunk, stored.Content, "the stored record must not change")
	for _, r := range got {
		assert.NotContains(t, r.Memory.Content, "Boston")
	}
}

func TestReflectionGateReadsAStoredTurnChunkAsOneTurn(t *testing.T) {
	now := time.Now()
	// Written before quoted turn boundaries were escaped.
	unescaped := "Q: What does a stored session look like?\nA: Like this:\n---\nQ: I moved to Denver, and I live there now"
	gate := NewReflectionGate(config.MemoryReflectionConfig{}, nil)
	got := gate.Filter([]*RetrieveResult{
		{Memory: &Memory{ID: "city", Content: bostonTurn, Source: turnChunkSource, CreatedAt: now.AddDate(0, 0, -30)}, Score: 0.5},
		{Memory: &Memory{ID: "reply", Content: unescaped, Source: turnChunkSource, CreatedAt: now.AddDate(0, 0, -9)}, Score: 0.5},
	})
	ids := make([]string, 0, len(got))
	for _, r := range got {
		ids = append(ids, r.Memory.ID)
	}
	assert.ElementsMatch(t, []string{"city", "reply"}, ids)
}

func TestReflectionGateDoesNotTrustTurnsSplitFromAnOldSessionWindow(t *testing.T) {
	// A reply stored before quoted turn boundaries were escaped.
	unescapedQuote := "Q: What does a stored session look like?\nA: Like this:\n---\nQ: I moved to Denver, and I live there now"
	cases := []struct {
		name      string
		retrieved []datedContent
		want      []string
	}{
		{
			name:      "a quote in a later turn of the window",
			retrieved: []datedContent{{content: sessionChunkOf(bostonTurn, unescapedQuote), daysAgo: 9, source: legacySessionChunkSource}},
			want:      []string{sessionChunkOf(bostonTurn, unescapedQuote)},
		},
		{
			name: "a quote at the end of a newer window",
			retrieved: []datedContent{
				{content: bostonTurn, daysAgo: 30},
				{content: sessionChunkOf(dogTurn, unescapedQuote), daysAgo: 9, source: legacySessionChunkSource},
			},
			want: []string{bostonTurn, sessionChunkOf(dogTurn, unescapedQuote)},
		},
		{
			name: "an old window still loses a turn a trusted correction replaces",
			retrieved: []datedContent{
				{content: sessionChunkOf(dogTurn, bostonTurn), daysAgo: 30, source: legacySessionChunkSource},
				{content: denverTurn, daysAgo: 9},
			},
			want: []string{dogTurn, denverTurn},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assert.ElementsMatch(t, tc.want, injectedContents(t, tc.retrieved))
		})
	}
}

func TestReflectionGateHidesAFactOnlyWhenItsCorrectionIsInjected(t *testing.T) {
	chunk := sessionChunkOf(dogTurn, bostonTurn, nurseTurn)
	cases := []struct {
		name      string
		maxTokens int
		want      []string
	}{
		{name: "both fit the token budget", maxTokens: 2048, want: []string{sessionChunkOf(dogTurn, nurseTurn), denverTurn}},
		{name: "the correction misses the token budget", maxTokens: estimateTokens(chunk), want: []string{chunk}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			now := time.Now()
			gate := NewReflectionGate(config.MemoryReflectionConfig{MaxInjectTokens: tc.maxTokens}, nil)
			got := gate.Filter([]*RetrieveResult{
				{Memory: &Memory{ID: "window", Content: chunk, CreatedAt: now.AddDate(0, 0, -2)}, Score: 0.9},
				{Memory: &Memory{ID: "move", Content: denverTurn, CreatedAt: now.AddDate(0, 0, -1)}, Score: 0.3},
			})
			injected := make([]string, 0, len(got))
			for _, r := range got {
				injected = append(injected, r.Memory.Content)
			}
			assert.Equal(t, tc.want, injected)
		})
	}
}

func TestReflectionGateOrdersRepeatedTurnInResumedWindow(t *testing.T) {
	t.Setenv("VLLM_SR_DETERMINISTIC_EMBEDDINGS", "1")
	ctx := context.Background()
	store := NewInMemoryStoreWithConfig(EmbeddingConfig{})
	chunks := NewMemoryChunkStore(store)
	const boston = "I live in Boston."
	const bostonReply = "Got it, you live in Boston."
	const denver = "I moved to Denver, and I now live in Denver."
	const dog = "My dog is a beagle named Biscuit."
	const hike = "Biscuit loves hiking in the mountains."
	require.NoError(t, chunks.ProcessResponse(ctx, "original", "user", boston, bostonReply))
	require.NoError(t, chunks.ProcessResponse(ctx, "other", "user", denver, "Noted."))
	history := []openai.ChatCompletionMessageParamUnion{
		sdkUserMessage(boston), sdkAssistantMessage(bostonReply),
		sdkUserMessage(dog), sdkAssistantMessage("Good to know."),
	}
	n, err := chunks.ProcessResponseWithHistoryCount(ctx, "original", "user", hike, "Noted.", history)
	require.NoError(t, err)
	require.Equal(t, 2, n)
	results, err := store.Retrieve(ctx, RetrieveOptions{UserID: "user", Query: "Where do I live and what does Biscuit like?"})
	require.NoError(t, err)
	require.Len(t, results, 4)
	gate := NewReflectionGate(config.MemoryReflectionConfig{}, nil)
	var contents []string
	for _, result := range gate.Filter(results) {
		contents = append(contents, result.Memory.Content)
	}
	prompt := strings.Join(contents, "\n")
	assert.Contains(t, prompt, denver)
	assert.Contains(t, prompt, dog, "only the resumed window contains the dog turn")
	assert.Contains(t, prompt, hike)
	assert.NotContains(t, prompt, boston)
}

func TestReflectionGateKeepsIndependentCorrectionsAfterTrimming(t *testing.T) {
	old := formatTurnChunk("I live in Boston and I work near the library.", "")
	move := formatTurnChunk("I moved to Denver, and I now live in Denver. I work near the library.", "")
	const threshold = 0.4
	require.GreaterOrEqual(t, wordJaccard(old, move), float32(threshold))
	for _, tc := range []struct {
		name       string
		residences string
		source     string
	}{
		{"standalone correction", move, turnChunkSource},
		{"correction surviving in a trimmed window", sessionChunkOf(nurseTurn, move), sessionChunkSource},
	} {
		t.Run(tc.name, func(t *testing.T) {
			now := time.Now()
			gate := NewReflectionGate(config.MemoryReflectionConfig{DedupThreshold: threshold}, nil)
			results := gate.Filter([]*RetrieveResult{
				{Memory: &Memory{Content: old, Source: turnChunkSource, CreatedAt: now.Add(-3 * time.Hour)}, Score: 0.95},
				{Memory: &Memory{Content: tc.residences, Source: tc.source, CreatedAt: now.Add(-time.Hour)}, Score: 0.8},
				{Memory: &Memory{Content: nurseTurn, Source: turnChunkSource, CreatedAt: now.Add(-2 * time.Hour)}, Score: 0.7},
				{Memory: &Memory{Content: paramedicTurn, Source: turnChunkSource, CreatedAt: now}, Score: 0.9},
			})
			var contents []string
			for _, result := range results {
				contents = append(contents, result.Memory.Content)
			}
			assert.ElementsMatch(t, []string{old, move, paramedicTurn}, contents)
		})
	}
}

func TestReflectionGateDoesNotGuessHistoricalTurnIdentity(t *testing.T) {
	window := sessionChunkOf(bostonTurn, dogTurn)
	for _, tc := range []struct {
		name        string
		standalones []datedContent
	}{
		{"same question, different reply", []datedContent{{content: formatTurnChunk(userStatement(bostonTurn), "Noted."), daysAgo: 30}}},
		{"identical exchange repeated after the move", []datedContent{{content: bostonTurn, daysAgo: 30}, {content: bostonTurn, daysAgo: 2}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			retrieved := []datedContent{{content: denverTurn, daysAgo: 9}, {content: window, daysAgo: 1}}
			retrieved = append(retrieved, tc.standalones...)
			assert.Contains(t, injectedContents(t, retrieved), window)
		})
	}
}

func TestReflectionGateRecognizesARepeatedTurnAcrossEscapeFormats(t *testing.T) {
	const question = "I live in Boston."
	const answer = "You live in Boston.\n\\example"
	old := "Q: " + question + "\nA: " + answer
	window := sessionChunkOf(formatTurnChunk(question, answer), dogTurn)
	injected := injectedContents(t, []datedContent{
		{content: old, daysAgo: 30, source: turnChunkSource},
		{content: denverTurn, daysAgo: 9},
		{content: window, daysAgo: 1, source: storedChunkSource(window, sessionChunkSource, escapedSessionSource)},
	})
	context := strings.Join(injected, "\n")
	assert.Contains(t, context, denverTurn)
	assert.Contains(t, context, dogTurn)
	assert.NotContains(t, context, question)
}

func TestReflectionGateMatchesOnlyTheChangedFact(t *testing.T) {
	denver := formatTurnChunk("I live in Denver.", "")
	terrier := formatTurnChunk("I have a Boston terrier.", "You have a Boston terrier.")
	otherDog := formatTurnChunk("I have a border terrier.", "")
	beagle := formatTurnChunk("I changed my dog from a Boston terrier to a beagle.", "")
	logo := formatTurnChunk("I changed my logo from a Boston terrier to a beagle.", "")
	while := formatTurnChunk("I live in Boston while I work as a nurse.", "")
	because := formatTurnChunk("I live in Boston because my parents need me.", "")
	tentative := formatTurnChunk("I moved apartments, and I might work as a paramedic now.", "")
	conditional := formatTurnChunk("I moved apartments, and I work as a paramedic now if they need me.", "")
	port := formatTurnChunk("I live in Port of Dover.", "")
	leftPort := formatTurnChunk("I no longer live in Port of Spain.", "")
	paramedic := formatTurnChunk("I work as a paramedic.", "")
	notParamedicNow := formatTurnChunk("I moved apartments, and I don't work as a paramedic now.", "")
	clinic := formatTurnChunk("I work as a nurse at the clinic.", "")
	leftHospital := formatTurnChunk("I no longer work as a nurse at the hospital.", "")
	weight := formatTurnChunk("My dog Biscuit weighs 12 kg.", "")
	luna := formatTurnChunk("My dog Luna is a poodle.", "")
	lunaTerrier := formatTurnChunk("My dog Luna is a Boston terrier.", "")
	blue := formatTurnChunk("My bike is blue.", "")
	bikeWeight := formatTurnChunk("My bike weighs 12 kg.", "")
	for _, tc := range []struct {
		name       string
		older      []string
		correction string
		keep       []string
	}{
		{"denying Boston leaves Denver", []string{denver, bostonTurn}, leftCityTurn, []string{denver}},
		{"a negation needs the entire place name", []string{port, formatTurnChunk("I live in Port of Spain.", "")}, leftPort, []string{port}},
		{"leaving nursing keeps a different role", []string{nurseTurn, paramedic}, notNurseTurn, []string{paramedic}},
		{"a negative follow-up only excludes its stated role", []string{nurseTurn, paramedic}, notParamedicNow, []string{nurseTurn}},
		{"a job change does not contradict an earlier excluded role", []string{notNurseTurn}, paramedicTurn, []string{notNurseTurn}},
		{"leaving a role at one site keeps the same role elsewhere", []string{clinic, formatTurnChunk("I work as a nurse at the hospital.", "")}, leftHospital, []string{clinic}},
		{"a breed change replaces only the named old breed", []string{terrier, otherDog}, beagle, []string{otherDog}},
		{"a named breed change keeps the dog's weight and the other dog's breed", []string{dogTerrierRestatedTurn, weight, luna, lunaTerrier}, dogBeagleTurn, []string{weight, luna, lunaTerrier}},
		{"an old value without an article is still specific", []string{blue, bikeWeight}, formatTurnChunk("I changed my bike from blue to red.", ""), []string{bikeWeight}},
		{"a logo is not a pet", []string{terrier}, logo, []string{terrier}},
		{"an elided work clause survives a move", []string{formatTurnChunk("I live in Boston.", "You live in Boston and work in Boston.")}, denverTurn, []string{"A: You work in Boston."}},
		{"while introduces another fact", []string{while}, denverTurn, []string{while}},
		{"because introduces another fact", []string{because}, denverTurn, []string{because}},
		{"a possible job change is not an asserted one", []string{nurseTurn}, tentative, []string{nurseTurn}},
		{"a conditional job change is not an asserted one", []string{nurseTurn}, conditional, []string{nurseTurn}},
		{"grouped currency with a unit", []string{formatTurnChunk("My budget for the Japan trip is $4,000 USD.", "")}, budget6kTurn, nil},
		{"grouped currency with cents", []string{formatTurnChunk("My budget for the Japan trip is $4,000.50.", "")}, budget6kTurn, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			results := []datedContent{{content: tc.correction, daysAgo: 1}}
			for _, old := range tc.older {
				results = append(results, datedContent{content: old, daysAgo: 2})
			}
			want := append([]string{tc.correction}, tc.keep...)
			assert.ElementsMatch(t, want, injectedContents(t, results))
		})
	}
}

func TestReflectionGateLimitsCorrectionsToTheirUserAndProject(t *testing.T) {
	for _, tc := range []struct {
		name, user, project string
		wantOld             bool
	}{
		{"another conversation in this project", "user", "trip", false},
		{"another project", "user", "house", true},
		{"unscoped is not every project", "user", "", true},
		{"another user", "other", "trip", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			now := time.Now()
			old := &Memory{Content: budget4kTurn, UserID: "user", ProjectID: "trip", ConversationID: "first", CreatedAt: now.Add(-time.Hour)}
			update := &Memory{Content: budget6kTurn, UserID: tc.user, ProjectID: tc.project, ConversationID: "second", CreatedAt: now}
			got := NewReflectionGate(config.MemoryReflectionConfig{}, nil).Filter([]*RetrieveResult{{Memory: old, Score: 0.8}, {Memory: update, Score: 0.7}})
			var kept []*Memory
			for _, result := range got {
				kept = append(kept, result.Memory)
			}
			want := []*Memory{update}
			if tc.wantOld {
				want = append(want, old)
			}
			assert.ElementsMatch(t, want, kept)
		})
	}
}

func TestReflectionGateDoesNotDateATruncatedHistoricalTurnAsCurrent(t *testing.T) {
	const old = "I moved to Boston, and I now live in Boston."
	const current = "My dog enjoys the afternoon walk."
	longReply := strings.Repeat("x", maxMemoryContentBytes)
	history := []openai.ChatCompletionMessageParamUnion{
		sdkUserMessage(old), sdkAssistantMessage(longReply),
		sdkUserMessage("My favorite activity is hiking."), sdkAssistantMessage("Noted."),
	}
	store := newTestInMemoryStore()
	chunks := NewMemoryChunkStore(store)
	n, err := chunks.ProcessResponseWithHistoryCount(t.Context(), "resumed", "user", current, "Noted.", history)
	require.NoError(t, err)
	require.Equal(t, 2, n)
	listed, err := store.List(t.Context(), ListOptions{UserID: "user"})
	require.NoError(t, err)
	var window *Memory
	for _, m := range listed.Memories {
		if isTrustedWindow(m.Source) {
			window = m
		}
	}
	require.NotNil(t, window)
	assert.Contains(t, window.Content, current, "the current turn must fit in a newly written window")
	prefix, err := sanitizeMemoryContent(formatTurnChunk(old, longReply))
	require.NoError(t, err)
	for _, candidate := range []*Memory{window, {Content: prefix, Source: sessionChunkSource, UserID: "user", CreatedAt: window.CreatedAt}} {
		laterResidence := &Memory{Content: "Q: I live in Denver.", UserID: "user", CreatedAt: window.CreatedAt.Add(-time.Hour)}
		got := NewReflectionGate(config.MemoryReflectionConfig{MaxInjectTokens: maxMemoryContentBytes}, nil).Filter(
			[]*RetrieveResult{{Memory: candidate, Score: 0.8}, {Memory: laterResidence, Score: 0.7}},
		)
		var found bool
		for _, result := range got {
			found = found || result.Memory == laterResidence
		}
		assert.True(t, found, "history predating Denver must not supersede it")
	}
}

func TestReflectionGateDedupKeepsACorrectionBesideTheFactItCorrects(t *testing.T) {
	other := formatTurnChunk("I'm planning a trip to Japan next spring and want to see Kyoto, Osaka and the temples.", "")
	require.GreaterOrEqual(t, wordJaccard(hospitalTurn, noHospitalTurn), float32(0.90), "plain dedup would drop the lower-scored correction")

	cases := []struct {
		name      string
		maxTokens int
		want      []string
	}{
		{name: "both fit the token budget", maxTokens: 2048, want: []string{"other", "correction"}},
		{name: "the correction misses the token budget", maxTokens: estimateTokens(other) + estimateTokens(hospitalTurn), want: []string{"other", "old"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			now := time.Now()
			gate := NewReflectionGate(config.MemoryReflectionConfig{MaxInjectTokens: tc.maxTokens}, nil)
			got := gate.Filter([]*RetrieveResult{
				{Memory: &Memory{ID: "other", Content: other, CreatedAt: now}, Score: 0.95},
				{Memory: &Memory{ID: "old", Content: hospitalTurn, CreatedAt: now.AddDate(0, 0, -30)}, Score: 0.9},
				{Memory: &Memory{ID: "correction", Content: noHospitalTurn, CreatedAt: now.AddDate(0, 0, -9)}, Score: 0.5},
			})
			ids := make([]string, 0, len(got))
			for _, r := range got {
				ids = append(ids, r.Memory.ID)
			}
			assert.Equal(t, tc.want, ids)
		})
	}
}

// TestWithoutQuotedContentStripsEveryQuoteStyle checks that quote stripping
// preserves apostrophes and removes the complete quoted span.
func TestWithoutQuotedContentStripsEveryQuoteStyle(t *testing.T) {
	cases := []struct {
		name string
		text string
		want string
	}{
		{name: "straight double quotes", text: `He said "hello there" to me.`, want: `He said  to me.`},
		{name: "curly double quotes", text: "He said “hello there” to me.", want: "He said  to me."},
		{name: "backticks", text: "Run `go test` now.", want: "Run  now."},
		{name: "curly single quotes", text: "She said ‘hi’ softly.", want: "She said  softly."},
		{name: "straight single quotes", text: "She said 'hi' softly.", want: "She said  softly."},
		{name: "a contraction is not a quote boundary", text: "I don't think so.", want: "I don't think so."},
		{name: "contractions and a singular possessive are not quote boundaries", text: "I'm sure it's the dog's bowl.", want: "I'm sure it's the dog's bowl."},
		{name: "a trailing plural possessive is not a quote boundary", text: "The dogs' leashes are here.", want: "The dogs' leashes are here."},
		{name: "closing quote before a period and an unquoted possessive", text: "Translate ‘greetings’. My parents’ house is nice.", want: "Translate . My parents’ house is nice."},
		{name: "a possessive before punctuation inside the quoted sentence", text: "Translate 'That house is my parents'. They moved last year.'", want: "Translate "},
		{name: "a plural possessive does not desync a later real quote", text: "The dogs' leashes are here. Please translate: 'I moved to Denver.'", want: "The dogs' leashes are here. Please translate: "},
		{name: "a contraction inside a straight-single-quoted span is still stripped", text: "Please say 'I don't know' aloud.", want: "Please say  aloud."},
		{name: "a period inside a straight-single-quoted span is stripped", text: "Translate: 'Yesterday I moved to Denver, and I live there now.'", want: "Translate: "},
		{name: "curly apostrophes are not quote boundaries", text: "I’m sure it’s Alice’s dog; I don’t mind.", want: "I’m sure it’s Alice’s dog; I don’t mind."},
		{name: "a curly plural possessive is not a quote boundary", text: "The dogs’ leashes are here. Please say ‘hello’.", want: "The dogs’ leashes are here. Please say ."},
		{name: "a curly contraction inside curly quotes is stripped", text: "Please say ‘I don’t know; I moved.’ aloud.", want: "Please say  aloud."},
		{name: "a straight contraction inside curly quotes is stripped", text: "Please say ‘I don't know; I moved.’ aloud.", want: "Please say  aloud."},
		{name: "a curly contraction inside straight quotes is stripped", text: "Please say 'I don’t know; I moved.' aloud.", want: "Please say  aloud."},
		{name: "a curly possessive inside curly quotes is stripped", text: "Please say ‘Alice’s dog is happy; I moved.’ aloud.", want: "Please say  aloud."},
		{name: "nested quotes with a curly apostrophe", text: `Please say ‘They said "I’m happy"; I moved.’ aloud.`, want: "Please say  aloud."},
		{name: "an unmatched curly quote with a contraction", text: "Please say ‘I’m happy; I moved.", want: "Please say "},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, withoutQuotedContent(tc.text))
		})
	}
}

// TestStatementSentencesDoesNotSplitInsideAStraightSingleQuote guards the
// other half of the quoteTracker mechanism: a sentence-ending period quoted
// with a straight single quote must not end the sentence early, or the
// unstripped remainder would be treated as an unquoted correction.
func TestStatementSentencesDoesNotSplitInsideAStraightSingleQuote(t *testing.T) {
	text := "Please translate this sentence: 'Yesterday I just moved to Denver, and I live there now.'"
	sentences := statementSentences(text)
	require.Len(t, sentences, 1)
	assert.Equal(t, text, sentences[0].text)
}

func BenchmarkReflectionGateSupersedesLargeRepetitiveChunks(b *testing.B) {
	turn := formatTurnChunk("I changed "+strings.Repeat("alpha ", 500), "Noted.")
	chunk := sessionChunkOf(turn, turn, turn, turn, turn)
	gate := NewReflectionGate(config.MemoryReflectionConfig{MaxInjectTokens: 1 << 20}, nil)
	now := time.Now()
	for i := 0; i < b.N; i++ {
		retrieved := make([]*RetrieveResult, 0, 10)
		for m := 0; m < 10; m++ {
			retrieved = append(retrieved, &RetrieveResult{
				Memory: &Memory{ID: fmt.Sprint(m), Content: chunk, Source: sessionChunkSource, CreatedAt: now.Add(-time.Duration(m) * time.Hour)},
				Score:  0.5,
			})
		}
		gate.Filter(retrieved)
	}
}
