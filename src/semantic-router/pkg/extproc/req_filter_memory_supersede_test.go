package extproc

import (
	"context"
	"fmt"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/memory"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
)

type storedMemoryTurn struct {
	user      string
	assistant string
}

func TestMemoryRetrievalHidesOnlyFinallySelectedCorrections(t *testing.T) {
	const old = "Q: I live in Boston."
	const update = "Q: I moved to Denver, and I now live in Denver."
	for _, tc := range []struct {
		name  string
		judge bool
		list  bool
	}{
		{"correction below the decayed similarity bound", false, false},
		{"judge rejects the recalled correction", true, false},
		{"judge rejects the listed correction", true, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			now := time.Now()
			results := []*memory.RetrieveResult{
				{Memory: &memory.Memory{ID: "old", UserID: "user-1", Content: old, CreatedAt: now.Add(-48 * time.Hour)}, Score: 0.9},
				{Memory: &memory.Memory{ID: "move", UserID: "user-1", Content: update, CreatedAt: now.Add(-24 * time.Hour)}, Score: 0.5},
			}
			router := &OpenAIRouter{
				Config:      &config.RouterConfig{Memory: config.MemoryConfig{InUse: true, Backend: "memory"}},
				MemoryStore: &receiptMemoryStore{results: results},
			}
			floor := 0.5
			block := &config.MatchConfig{Recall: &config.MatchRecall{TopK: 2, MinSimilarity: &floor}}
			if tc.judge {
				router.decisionCards = map[string]modelservice.ModelCard{"judge": {ID: "judge", Family: "decision2", Surfaces: []string{"decisions"}}}
				router.decisionDecider = nativeRoutingDecider(func(_ context.Context, _ string, req modelservice.Request) (modelservice.Response, error) {
					q := req.Questions[0]
					var score float64
					if req.Parts["candidate"] == old {
						score = 1
					}
					return modelservice.Response{Answers: map[string]modelservice.Answer{q.ID: {Type: q.Type, Noul: score}}}, nil
				})
				block.Recall.MinSimilarity = nil
				block.Judge = &config.MatchJudge{
					Deployment: "judge", MinScore: &floor, OnError: config.MatchOnErrorFail,
					Question: &config.SystemOneQuestion{Type: config.SystemOneQuestionNoul, Instructions: "Is the memory relevant?"},
				}
			}
			if tc.list {
				store := memory.NewInMemoryStoreWithConfig(memory.EmbeddingConfig{})
				for _, m := range results {
					m.Memory.Embedding = []float32{1}
					require.NoError(t, store.Store(t.Context(), m.Memory))
				}
				router.MemoryStore, block.Recall = store, nil
			}
			ctx, request := contextRequestContext(config.ContextPluginConfig{Enabled: true, Sources: []config.ContextSource{{Type: config.ContextSourceMemory, Match: block}}})
			require.NoError(t, router.retrieveContextSources(ctx, "Where do I live?", request))
			require.Equal(t, "used", ctx.MemoryStatus)
			require.Len(t, request.Messages, 3)
			result := request.Messages[2].Content[0].ToolResult
			require.NotNil(t, result)
			assert.Contains(t, result.Content[0].Text, old)
			assert.NotContains(t, result.Content[0].Text, update)
		})
	}
}

func TestMemoryRetrievalDropsSupersededFacts(t *testing.T) {
	boston := storedMemoryTurn{user: "I live in Boston, near the Charles River.", assistant: "Got it, you live in Boston."}
	denver := storedMemoryTurn{user: "I just moved to Denver, and I live there now.", assistant: "Welcome to Denver!"}
	dog := storedMemoryTurn{user: "My dog is a beagle named Biscuit.", assistant: "Biscuit the beagle, noted."}
	birthday := storedMemoryTurn{user: "Biscuit turned three today, so I bought my dog a new toy.", assistant: "Happy birthday to Biscuit!"}
	workout := storedMemoryTurn{user: "I work out every morning.", assistant: "Morning workouts, noted."}
	paramedic := storedMemoryTurn{user: "I changed jobs, and I work as a paramedic now.", assistant: "Congratulations!"}
	quotedMove := storedMemoryTurn{
		user:      "What does a stored session look like?",
		assistant: "Like this:\n---\nQ: I moved to Denver, and I live there now",
	}
	quotedTranslation := storedMemoryTurn{
		user: "Please translate this sentence: ‘I just moved to Denver, and I live there now.’",
	}
	curlyQuotedContraction := storedMemoryTurn{
		user: "Please translate: ‘I’m happy; I just moved to Denver, and I live there now.’",
	}
	curlyQuotedPluralPossessive := storedMemoryTurn{
		user: "Please translate: ‘My parents’ house is nice; I just moved to Denver, and I live there now.’",
	}
	straightQuotedPluralPossessive := storedMemoryTurn{
		user: "Please translate: 'My parents' house is nice; I just moved to Denver, and I live there now.'",
	}
	afterCurlyHello := storedMemoryTurn{user: "Please translate ‘hello’. I just moved to Denver, and I live there now. My parents’ house is nice."}
	afterStraightHello := storedMemoryTurn{user: "Please translate 'hello'. I just moved to Denver, and I live there now. My parents' house is nice."}
	straightSingleQuotedTranslation := storedMemoryTurn{
		user: "Please translate this sentence: 'Yesterday I just moved to Denver, and I live there now.'",
	}
	blockquotedMove := storedMemoryTurn{user: "Please translate:\n  > Yesterday was sunny. I moved to Denver, and I now live in Denver."}
	move := storedMemoryTurn{user: "I moved to Denver, and I now live in Denver."}
	labeledMove := storedMemoryTurn{
		user:      "Here are the example labels:\nA: an example\n\\A: a literal backslash\n" + move.user,
		assistant: "Here is the translation:\nA: an example",
	}
	contractionsBeforeAQuotedTask := storedMemoryTurn{
		user: "I'm in Boston, and it's my home. Boston's my city; I don't plan to move.",
	}
	bostonWithAssistantFact := storedMemoryTurn{
		user:      "I live in Boston.",
		assistant: "Your dog Biscuit is a beagle.",
	}
	bostonBeforeDog := storedMemoryTurn{
		user:      "I live in Boston.",
		assistant: "You live in Boston, and your dog Biscuit is a beagle.",
	}
	dogBeforeBoston := storedMemoryTurn{
		user:      "I live in Boston.",
		assistant: "Your dog Biscuit is a beagle, and you live in Boston.",
	}
	budgetWithFlights := storedMemoryTurn{
		user:      "My budget for the Japan trip is $4,000.",
		assistant: "Your budget is $4,000, and flights from Boston start at $1,200.",
	}
	budgetWithDecimalFlights := storedMemoryTurn{
		user:      "My budget for the Japan trip is $4,000.",
		assistant: "Your budget is $4,000, and flights from Boston start at $1,200.50.",
	}
	raisedBudget := storedMemoryTurn{
		user:      "I raised my budget for the Japan trip to $6,000.",
		assistant: "Updated, the Japan trip budget is $6,000.",
	}
	bostonWithAlice := storedMemoryTurn{
		user:      "I live in Boston.",
		assistant: "Alice lives in Boston.",
	}
	bostonWithVetSite := storedMemoryTurn{
		user:      "I live in Boston.",
		assistant: "You live in Boston. Your vet's site is vetclinic.com.",
	}
	bostonWithDecimalWeight := storedMemoryTurn{
		user:      "I live in Boston.",
		assistant: "Biscuit weighs 12.5 kg.",
	}
	cityAndDog := storedMemoryTurn{user: "I live in Boston, my dog is Biscuit.", assistant: "Noted."}
	bostonWithTerrier := storedMemoryTurn{user: "I live in Boston.", assistant: "Your dog Biscuit is a Boston terrier."}
	nurseWithSister := storedMemoryTurn{
		user:      "I work as a nurse.",
		assistant: "Got it, you work as a nurse. Your sister is a nurse too.",
	}
	// A session window stored before quoted turn boundaries were escaped.
	oldWindow := memory.Memory{
		Source: "session_window",
		Content: "Q: My dog is a beagle named Biscuit.\nA: Biscuit the beagle, noted.\n---\n" +
			"Q: What does a stored session look like?\nA: Like this:\n---\nQ: I moved to Denver, and I live there now",
	}

	cases := []struct {
		name       string
		turns      []storedMemoryTurn
		stored     []memory.Memory
		query      string
		injected   []string
		superseded []string
	}{
		{
			name:       "a correction replaces the fact it supersedes",
			turns:      []storedMemoryTurn{boston, denver},
			query:      "Which city do I live in now?",
			injected:   []string{"Denver"},
			superseded: []string{"Boston"},
		},
		{
			name:     "a Markdown blockquote is a translation not a move",
			turns:    []storedMemoryTurn{boston, blockquotedMove},
			query:    "Which city do I live in after asking to translate the Denver move?",
			injected: []string{boston.user, blockquotedMove.user},
		},
		{
			name:       "a real move between a closed curly quote and a possessive",
			turns:      []storedMemoryTurn{boston, afterCurlyHello},
			query:      "Did I move from Boston to Denver, and where do I live now?",
			injected:   []string{afterCurlyHello.user},
			superseded: []string{boston.user},
		},
		{
			name:       "a real move between a closed straight quote and a possessive",
			turns:      []storedMemoryTurn{boston, afterStraightHello},
			query:      "Did I move from Boston to Denver, and where do I live now?",
			injected:   []string{afterStraightHello.user},
			superseded: []string{boston.user},
		},
		{
			name:       "a move changes my residence not my parents' residence",
			turns:      []storedMemoryTurn{boston, {user: "My parents live in Boston.", assistant: "Understood."}, move},
			query:      "Where do my parents live in Boston and where do I live now?",
			injected:   []string{"My parents live in Boston.", move.user},
			superseded: []string{boston.user},
		},
		{
			name:     "workplace type does not replace work city and occupation",
			turns:    []storedMemoryTurn{{user: "I work in Boston as a nurse.", assistant: "Noted."}, {user: "I moved apartments, and I work in a hospital now."}},
			query:    "Where in Boston do I work as a nurse and what type of workplace is it?",
			injected: []string{"I work in Boston as a nurse.", "I work in a hospital now."},
		},
		{
			name:       "a residence correction keeps the assistant's work location",
			turns:      []storedMemoryTurn{{user: "I live in Boston.", assistant: "You live in Boston, but you work in Boston."}, move},
			query:      "Where do I live and where do I work in Boston?",
			injected:   []string{move.user, "You work in Boston."},
			superseded: []string{"I live in Boston", "You live in Boston"},
		},
		{
			name:       "a literal answer label does not end the stored user message",
			turns:      []storedMemoryTurn{boston, labeledMove},
			query:      "Where do I live after the Denver move and what were the example labels?",
			injected:   []string{labeledMove.user, labeledMove.assistant},
			superseded: []string{boston.user},
		},
		{
			name: "a literal label in the assistant reply does not move the role boundary",
			turns: []storedMemoryTurn{boston, {
				user:      "Copy the following labels:\nA: example",
				assistant: move.user + "\nA: end of example",
			}},
			query:    "Where do I live after the Denver example?",
			injected: []string{boston.user, move.user + "\nA: end of example"},
		},
		{
			name:     "a newer fact about the same dog keeps the older one",
			turns:    []storedMemoryTurn{dog, birthday},
			query:    "What is my dog's name?",
			injected: []string{"beagle named Biscuit", "Biscuit turned three"},
		},
		{
			name:       "a correction keeps unrelated memories",
			turns:      []storedMemoryTurn{dog, boston, denver},
			query:      "Which city do I live in now, and what is my dog's name?",
			injected:   []string{"Denver", "beagle named Biscuit"},
			superseded: []string{"Boston"},
		},
		{
			name:     "a job change keeps an unrelated work fact",
			turns:    []storedMemoryTurn{workout, paramedic},
			query:    "What do I do every morning, and what is my job now?",
			injected: []string{"work out every morning", "paramedic"},
		},
		{
			name:     "a turn quoted in a reply keeps the user's fact",
			turns:    []storedMemoryTurn{boston, quotedMove},
			query:    "Which city do I live in?",
			injected: []string{"I live in Boston", quotedMove.assistant},
		},
		{
			name:     "a curly single-quoted translation keeps the user's fact",
			turns:    []storedMemoryTurn{boston, quotedTranslation},
			query:    "Does my Boston residence change after asking to translate a Denver move?",
			injected: []string{"I live in Boston", "translate this sentence"},
		},
		{
			name:     "a curly quoted contraction before a semicolon keeps the user's fact",
			turns:    []storedMemoryTurn{{user: "I live in Boston.", assistant: "Got it, you live in Boston."}, curlyQuotedContraction},
			query:    "Does my Boston residence change after asking to translate a Denver move?",
			injected: []string{"I live in Boston.", curlyQuotedContraction.user},
		},
		{
			name:     "a curly quoted plural possessive keeps the user's fact",
			turns:    []storedMemoryTurn{{user: "I live in Boston.", assistant: "Got it, you live in Boston."}, curlyQuotedPluralPossessive},
			query:    "Does my Boston residence change after asking to translate a Denver move?",
			injected: []string{"I live in Boston.", curlyQuotedPluralPossessive.user},
		},
		{
			name:     "a straight quoted plural possessive keeps the user's fact",
			turns:    []storedMemoryTurn{{user: "I live in Boston.", assistant: "Got it, you live in Boston."}, straightQuotedPluralPossessive},
			query:    "Does my Boston residence change after asking to translate a Denver move?",
			injected: []string{"I live in Boston.", straightQuotedPluralPossessive.user},
		},
		{
			name:     "a straight single-quoted translation keeps the user's fact",
			turns:    []storedMemoryTurn{boston, straightSingleQuotedTranslation},
			query:    "Does my Boston residence change after asking to translate a Denver move?",
			injected: []string{"I live in Boston", "translate this sentence"},
		},
		{
			name:     "contractions ahead of a quoted task keep their facts",
			turns:    []storedMemoryTurn{contractionsBeforeAQuotedTask, straightSingleQuotedTranslation},
			query:    "Where is my home, and do I plan to move?",
			injected: []string{"I'm in Boston", "Boston's my city", "I don't plan to move"},
		},
		{
			name:       "a corrected question keeps an independent assistant fact",
			turns:      []storedMemoryTurn{bostonWithAssistantFact, denver},
			query:      "Where do I live now, and what do you know about my dog?",
			injected:   []string{"Denver", "Your dog Biscuit is a beagle"},
			superseded: []string{"I live in Boston"},
		},
		{
			name:       "a corrected residence keeps a dog clause after the stale clause",
			turns:      []storedMemoryTurn{bostonBeforeDog, denver},
			query:      "Where do I live now, and what kind of dog is Biscuit?",
			injected:   []string{"Denver", "Your dog Biscuit is a beagle."},
			superseded: []string{"I live in Boston", "You live in Boston"},
		},
		{
			name:       "a corrected residence keeps a dog clause before the stale clause",
			turns:      []storedMemoryTurn{dogBeforeBoston, denver},
			query:      "Where do I live now, and what kind of dog is Biscuit?",
			injected:   []string{"Denver", "Your dog Biscuit is a beagle."},
			superseded: []string{"I live in Boston", "you live in Boston"},
		},
		{
			name:       "a corrected budget keeps a grouped number in an independent clause",
			turns:      []storedMemoryTurn{budgetWithFlights, raisedBudget},
			query:      "What is my Japan trip budget now, and what do flights from Boston cost?",
			injected:   []string{"$6,000", "Flights from Boston start at $1,200."},
			superseded: []string{"is $4,000", "start at $1."},
		},
		{
			name:       "a corrected budget preserves decimal values in an independent clause",
			turns:      []storedMemoryTurn{budgetWithDecimalFlights, raisedBudget},
			query:      "What is my Japan trip budget now, and what do flights from Boston cost?",
			injected:   []string{"$6,000", "Flights from Boston start at $1,200.50."},
			superseded: []string{"is $4,000"},
		},
		{
			name:       "a corrected residence keeps an explicit named subject",
			turns:      []storedMemoryTurn{bostonWithAlice, denver},
			query:      "Where do I live now, and where does Alice live?",
			injected:   []string{"Denver", "Alice lives in Boston."},
			superseded: []string{"I live in Boston"},
		},
		{
			name:       "a corrected residence preserves a domain name in an independent fact",
			turns:      []storedMemoryTurn{bostonWithVetSite, denver},
			query:      "Where do I live now, and what is my vet's website?",
			injected:   []string{"Denver", "Your vet's site is vetclinic.com."},
			superseded: []string{"I live in Boston", "You live in Boston"},
		},
		{
			name:       "a corrected residence preserves decimal values in an independent fact",
			turns:      []storedMemoryTurn{bostonWithDecimalWeight, denver},
			query:      "Where do I live now, and how much does Biscuit weigh?",
			injected:   []string{"Denver", "Biscuit weighs 12.5 kg."},
			superseded: []string{"I live in Boston"},
		},
		{
			name:       "a corrected residence keeps a dog fact that shares the city's name",
			turns:      []storedMemoryTurn{bostonWithTerrier, denver},
			query:      "Where do I live now, and what breed is my dog?",
			injected:   []string{"Denver", "Your dog Biscuit is a Boston terrier"},
			superseded: []string{"I live in Boston"},
		},
		{
			name: "a corrected residence keeps a second-person dog fact sharing the city's name",
			turns: []storedMemoryTurn{
				{user: "I live in Boston.", assistant: "You have a Boston terrier."},
				denver,
			},
			query:      "Where do I live now, and what do you know about my dog?",
			injected:   []string{"Denver", "You have a Boston terrier."},
			superseded: []string{"I live in Boston", "You live in Boston"},
		},
		{
			name: "a corrected residence keeps an owned dog sharing the city's name",
			turns: []storedMemoryTurn{
				{user: "I live in Boston.", assistant: "You live in Boston. You own a Boston terrier."},
				denver,
			},
			query:      "Where do I live now, and what breed is my dog?",
			injected:   []string{"Denver", "You own a Boston terrier."},
			superseded: []string{"I live in Boston", "You live in Boston"},
		},
		{
			name: "a corrected residence keeps a counted dog fact sharing the city's name",
			turns: []storedMemoryTurn{
				{user: "I live in Boston.", assistant: "You live in Boston. You have two Boston terriers."},
				denver,
			},
			query:      "Where do I live now, and what breed are my dogs?",
			injected:   []string{"Denver", "You have two Boston terriers."},
			superseded: []string{"I live in Boston", "You live in Boston"},
		},
		{
			name: "a corrected dog breed drops a second-person restatement",
			turns: []storedMemoryTurn{
				{user: "I have a Boston terrier.", assistant: "You have a Boston terrier."},
				{user: "I changed my dog from a Boston terrier to a beagle.", assistant: "Your dog is now a beagle."},
			},
			query:      "What breed is my dog after the change from a Boston terrier?",
			injected:   []string{"beagle"},
			superseded: []string{"You have a Boston terrier.", "I have a Boston terrier."},
		},
		{
			name: "a corrected residence drops the old city called home",
			turns: []storedMemoryTurn{
				{user: "I live in Boston.", assistant: "You call Boston your home."},
				denver,
			},
			query:      "Where do I live now?",
			injected:   []string{"Denver"},
			superseded: []string{"I live in Boston", "You call Boston your home."},
		},
		{
			name: "a corrected residence drops the previous move",
			turns: []storedMemoryTurn{
				{user: "I live in Boston.", assistant: "You moved to Boston last year."},
				denver,
			},
			query:      "Where do I live now?",
			injected:   []string{"Denver"},
			superseded: []string{"I live in Boston", "You moved to Boston last year."},
		},
		{
			name: "a corrected residence drops the old city area",
			turns: []storedMemoryTurn{
				{user: "I live in Boston.", assistant: "You live in the Boston area now."},
				denver,
			},
			query:      "Where do I live now?",
			injected:   []string{"Denver"},
			superseded: []string{"I live in Boston", "You live in the Boston area now."},
		},
		{
			name:       "a job change keeps another person's matching job",
			turns:      []storedMemoryTurn{nurseWithSister, paramedic},
			query:      "What is my job now, and what does my sister do?",
			injected:   []string{"paramedic", "Your sister is a nurse too"},
			superseded: []string{"I work as a nurse", "you work as a nurse"},
		},
		{
			name:     "a correction keeps a comma clause's own fact",
			turns:    []storedMemoryTurn{cityAndDog, denver},
			query:    "Which city do I live in, and what is my dog's name?",
			injected: []string{"my dog is Biscuit", "Denver"},
		},
		{
			name:     "a turn quoted in an old session window keeps the user's fact",
			turns:    []storedMemoryTurn{boston},
			stored:   []memory.Memory{oldWindow},
			query:    "Which city do I live in?",
			injected: []string{"I live in Boston"},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("VLLM_SR_DETERMINISTIC_EMBEDDINGS", "1")
			store := memory.NewInMemoryStoreWithConfig(memory.EmbeddingConfig{})
			chunks := memory.NewMemoryChunkStore(store)
			bg := context.Background()
			for _, turn := range tc.turns {
				stored, err := chunks.ProcessResponseWithHistoryCount(bg, "session", "user-1", turn.user, turn.assistant, nil)
				require.NoError(t, err)
				require.Equal(t, 1, stored, "each turn must reach the store before retrieval")
			}
			for i, mem := range tc.stored {
				mem.ID, mem.UserID, mem.Type, mem.CreatedAt = fmt.Sprintf("stored-%d", i), "user-1", memory.MemoryTypeEpisodic, time.Now()
				require.NoError(t, store.Store(bg, &mem))
			}

			// 0.10 is what the memory integration config pairs with deterministic embeddings.
			router := &OpenAIRouter{
				Config: &config.RouterConfig{
					GlobalPlugins: []config.DecisionPlugin{memoryTestPlugin()},
					Memory:        config.MemoryConfig{InUse: true, Backend: "memory", DefaultSimilarityThreshold: 0.10},
				},
				MemoryStore: store,
			}
			request := testNeutralRequest("entrypoint", tc.query)
			ctx := &RequestContext{
				Headers:         map[string]string{"x-authz-user-id": "user-1"},
				TraceContext:    bg,
				SemanticRequest: request,
			}
			require.NoError(t, router.retrieveContextSources(ctx, tc.query, request))

			t.Logf("status=%s/%s results=%d\n%s", ctx.MemoryStatus, ctx.MemoryReason, ctx.MemoryResultCount, ctx.MemoryContext)
			require.Equal(t, "used", ctx.MemoryStatus)
			require.Len(t, request.Messages, 3)
			require.Len(t, request.Messages[2].Content, 1)
			result := request.Messages[2].Content[0].ToolResult
			require.NotNil(t, result)
			require.Len(t, result.Content, 1)
			prompt := result.Content[0].Text
			for _, fact := range tc.injected {
				assert.Contains(t, prompt, fact)
			}
			for _, fact := range tc.superseded {
				assert.NotContains(t, prompt, fact, "superseded fact injected beside its correction")
			}
		})
	}
}
