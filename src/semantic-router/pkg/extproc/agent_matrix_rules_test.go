package extproc

import (
	"fmt"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/tidwall/gjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/internal/agentmatrix"
)

// The rules of the matrix. They hold in every cell, whatever the harness, the
// provider and the event.
const (
	matrixAccepted = "the provider takes the request"
	matrixReadable = "the client can read the reply"
	matrixWhole    = "nothing is lost and nothing made up"
	matrixHeld     = "a tool loop stays on its model"
	matrixCached   = "the provider reads the prompt from its cache"
	matrixCounted  = "the client gets the provider's usage"
	matrixSeen     = "the person sees the thinking the client asks for"
)

// matrixFault is a rule a cell breaks, and how.
type matrixFault struct{ rule, says string }

// matrixCell is one session of the matrix at work: an agent on one side of the
// Router, the providers on the other.
type matrixCell struct {
	matrixPlace
	agent    *matrixAgent
	session  *agentmatrix.Session
	mark     string
	exchange func(t *testing.T, body []byte) servedCall
	// direct is a session without the Router, whose decisions can't be checked.
	direct bool

	harder bool // the next instruction needs more effort
	silent bool // the model answers without a thought

	// The turn in progress: the model it is routed to, by which decision and at
	// which effort, and the user's words that began it.
	model, decision, effort, words string

	name    string                         // the session's in the providers' caches
	before  map[string]agentmatrix.Request // the last request each model got
	thought map[string]int                 // replies of the turn whose reasoning the model wants back
	replies int
	stopped bool // the harness got no answer it can go on with
	faults  []matrixFault
}

func (cell *matrixCell) fault(rule, format string, args ...any) {
	cell.faults = append(cell.faults, matrixFault{rule, fmt.Sprintf(format, args...)})
}

// loop runs one instruction to its end: a reply with calls, their results, one
// more call, its result, and the answer.
func (cell *matrixCell) loop(t *testing.T, backend matrixBackend, calls int) {
	t.Helper()
	cell.model, cell.stopped, cell.thought = backend.model, false, map[string]int{}
	cell.decision, cell.effort = backend.model, ""
	if backend.paced {
		cell.effort = "low"
	}
	if cell.harder {
		cell.decision, cell.effort = backend.model+"-harder", "high"
	}
	cell.words = fmt.Sprintf("%s ON %s: read the notes & say what is in <them>.", cell.mark, cell.decision)
	cell.agent.history.instruct(cell.words)
	cell.step(t, cell.does(calls), false)
	cell.answer(t, cell.does(1))
	cell.answer(t, cell.does(0))
}

// does is a reply that thinks, says a word and calls tools. No two are alike.
func (cell *matrixCell) does(calls int) agentmatrix.Step {
	cell.replies++
	step := agentmatrix.Step{Thinking: fmt.Sprintf("Thought %d: the notes come first.", cell.replies), Text: fmt.Sprintf("Reply %d: I read the notes.", cell.replies)}
	if cell.silent {
		step.Thinking = ""
	}
	for _, tool := range []matrixTool{cell.agent.shell, cell.agent.other}[:calls] {
		step.Calls = append(step.Calls, agentmatrix.Call{Tool: tool.name, Arguments: tool.arguments})
	}
	return step
}

// answer sends the results of the last reply's calls, for the model to do does.
func (cell *matrixCell) answer(t *testing.T, does agentmatrix.Step) {
	t.Helper()
	if cell.stopped {
		return
	}
	cell.agent.history.answer([]string{"alpha\n", "package more // \"beta\" <gamma>\n"})
	if cell.event.between != nil {
		cell.event.between(cell)
	}
	cell.step(t, does, true)
}

// step sends the agent's next request and checks the rules on both sides of
// the Router. inLoop says that the request answers tool calls.
func (cell *matrixCell) step(t *testing.T, does agentmatrix.Step, inLoop bool) {
	t.Helper()
	cell.session.Script(does)
	body := cell.agent.body()
	call := cell.exchange(t, body)
	requests := cell.session.Take()
	if call.status != http.StatusOK || len(requests) != 1 {
		cell.fault(matrixAccepted, "the client gets a %d after %d requests to a provider: %.300s", call.status, len(requests), call.body)
		cell.stopped = true
		return
	}
	got := requests[0]
	for _, refusal := range got.Refusals {
		cell.fault(matrixAccepted, "%s", refusal)
	}
	cell.checkRequest(body, does, call, got)
	cell.checkReply(body, does, call, got)
	cell.checkHold(call, got, inLoop)
	cell.checkCache(got)
	cell.checkName(got)
}

// checkRequest looks at what reached the provider: all the client said and
// nothing else, its instructions as instructions, and the model's own reasoning
// of the turn in progress.
func (cell *matrixCell) checkRequest(body []byte, does agentmatrix.Step, call servedCall, got agentmatrix.Request) {
	client := agentmatrix.Render(cell.agent.family, body)
	cell.checkPicture(client, call, got)
	for _, difference := range agentmatrix.Differences(client, got.Prompt) {
		cell.fault(matrixWhole, "%s", difference)
	}
	for _, demoted := range agentmatrix.Demoted(client, got.Prompt) {
		if !got.OneSystem {
			cell.fault(matrixWhole, "an instruction became the user's words, on a provider that follows it where it stands: %s", demoted)
		} else if !strings.Contains(call.header.Get("x-vsr-warnings"), `field="messages[].role"`) {
			cell.fault(matrixWhole, "an instruction became the user's words, and the reply doesn't say so: %s", demoted)
		}
	}
	for _, lost := range got.Lost {
		cell.fault(matrixWhole, "%s", lost)
	}
	if named, _, _ := itemsIn(got.Body); named > 0 && !cell.direct {
		cell.fault(matrixAccepted, "%d items have an id, by which a gateway takes the conversation to where they come from", named)
	}
	if want, back := cell.thought[got.Model], agentmatrix.Thoughts(got.Prompt, cell.words); back < want {
		cell.fault(matrixWhole, "the model gets its reasoning of %d of the %d replies of this turn back", back, want)
	}
	if got.Remembers && does.Thinking != "" {
		cell.thought[got.Model]++
	}
}

// checkPicture leaves the pictures and what the Router says of them out of both
// prompts, where the model reads them or has the Router's line in their place, and
// the client hears of that.
func (cell *matrixCell) checkPicture(client agentmatrix.Prompt, call servedCall, got agentmatrix.Request) {
	const picture = "[picture " + matrixPNG + "]"
	seen := picture
	if cell.backend.blind() {
		seen = imageLeftOut
	}
	for index := range client {
		if !strings.Contains(client[index].Said, picture) {
			continue
		}
		client[index].Said = strings.Replace(client[index].Said, picture, seen, 1)
		if warned := strings.Contains(call.header.Get("x-vsr-warnings"), `field="content.image"`); warned != cell.backend.blind() && !cell.direct {
			cell.fault(matrixWhole, "the client is told of a lost picture: %v", warned)
		}
	}
	// A Chat result has no place for a picture, so it follows in the user's name.
	for index := range got.Prompt {
		for _, says := range []string{"The tool returned images, which follow in the next message.", "The tool results above returned these images."} {
			got.Prompt[index].Said = strings.Replace(got.Prompt[index].Said, says, "", 1)
		}
	}
}

// checkReply looks at what the client reads: a reply by its API's rules, with
// all the model said and nothing else.
func (cell *matrixCell) checkReply(body []byte, does agentmatrix.Step, call servedCall, got agentmatrix.Request) {
	reply := cell.agent.read(call.body, cell.stream)
	for _, fault := range reply.Faults {
		cell.fault(matrixReadable, "%s", fault)
	}
	if !cell.direct {
		// The next client may use OpenAI's SDK, so the Router sends nothing
		// that fails there.
		for _, fault := range reply.Tolerated {
			cell.fault(matrixReadable, "%s", fault)
		}
	}
	if reply.Text != does.Text || reply.Thinking != got.Shown {
		cell.fault(matrixWhole, "the model said %q and showed the reasoning %q, the client reads %q and %q", does.Text, got.Shown, reply.Text, reply.Thinking)
	}
	if cell.showsThinking(body, got) && reply.Seen != does.Thinking {
		cell.fault(matrixSeen, "the model thought %q, the person sees %q", does.Thinking, reply.Seen)
	}
	if len(reply.Calls) != len(does.Calls) {
		cell.fault(matrixWhole, "the model made %d calls, the client reads %d", len(does.Calls), len(reply.Calls))
		cell.stopped = true
		return
	}
	for index, made := range does.Calls {
		read := reply.Calls[index]
		if read.Name != made.Tool || agentmatrix.Sorted([]byte(read.Arguments)) != agentmatrix.Sorted([]byte(made.Arguments)) {
			cell.fault(matrixWhole, "the model called %s with %s, the client reads %s with %s", made.Tool, made.Arguments, read.Name, read.Arguments)
		}
	}
	if reply.Usage.Input != got.Usage.Input || reply.Usage.Read != got.Usage.Read || reply.Usage.Output != got.Usage.Output {
		cell.fault(matrixCounted, "the provider reports %+v, the client reads %+v", got.Usage, reply.Usage)
	}
	cell.agent.history.keep(reply)
}

// showsThinking reports whether the client asks for the thinking of a model that
// shows it when asked. What Claude Code asks of a Claude itself, "updates", shows
// none.
func (cell *matrixCell) showsThinking(body []byte, got agentmatrix.Request) bool {
	display, summary := gjson.GetBytes(body, "thinking.display").Str, gjson.GetBytes(body, "reasoning.summary").Str
	switch cell.backend.family.(type) {
	case agentmatrix.Claude:
		return display == "summarized" || summary != ""
	case agentmatrix.Responses:
		return display == "summarized" || display == "updates" || summary != ""
	}
	return false
}

// checkHold looks at how the Router came to the model: by the decision of the
// instruction, and within its loop without another one.
func (cell *matrixCell) checkHold(call servedCall, got agentmatrix.Request, inLoop bool) {
	if cell.direct {
		return
	}
	if got.Model != cell.model || call.record.SelectedModel != cell.model || call.record.Decision != "on-"+cell.decision {
		cell.fault(matrixHeld, "%s answers by the decision %s, not %s", got.Model, call.record.Decision, cell.decision)
	}
	if cell.effort != "" && (got.Effort != cell.effort || call.record.ReasoningEffort != cell.effort) {
		cell.fault(matrixHeld, "the reply is written at the effort %q and recorded with %q, the decision has %q", got.Effort, call.record.ReasoningEffort, cell.effort)
	}
	if inLoop && protectionReason(call) != toolTurnHoldReason {
		cell.fault(matrixHeld, "the step was decided anew: %q", protectionReason(call))
	}
}

// checkName looks at whether a provider can keep the session's calls together:
// where its API has a place for a name, all of them have the same.
func (cell *matrixCell) checkName(got agentmatrix.Request) {
	name := gjson.GetBytes(got.Body, promptCacheKeyField).Str
	if cell.direct || got.Model == "gemini" || name == "" && slices.Contains([]string{"claude", "other-claude"}, got.Model) {
		return
	}
	if name == "" || cell.name != "" && cell.name != name {
		cell.fault(matrixCached, "the session's name in the provider's cache is %q, and was %q", name, cell.name)
	}
	cell.name = name
}

// checkCache looks at the prompt: it begins with that of the model's step
// before, and the provider reads that part from its cache.
func (cell *matrixCell) checkCache(got agentmatrix.Request) {
	before, ok := cell.before[got.Model]
	cell.before[got.Model] = got
	if !ok {
		return
	}
	if before.Kept == 0 {
		cell.fault(matrixCached, "the provider keeps nothing of the prompt of the step before")
	} else if parting := agentmatrix.Parting(before.Prompt, got.Prompt, before.Kept); parting != "" {
		cell.fault(matrixCached, "%s", parting)
	} else if held := before.Usage.Read + before.Usage.Written; got.Usage.Read*100 < held*95 {
		cell.fault(matrixCached, "the provider reads %d of the %d tokens it holds", got.Usage.Read, held)
	}
}
