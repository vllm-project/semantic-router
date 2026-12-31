package agentmatrix

import (
	"cmp"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"hash"
	"io"
	"net/http"
	"regexp"
	"slices"
	"strings"
	"sync"
)

// Step is what a model does with one request: what it thinks, what it says and
// which tools it calls. Redacts says that a Claude's provider keeps a part of the
// thinking to itself.
type Step struct {
	Thinking, Text string
	Calls          []Call
	Redacts        bool
}

// Call is a tool call as the model writes it, the spacing of its arguments
// included. Tool is the name the harness declares the tool under.
type Call struct{ Tool, Arguments string }

// Usage is what a provider reports, in tokens. Input counts everything the
// model read, whatever the API calls it.
type Usage struct{ Input, Read, Written, Output, Reasoning int }

// Request is a request that reached a provider.
type Request struct {
	Model  string
	Body   []byte
	Prompt Prompt
	// Refusals are the provider's reasons not to take the request, in its own
	// words where they are known.
	Refusals []string
	// Lost is what the provider left out of the prompt because its rules say so,
	// without an error: reasoning of the model's own, an earlier system message.
	Lost []string
	// OneSystem says that the provider reads a single system message, so that a
	// later instruction can reach it only as the user's words.
	OneSystem bool
	// Effort is the one in force for the reply.
	Effort string
	Usage  Usage
	// Shown is the reasoning the provider lets the client read. Remembers says
	// that the model wants its reasoning back while its turn goes on.
	Shown     string
	Remembers bool
	// Kept is how much of the prompt, in characters, the provider holds for the
	// next request.
	Kept int
	Step Step
}

// Family is a kind of provider: an API and what the provider demands on it.
type Family interface {
	// read checks a request and returns the prompt its model reads.
	read(x *exchange) Prompt
	// shows is what the client gets to read of the reasoning in x.Step.
	shows(x *exchange) string
	remembers() bool
	oneSystem() bool
	// write answers with x.Step.
	write(x *exchange)
	cache() promptCache
}

// exchange is one request to a provider and its answer.
type exchange struct {
	Request
	w       http.ResponseWriter
	header  http.Header
	members map[string]json.RawMessage
	stream  bool
	session *Session
	// thinking is the model's newest block of reasoning in the prompt, and
	// bound the digest of everything before the reasoning it makes now.
	thinking string
	bound    preceding
	replies  int
	status   int // of a refusal, a 400 without it
}

func (x *exchange) refuse(format string, args ...any) {
	x.Refusals = append(x.Refusals, fmt.Sprintf(format, args...))
}

// asks refuses an effort that the model doesn't take. The words are those of a
// gateway in front of DeepSeek V4.
func (x *exchange) asks(member string, effort json.RawMessage, takes []string) {
	if asked := text(effort); asked != "" && len(takes) > 0 && !slices.Contains(takes, asked) {
		x.refuse("Property %s has an invalid value: %s. Allowed values are: %s.", member, asked, strings.Join(takes, ", "))
	}
}

// Session is one conversation's side of the providers. A provider's memory is
// kept per conversation, so that no conversation helps another.
type Session struct {
	mu       sync.Mutex
	script   []Step
	requests []Request
	replies  int
	strict   bool
	quiet    bool
	steady   bool
	caches   map[string]promptCache
	// sealed are the pieces of state the models gave out and want back: signed
	// thinking, encrypted reasoning, thought signatures, by what stands for them.
	sealed map[string]seal
}

// seal is a model's own state in a reply: which model made it, the digest of
// what came before, and the state of its own before it.
type seal struct {
	model, after, id string
	bound            preceding
}

// preceding is the digests of everything before a block, by part.
type preceding struct{ system, tools, messages string }

// changed is what a provider says of the first part that differs.
func (before preceding) changed(now preceding) string {
	switch {
	case before.system != now.system:
		return " The `system` prompt differs from the one this block was created with."
	case before.tools != now.tools:
		return " The `tools` list differs from the one this block was created with."
	case before.messages != now.messages:
		return " Content before this block differs from when it was created."
	}
	return ""
}

// Strict has the providers answer a request that breaks a rule with the refusal
// alone, as the real ones do. Without it they note the refusal and answer, so
// that a test sees everything that is wrong.
func (session *Session) Strict() {
	session.mu.Lock()
	defer session.mu.Unlock()
	session.strict = true
}

// Quiet has the GPTs show a summary of their reasoning to those alone who ask for
// one, as OpenAI does. Behind a gateway that asks by itself everybody gets it.
func (session *Session) Quiet() {
	session.mu.Lock()
	defer session.mu.Unlock()
	session.quiet = true
}

// Steady has the models take one effort for the whole conversation, as behind a
// gateway that keeps Anthropic's beta header to itself, and as older GPTs do.
func (session *Session) Steady() {
	session.mu.Lock()
	defer session.mu.Unlock()
	session.steady = true
}

// Forget has the providers not know the state they gave out so far, as when a
// gateway goes on with another account.
func (session *Session) Forget() {
	session.mu.Lock()
	defer session.mu.Unlock()
	session.sealed = map[string]seal{}
}

// Script has the models of the session do these steps next, one a request.
func (session *Session) Script(steps ...Step) {
	session.mu.Lock()
	defer session.mu.Unlock()
	session.script = append(session.script, steps...)
}

// Take returns the requests that reached a provider since the last call.
func (session *Session) Take() []Request {
	session.mu.Lock()
	defer session.mu.Unlock()
	requests := session.requests
	session.requests = nil
	return requests
}

// Providers serves models by the rules of their families.
type Providers struct {
	Models map[string]Family

	mu       sync.Mutex
	sessions map[string]*Session
}

// sessionMark names a conversation in its text, where every provider sees it.
var sessionMark = regexp.MustCompile(`\[session ([\w./ -]+)\]`)

// Session opens the conversation whose text holds the mark it returns.
func (providers *Providers) Session(name string) (*Session, string) {
	providers.mu.Lock()
	defer providers.mu.Unlock()
	if providers.sessions == nil {
		providers.sessions = map[string]*Session{}
	}
	session := &Session{caches: map[string]promptCache{}, sealed: map[string]seal{}}
	providers.sessions[name] = session
	return session, "[session " + name + "]"
}

// ServeHTTP answers a request as the provider of its model.
func (providers *Providers) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	body, _ := io.ReadAll(r.Body)
	members := object(body)
	model := text(members["model"])
	family := providers.Models[model]
	mark := sessionMark.FindSubmatch(body)
	if family == nil || mark == nil {
		http.Error(w, fmt.Sprintf(`{"error":{"message":"no such model or session: %q","type":"invalid_request_error"}}`, model), http.StatusNotFound)
		return
	}
	providers.mu.Lock()
	session := providers.sessions[string(mark[1])]
	providers.mu.Unlock()

	session.mu.Lock()
	defer session.mu.Unlock()
	session.replies++
	x := &exchange{
		Request: Request{Model: model, Body: body}, w: w, header: r.Header, members: members,
		stream: string(members["stream"]) == "true", session: session, replies: session.replies,
	}
	x.Prompt = family.read(x)
	if session.strict && len(x.Refusals) > 0 {
		session.requests = append(session.requests, x.Request)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(cmp.Or(x.status, http.StatusBadRequest))
		_, _ = io.WriteString(w, Encode(map[string]any{"type": "error", "error": map[string]any{"type": "invalid_request_error", "message": x.Refusals[0]}}))
		return
	}
	reply := append(Prompt{}, x.Prompt...)
	reply.turn("assistant", "")
	x.bound = binding(reply)
	if len(session.script) > 0 {
		x.Step, session.script = session.script[0], session.script[1:]
	} else {
		x.Step = Step{Text: "Done."}
	}
	if session.caches[model] == nil {
		session.caches[model] = family.cache()
	}
	read, kept := session.caches[model].serve(x.Prompt)
	whole := len(x.Prompt.Text())
	x.Kept, x.Shown, x.Remembers, x.OneSystem = kept, family.shows(x), family.remembers(), family.oneSystem()
	x.Usage = Usage{Input: tokens(whole), Read: tokens(read), Written: max(0, tokens(kept)-tokens(read)), Output: 40 + 20*len(x.Step.Calls)}
	if x.Step.Thinking != "" {
		x.Usage.Reasoning = 25
	}
	session.requests = append(session.requests, x.Request)
	family.write(x)
}

// binding is the digest of everything in a prompt but reasoning, by what it
// means: neither the order of JSON members nor a cache mark counts.
func binding(prompt Prompt) preceding {
	system, tools, messages := sha256.New(), sha256.New(), sha256.New()
	for _, piece := range prompt {
		sum := messages
		switch piece.Kind {
		case PieceThinking:
			continue
		case PieceSettings:
			if !piece.binds {
				continue
			}
		case PieceSystem:
			if strings.HasPrefix(piece.At, "system") {
				sum = system
			}
		case PieceTool:
			sum = tools
		}
		if piece.meaning != "" {
			sum.Write([]byte(piece.meaning))
			continue
		}
		sum.Write([]byte(piece.Text))
	}
	digest := func(sum hash.Hash) string { return hex.EncodeToString(sum.Sum(nil)) }
	return preceding{system: digest(system), tools: digest(tools), messages: digest(messages)}
}

// opaque is state in the form the providers give it: base64 with every
// character of its alphabet, so that a client or a gateway that strips one
// breaks it.
func (x *exchange) opaque(prefix string, size int) string {
	var out strings.Builder
	out.WriteString(prefix)
	for block := 0; out.Len() < size; block++ {
		sum := sha256.Sum256(fmt.Appendf(nil, "%s %d %d %s", x.Model, x.replies, block, x.bound))
		out.WriteString(base64.StdEncoding.EncodeToString(sum[:])[:43] + "/+")
	}
	return out.String()[:size-1] + "="
}

// name is an identifier of so many letters and digits.
func (x *exchange) name(kind string, index, size int) string {
	sum := sha256.Sum256(fmt.Appendf(nil, "%s %s %d %d %s", kind, x.Model, x.replies, index, x.bound))
	return hex.EncodeToString(sum[:])[:size]
}

// seal remembers state the model gives out now.
func (x *exchange) seal(state, id string) {
	x.session.sealed[state] = seal{model: x.Model, bound: x.bound, after: x.thinking, id: id}
	x.thinking = state
}

// events writes server-sent events.
func (x *exchange) events(named bool, events ...map[string]any) {
	x.w.Header().Set("Content-Type", "text/event-stream")
	for _, event := range events {
		if named {
			_, _ = fmt.Fprintf(x.w, "event: %s\n", event["type"])
		}
		_, _ = fmt.Fprintf(x.w, "data: %s\n\n", Encode(event))
	}
}

func (x *exchange) reply(body map[string]any) {
	x.w.Header().Set("Content-Type", "application/json")
	_, _ = io.WriteString(x.w, Encode(body))
}

// halves are two parts of a text, as a stream delivers one.
func halves(text string) []string {
	middle := len(text) / 2
	for middle > 0 && middle < len(text) && text[middle]&0xC0 == 0x80 {
		middle-- // not inside a character
	}
	if middle == 0 {
		return []string{text}
	}
	return []string{text[:middle], text[middle:]}
}
