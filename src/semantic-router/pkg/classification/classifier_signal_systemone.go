package classification

import (
	"context"
	"errors"
	"slices"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/systemonecodec"
)

const systemOneSignalErrorPrefix = "systemone_"

// unreadToolResult is why a rule that reads the tool results read only part
// of them: a tool result held content the Router cannot read as text.
const unreadToolResult = "unreadable_tool_result"

// unreadUserContent is why a text-only jailbreak projection left part of a
// user message unread.
const unreadUserContent = "unreadable_user_content"

// unreadImage is why a rule that reads the images read only part of them: an
// image no decision model decodes, such as a remote URL or a GIF, or one older
// than the newest images its deployment reads (limits.max_images).
const unreadImage = "unreadable_image"

// unreadVideo is why a rule that reads the videos read only part of them: a
// video no decision model decodes, such as a remote URL or an AVI.
const unreadVideo = "unreadable_video"

// unreadAnswer is why a rule that reads the answer read only part of it: the
// answer carries client-visible output that is not text, such as a generated
// image, audio or a provider's server tool block.
const unreadAnswer = "unreadable_answer"

// SystemOneQuestionID is the ID a rule's question carries on the wire: the
// Router's own, with a ':', so it is never an ID a model family was trained
// on and never turns a trained adapter on.
func SystemOneQuestionID(rule string) string {
	return config.SignalTypeSystemOne + ":" + rule
}

// presetQuestionID is the Router's own ID of a preset's question, which every
// application rule of the preset asked in one call shares.
func presetQuestionID(preset string) string {
	return "preset:" + preset
}

// SetDecisionDecider replaces the model runtime used by systemone signals (tests and embedders).
func (c *Classifier) SetDecisionDecider(decider modelservice.Decider) {
	c.decisionDecider = decider
}

// SetSystemOneDecider replaces the remote System One clients used by
// systemone signals to systemone deployments (tests and embedders).
func (c *Classifier) SetSystemOneDecider(remote modelservice.Remote) {
	c.systemOneDecider = remote
}

func (c *Classifier) systemOne() modelservice.Remote {
	if c.systemOneDecider != nil {
		return c.systemOneDecider
	}
	if c.models != nil {
		return c.models.systemOne
	}
	return nil
}

func (c *Classifier) decider() modelservice.Decider {
	if c.decisionDecider != nil {
		return c.decisionDecider
	}
	if decider, ok := c.models.decider(); ok {
		return decider
	}
	return modelservice.Default()
}

// ConversationTurn is one user or assistant message before the current user
// turn, in conversation order. WithToolResults marks user text a client sent
// beside tool results, which continues a tool loop rather than giving an
// instruction.
type ConversationTurn struct {
	Role            string
	Text            string
	WithToolResults bool
}

// The labels of a text state's sections (SystemOneInput.Render).
const (
	textLabelSessionTasks        = "Session tasks:"
	textLabelPreviousInstruction = "Previous instruction:"
	textLabelPreviousAnswer      = "Previous answer:"
	textLabelCurrentInstruction  = "Current instruction:"
)

// textStateAnswerBytes bounds an answer in a text state to its start and
// end: enough to read the current instruction against, and the same for
// every rule that reads the input, so rules of one input share one state.
const textStateAnswerBytes = 2048

// textSection is one labelled section of a text state.
type textSection struct {
	label string
	text  string
}

// systemOneReading is what a stage gives its rules to read: the current user
// turn as it came, the conversation before it, the request's tool results,
// its images and the current turn's videos, and at the response stage the
// model's answer and its grounding context. toolResultsIncomplete is whether
// a tool result held content that is not text, which toolResults leaves out,
// and imagesIncomplete whether an image is one no decision model decodes,
// which images leaves out. answerIncomplete is whether the answer carried
// output that is not text, which answer leaves out.
// tailCap keeps the last limit bytes of s behind a truncation marker. A
// limit of 0, the config default, keeps s whole. The cut backs onto a rune
// start: a mid-rune cut would read U+FFFD at the seam.
func tailCap(s string, limit int) string {
	if limit <= 0 || len(s) <= limit {
		return s
	}
	const marker = "[state truncated] "
	for len(s)-limit < len(s) && !utf8.RuneStart(s[len(s)-limit]) {
		limit--
	}
	return marker + s[len(s)-limit:]
}

// currentTurnCap keeps the current turn within limit bytes as its head and
// its tail, as a routing view does: a long turn's instruction often opens it
// and its question closes it. A limit of 0 keeps it whole.
func currentTurnCap(s string, limit int) string {
	if limit <= 0 {
		return s
	}
	return routingView(s, limit, config.DefaultRoutingViewHeadShare)
}

type systemOneReading struct {
	request               string
	requestIncomplete     bool
	history               []string
	historyIncomplete     bool
	turns                 []ConversationTurn
	toolResults           []string
	toolResultsIncomplete bool
	imagesIncomplete      bool
	answer                string
	answerIncomplete      bool
	context               string
	contextIncomplete     bool
	images                []string
	videos                []string
	videosIncomplete      bool
	sessionMemory         string
}

// previousAnswer is the last assistant turn before the current user turn,
// the answer that turn replies to.
func (r systemOneReading) previousAnswer() string {
	if index := r.previousAnswerIndex(); index >= 0 {
		return r.turns[index].Text
	}
	return ""
}

func (r systemOneReading) previousAnswerIndex() int {
	for index := len(r.turns) - 1; index >= 0; index-- {
		if r.turns[index].Role == "assistant" {
			return index
		}
	}
	return -1
}

// instructionIndexes are the turns that gave an instruction: the earlier
// user turns, without the text a client sent beside tool results. A rule
// that reads HistoryTurns reads the last that many.
func (r systemOneReading) instructionIndexes(input config.SystemOneInput) []int {
	var indexes []int
	for index, turn := range r.turns {
		if turn.Role == "user" && !turn.WithToolResults {
			indexes = append(indexes, index)
		}
	}
	if input.HistoryTurns > 0 {
		indexes = indexes[max(0, len(indexes)-input.HistoryTurns):]
	}
	return indexes
}

// historyTexts are the earlier user turns a rule reads: the last
// HistoryTurns instructions, else with History every earlier user turn.
func (r systemOneReading) historyTexts(input config.SystemOneInput) []string {
	if input.HistoryTurns > 0 {
		var texts []string
		for _, index := range r.instructionIndexes(input) {
			texts = append(texts, r.turns[index].Text)
		}
		return texts
	}
	if input.History {
		return r.history
	}
	return nil
}

// textSections are what a rule that renders text reads, in conversation
// order and each capped as a part is: its earlier instructions, the previous
// turns and the answer the current turn replies to, then the current turn.
// A rule that reads earlier instructions reads that answer too, and an
// answer goes as its start and end (textStateAnswerBytes). A section with
// nothing to read is left out.
func (r systemOneReading) textSections(input config.SystemOneInput) []textSection {
	read := make([]bool, len(r.turns))
	if input.ReadsHistory() {
		for _, index := range r.instructionIndexes(input) {
			read[index] = true
		}
	}
	for index := max(0, len(r.turns)-input.PreviousTurns); index < len(r.turns); index++ {
		read[index] = true
	}
	if index := r.previousAnswerIndex(); (input.PreviousAnswer || input.ReadsHistory()) && index >= 0 {
		read[index] = true
	}
	var sections []textSection
	add := func(label, text string) {
		if strings.TrimSpace(text) != "" {
			sections = append(sections, textSection{label: label, text: tailCap(text, input.MaxStateBytes)})
		}
	}
	if input.ReadsSessionMemory() {
		add(textLabelSessionTasks, r.sessionMemory)
	}
	for index, turn := range r.turns {
		switch {
		case !read[index]:
		case turn.Role == "assistant":
			add(textLabelPreviousAnswer, routingView(turn.Text, textStateAnswerBytes, config.DefaultRoutingViewHeadShare))
		default:
			add(textLabelPreviousInstruction, turn.Text)
		}
	}
	if input.ReadsRequest() && strings.TrimSpace(r.request) != "" {
		sections = append(sections, textSection{label: textLabelCurrentInstruction, text: currentTurnCap(r.request, input.MaxStateBytes)})
	}
	return sections
}

// renderTextState joins sections into one text, each under its label. The
// current turn alone is its text as it came, as for a rule that reads
// nothing else.
func renderTextState(sections []textSection) string {
	if len(sections) == 1 && sections[0].label == textLabelCurrentInstruction {
		return sections[0].text
	}
	blocks := make([]string, len(sections))
	for index, section := range sections {
		blocks[index] = section.label + "\n" + section.text
	}
	return strings.Join(blocks, "\n\n")
}

// state is the request a rule's question is asked about. A rule that reads
// only the current turn asks about its text; any other reads named parts,
// those the runtime reads by role (request as the user part, answer, and the
// others as context), or with input.render: text one labelled text. A part
// with nothing to read is left out.
func (r systemOneReading) state(rule config.SystemOneRule) modelservice.Request {
	input := rule.Input
	if input.RendersText() {
		return r.withMedia(input, modelservice.Request{State: renderTextState(r.textSections(input))})
	}
	if !input.ReadsRequest() {
		return modelservice.Request{State: tailCap(strings.Join(r.besidesRequest(input), "\n\n"), input.MaxStateBytes)}
	}
	if request, ok := r.spanScan(rule); ok {
		return request
	}
	parts := map[string]string{}
	add := func(name, text string) {
		if strings.TrimSpace(text) == "" {
			return
		}
		parts[name] = tailCap(text, input.MaxStateBytes)
	}
	if input.ReadsSessionMemory() {
		add("session_memory", r.sessionMemory)
	}
	if input.ReadsHistory() {
		add("history", strings.Join(r.historyTexts(input), "\n\n"))
	}
	if input.PreviousTurns > 0 {
		turns := r.turns[max(0, len(r.turns)-input.PreviousTurns):]
		lines := make([]string, len(turns))
		for index, turn := range turns {
			lines[index] = turn.Role + ": " + turn.Text
		}
		add("previous_turns", strings.Join(lines, "\n"))
	}
	if input.PreviousAnswer {
		add("previous_answer", r.previousAnswer())
	}
	if input.ToolResults {
		add("tool_results", strings.Join(r.toolResults, "\n\n"))
	}
	if input.Context {
		add("context", r.context)
	}
	if input.Answer {
		add("answer", r.answer)
	}
	request := modelservice.Request{State: currentTurnCap(r.request, input.MaxStateBytes)}
	if len(parts) > 0 {
		if strings.TrimSpace(r.request) != "" {
			parts["request"] = request.State
		}
		request = modelservice.Request{Parts: parts}
	}
	return r.withMedia(input, request)
}

// withMedia adds to request the images and videos the rule reads.
func (r systemOneReading) withMedia(input config.SystemOneInput, request modelservice.Request) modelservice.Request {
	if input.Image {
		request.Images = slices.Clone(r.images)
	}
	if input.Video {
		request.Videos = slices.Clone(r.videos)
	}
	return request
}

// spanScan is the state of a request-stage span rule that reads the earlier
// user turns or the tool results and nothing else: a span question locates
// its spans in the request alone, so that text is scanned with the request
// instead of being read as context.
func (r systemOneReading) spanScan(rule config.SystemOneRule) (modelservice.Request, bool) {
	input := rule.Input
	if rule.Question.Type != config.SystemOneQuestionSpan || input.Answer || input.Context || input.PreviousTurns > 0 {
		return modelservice.Request{}, false
	}
	scanned := r.besidesRequest(input)
	if len(scanned) == 0 {
		return modelservice.Request{}, false
	}
	return r.withMedia(input, modelservice.Request{State: strings.Join(append(scanned, r.request), "\n\n")}), true
}

// besidesRequest is the text a rule reads in the earlier user turns and the tool
// results, without the turns and results that hold none.
func (r systemOneReading) besidesRequest(input config.SystemOneInput) []string {
	texts := slices.Clone(r.historyTexts(input))
	if input.ToolResults {
		texts = append(texts, r.toolResults...)
	}
	return slices.DeleteFunc(texts, func(text string) bool { return strings.TrimSpace(text) == "" })
}

// hasInput reports whether a rule has input to read. A rule that leaves the
// current user turn out has none until the earlier turns or the tool results
// it reads hold some. A rule that reads only the user's text, with the earlier
// turns or tool results it may add, has none when they hold no text: a turn of
// a picture alone, or of tool results the rule leaves out, gives it nothing to
// judge. A rule with nothing to read is not asked, so it does not match; one
// that also reads the answer, the context, earlier turns or media is asked.
func (r systemOneReading) hasInput(rule config.SystemOneRule) bool {
	input := rule.Input
	if len(r.besidesRequest(input)) > 0 {
		return true
	}
	if !input.ReadsRequest() {
		return false
	}
	if input.Answer || input.Context || input.PreviousTurns > 0 || input.PreviousAnswer ||
		input.Image || input.Audio || input.Video {
		return true
	}
	return strings.TrimSpace(r.request) != ""
}

// unread is why a full-coverage rule misses part of its input, which it then
// resolves as on_unscanned says. Only the input the rule reads counts.
func (r systemOneReading) unread(rule config.SystemOneRule) string {
	switch {
	case !rule.FullCoverage():
		return ""
	case r.requestIncomplete && rule.Input.ReadsRequest(), r.historyIncomplete && rule.Input.ReadsHistory():
		return unreadUserContent
	case r.toolResultsIncomplete && rule.Input.ToolResults:
		return unreadToolResult
	case r.contextIncomplete && rule.Input.Context:
		return unreadToolResult
	case r.imagesIncomplete && rule.Input.Image:
		return unreadImage
	case r.videosIncomplete && rule.Input.Video:
		return unreadVideo
	case r.answerIncomplete && rule.Input.Answer:
		return unreadAnswer
	}
	return ""
}

// askedRule is one rule a stage asks: a systemone rule, or an application
// rule compiled into one, which publishes its matches and values under its
// application type and shares its preset's question with the stage's other
// rules of the preset. path is where the configuration asks it when that is
// not a rule (fusion grounding). unread is why it misses part of its input,
// empty when it reads it all. minCoverage is the share of a long input's
// windows best_effort must have read to decide on them.
type askedRule struct {
	signalType  string
	rule        config.SystemOneRule
	preset      string
	failClosed  bool
	path        string
	unread      string
	minCoverage float64
	// fallbacks is whether an application rule goes down its deployment's
	// fallbacks (config.ApplicationRule.FailsOver); a systemone rule always
	// does.
	fallbacks bool
}

func systemOneAsked(rule config.SystemOneRule) askedRule {
	return askedRule{signalType: config.SignalTypeSystemOne, rule: rule}
}

func applicationAsked(rule config.ApplicationRule) askedRule {
	return askedRule{
		signalType: rule.Type, rule: rule.Rule, preset: rule.Preset, failClosed: rule.FailClosed, minCoverage: rule.MinCoverage,
		fallbacks: rule.FailsOver,
	}
}

// failsOver reports whether the rule's question is asked of its deployment's
// fallbacks when the deployment gives no answer.
func (a askedRule) failsOver() bool {
	return a.signalType == config.SignalTypeSystemOne || a.fallbacks
}

// questionID is the ID of the question whose answer the rule reads.
func (a askedRule) questionID() string {
	if a.preset != "" {
		return presetQuestionID(a.preset)
	}
	return SystemOneQuestionID(a.rule.Name)
}

// systemOneCall is the rules a stage asks one deployment about one state.
// requestAlone is whether that state is the request text and nothing else.
type systemOneCall struct {
	deployment string
	// fallbackChain includes the primary and is set for rules that fail over
	// only (askedRule.failsOver). For these calls, request keeps the rule's
	// input before any deployment's routing view is applied.
	fallbackChain []string
	// sections are what a fallback call's text state renders, when its rules
	// read one (input.render: text): each deployment bounds them to its own
	// view, so a long earlier turn never pushes the current one out.
	sections     []textSection
	request      modelservice.Request
	rules        []askedRule
	requestAlone bool
	// scan is the guard scan a window call reads a window of, and window
	// that window's index.
	scan   *guardScan
	window int
	// reread is whether the window reads part of the input again: the larger
	// window it reads again answered its questions, so its failure leaves
	// none of them unknown.
	reread bool
	// verdict keys the window's answers in windowVerdicts; nil for a call
	// whose answers are not kept.
	verdict *windowVerdictKey
}

type systemOneCallResult struct {
	response   modelservice.Response
	answeredBy string // Configured deployment that returned a failover-enabled response.

	// imagesLeftOut is whether answeredBy read fewer images than the call carried.
	imagesLeftOut bool
}

// systemOneCalls groups rules by the deployment that answers them and the
// state they read, in rule order: every rule of a stage goes to its
// deployment in one call, a batch with an entry per state when it reads
// several. A rule that does not read its whole input reads the routing view
// of its state, and a guard rule whose input is longer than one window reads
// it in windows: the scans returned, whose windows windowReaders reads.
func (c *Classifier) systemOneCalls(rules []askedRule, reading systemOneReading) ([]*systemOneCall, []*guardScan) {
	var calls []*systemOneCall
	var scans []*guardScan
	for _, asked := range rules {
		if !reading.hasInput(asked.rule) {
			continue
		}
		asked.unread = reading.unread(asked.rule)
		deployment := c.Config.SystemOneRuleDeployment(asked.rule)
		var chain []string
		if asked.failsOver() && len(c.Config.ModelDeployments[deployment].Fallbacks) != 0 {
			chain = c.Config.DecisionDeploymentChain(deployment)
		}
		state := reading.state(asked.rule)
		if images, dropped := c.newestImages(deployment, state.Images); dropped && len(chain) == 0 {
			state.Images = images
			if asked.unread == "" && asked.rule.FullCoverage() {
				asked.unread = unreadImage
			}
		}
		var sections []textSection
		switch {
		case guardScanned(asked):
			if scan := c.guardScanOf(&scans, deployment, state, reading); scan != nil {
				scan.rules = append(scan.rules, asked)
				continue
			}
		case len(chain) > 0 && !asked.rule.FullCoverage() && asked.rule.Input.RendersText():
			sections = reading.textSections(asked.rule.Input)
		case len(chain) == 0 && !asked.rule.FullCoverage():
			if asked.rule.Input.RendersText() {
				sections := reading.textSections(asked.rule.Input)
				budget, headShare := c.routingViewBudget(deployment, sectionTexts(sections)...)
				state.State = boundedTextState(sections, budget, headShare)
			} else {
				budget, headShare := c.routingViewBudget(deployment, stateTexts(state)...)
				state = boundedState(state, budget, headShare)
			}
		}
		index := slices.IndexFunc(calls, func(call *systemOneCall) bool {
			return call.scan == nil && call.deployment == deployment && sameState(call.request, state) &&
				(len(call.fallbackChain) > 0) == (len(chain) > 0) &&
				(len(chain) == 0 || call.rules[0].rule.FullCoverage() == asked.rule.FullCoverage())
		})
		if index < 0 {
			calls = append(calls, &systemOneCall{deployment: deployment, fallbackChain: chain, request: state, requestAlone: state.Parts == nil && state.State == reading.request})
			index = len(calls) - 1
		}
		if calls[index].sections == nil {
			calls[index].sections = sections
		}
		calls[index].rules = append(calls[index].rules, asked)
	}
	return calls, scans
}

// guardScanOf is the scan of state on deployment among scans, a new one when
// there is none, or nil when the state fits one window.
func (c *Classifier) guardScanOf(scans *[]*guardScan, deployment string, state modelservice.Request, reading systemOneReading) *guardScan {
	for _, scan := range *scans {
		if scan.deployment == deployment && sameState(scan.whole, state) {
			return scan
		}
	}
	scan := newGuardScan(deployment, state, c.scanWindowBudget(deployment))
	if scan == nil {
		return nil
	}
	scan.requestAlone = state.Parts == nil && state.State == reading.request
	*scans = append(*scans, scan)
	return scan
}

func sameState(a, b modelservice.Request) bool {
	if a.State != b.State || len(a.Parts) != len(b.Parts) || !slices.Equal(a.Images, b.Images) || !slices.Equal(a.Videos, b.Videos) {
		return false
	}
	for name, text := range a.Parts {
		if other, ok := b.Parts[name]; !ok || other != text {
			return false
		}
	}
	return true
}

// evaluateSystemOneSignals asks every used request-stage rule, one call per
// deployment, with the request as it came as the current turn. Calls to
// different deployments run in parallel. A rule that names no deployment
// asks the decision model, like the application signals whose call it joins.
// A failed or late call leaves its signals unknown; it never fails the
// request.
func (c *Classifier) evaluateSystemOneSignals(
	ctx context.Context,
	results *SignalResults,
	mu *sync.Mutex,
	reading systemOneReading,
	usedSignals map[string]bool,
) {
	if ctx == nil {
		ctx = context.Background()
	}
	start := time.Now()
	var rules []askedRule
	for _, rule := range c.Config.SystemOneRules {
		if rule.EffectiveStage() == config.SystemOneStageRequest && signalRuleUsed(usedSignals, config.SignalTypeSystemOne, rule.Name) {
			rules = append(rules, systemOneAsked(rule))
		}
	}
	c.askSystemOneRules(ctx, results, mu, rules, reading)
	mu.Lock()
	results.Metrics.SystemOne.ExecutionTimeMs = float64(time.Since(start).Microseconds()) / 1000.0
	mu.Unlock()
}

// ResponseInput is what a response-stage rule reads: the request that was
// answered, the model's answer and its grounding context (retrieved
// documents and tool results), and the conversation of the request.
type ResponseInput struct {
	Request string
	Answer  string
	Context string
	// ContextIncomplete marks tool-result content omitted from Context.
	ContextIncomplete bool
	PriorUserMessages []string
	Turns             []ConversationTurn
	ToolResultTexts   []string
	// ToolResultsIncomplete is whether a tool result held content that is
	// not text, which ToolResultTexts leaves out.
	ToolResultsIncomplete bool
	Images                []string
	Videos                []string
	// AnswerIncomplete is whether the answer carried client-visible output
	// that is not text, such as a generated image, which Answer leaves out.
	AnswerIncomplete bool
}

func (input ResponseInput) reading() systemOneReading {
	return systemOneReading{
		request: input.Request, history: input.PriorUserMessages, turns: input.Turns, toolResults: input.ToolResultTexts,
		toolResultsIncomplete: input.ToolResultsIncomplete, answer: input.Answer, answerIncomplete: input.AnswerIncomplete,
		context: input.Context, contextIncomplete: input.ContextIncomplete, images: input.Images, videos: input.Videos,
	}
}

func newResponseSignalResults() *SignalResults {
	return &SignalResults{
		SignalConfidences: map[string]float64{}, SignalValues: map[string]float64{}, SignalErrors: map[string]string{},
		SignalSpans: map[string][]modelservice.Span{},
	}
}

// askSystemOneRules asks rules about reading. Rules read only the images a
// decision model decodes. A rule with only unreadable input is not asked and
// resolves as its on_unscanned says.
func (c *Classifier) askSystemOneRules(ctx context.Context, results *SignalResults, mu *sync.Mutex, rules []askedRule, reading systemOneReading) {
	reading.images, reading.imagesIncomplete = decodedImages(reading.images)
	reading.videos, reading.videosIncomplete = decodedVideos(reading.videos)
	for _, asked := range rules {
		if reading.hasInput(asked.rule) {
			continue
		}
		mu.Lock()
		if reason := reading.unread(asked.rule); reason != "" {
			c.recordGuardRead(results, asked, false)
			c.resolveUnread(results, asked, c.Config.SystemOneRuleDeployment(asked.rule), reason)
		}
		results.skipQuestion(asked, QuestionNoInput)
		mu.Unlock()
	}
	calls, scans := c.systemOneCalls(rules, reading)
	work := make([]func(), 0, len(calls))
	for _, call := range calls {
		work = append(work, func() { c.evaluateSystemOneDeployment(ctx, results, mu, call) })
	}
	readers, release := c.windowReaders(ctx, scans)
	work = append(work, readers...)
	modelservice.Fan(ctx, len(work), func(i int) { work[i]() })
	release()
	// Signals the request abandoned decide nothing, and the calls they cut
	// short are no guard's failure.
	if modelservice.SignalsAbandoned(ctx) {
		return
	}
	for _, scan := range scans {
		c.applyScan(results, mu, scan)
	}
}

// undecodedImage reports an image no decision model decodes: one that was
// not inline, an empty entry, or another format such as GIF. The codec is the
// one that reads the medium downstream, so it answers what decodes.
func undecodedImage(image string) bool {
	return !systemonecodec.DecodesImage(image)
}

// undecodedVideo reports a video no decision model decodes: one that was
// not inline, an empty entry, or another format.
func undecodedVideo(video string) bool {
	return !systemonecodec.DecodesVideo(video)
}

// decodedImages keeps the images a decision model decodes and reports
// whether it left one out.
func decodedImages(images []string) ([]string, bool) {
	kept := slices.DeleteFunc(slices.Clone(images), undecodedImage)
	return kept, len(kept) < len(images)
}

// newestImages keeps the last limits.max_images images of a deployment's card
// and reports whether it left one out.
func (c *Classifier) newestImages(deployment string, images []string) ([]string, bool) {
	card, ok := c.deploymentCard(deployment)
	if !ok || card.MaxImages <= 0 || len(images) <= card.MaxImages {
		return images, false
	}
	return slices.Clone(images[len(images)-card.MaxImages:]), true
}

// decodedVideos keeps the videos a decision model decodes and reports
// whether an input video is one no decision model decodes.
func decodedVideos(videos []string) ([]string, bool) {
	kept := slices.DeleteFunc(slices.Clone(videos), undecodedVideo)
	return kept, len(kept) < len(videos)
}

func (c *Classifier) evaluateSystemOneDeployment(
	ctx context.Context,
	results *SignalResults,
	mu *sync.Mutex,
	call *systemOneCall,
) {
	c.askCall(ctx, results, mu, call, nil)
}

// askCall sends one call, hands its response to observe (when set), and
// applies each rule's answer to results.
func (c *Classifier) askCall(
	ctx context.Context,
	results *SignalResults,
	mu *sync.Mutex,
	call *systemOneCall,
	observe func(modelservice.Response, error),
) {
	result, latency, err := c.sendCall(ctx, call)
	mu.Lock()
	defer mu.Unlock()
	if observe != nil {
		observe(result.response, err)
	}
	if modelservice.SignalsAbandoned(ctx) {
		return
	}
	c.applyCall(results, call, result, err, latency)
}

// sendCall asks one call's questions and returns the answers, how long the
// call took, and why there are none.
func (c *Classifier) sendCall(ctx context.Context, call *systemOneCall) (systemOneCallResult, float64, error) {
	deployment, rules := call.deployment, call.rules
	// The deployment's scan budget keeps a stage's questions to it in one
	// call: a full-coverage rule reads its input whole, up to the budget, and
	// any other only its first tokens.
	request := call.request
	request.MaxTokens = c.Config.ModelDeployments[deployment].ScanBudget()
	request.Questions = callQuestions(rules)
	started := time.Now()
	result, waited, err := c.sendSystemOneQuestions(ctx, call, request)
	if waited && call.scan != nil {
		call.scan.markWaited(err == nil)
	}
	if err != nil && !answersGivenUp(ctx) && !call.reread {
		// No answer response owns these unknowns. Count each rule once under its
		// configured primary, not once per failed deployment attempt.
		modelservice.RecordUnknown(deployment, modelservice.ErrorReason(err), len(rules))
	}
	return result, time.Since(started).Seconds(), err
}

func (c *Classifier) sendSystemOneQuestions(ctx context.Context, call *systemOneCall, request modelservice.Request) (systemOneCallResult, bool, error) {
	if len(call.fallbackChain) > 0 {
		result, err := c.sendSystemOneFailover(ctx, call, request)
		return result, false, err
	}
	deployment := call.deployment
	remote := c.Config.IsSystemOneDeployment(deployment)
	// Each attempt has the rules' timeout of its own: a request that waits
	// for capacity (on_signal_overload) waits within the stage's deadline.
	response, waited, err := c.askUntilCapacity(ctx, deployment, func(asking context.Context) (modelservice.Response, error) {
		callCtx, cancel := systemOneCallContext(asking, call.rules, remote, c.Config.ModelDeployments[deployment].CallTimeout())
		defer cancel()
		return c.askDecisionDeployment(callCtx, deployment, request)
	})
	return systemOneCallResult{response: response}, waited, err
}

func (c *Classifier) askDecisionDeployment(ctx context.Context, deployment string, request modelservice.Request) (modelservice.Response, error) {
	if c.Config.IsSystemOneDeployment(deployment) {
		return askSystemOneDeployment(ctx, c.systemOne(), deployment, request)
	}
	if card, ok := c.decisionTaskCard(deployment); ok {
		return modelservice.ExecuteQuestions(ctx, c.decider(), deployment, card, request)
	}
	if c.models != nil && c.models.runtime != nil && c.models.runtime.Services() != nil {
		return modelservice.Response{}, modelservice.ErrUnavailable
	}
	return c.decider().Decide(ctx, deployment, request)
}

// answersGivenUp reports a call cancelled because its answers are no longer
// needed, rather than one its deployment left unanswered: the request
// abandoned its signals, a window decided the stage's scans, or a scan's
// re-plan reads the window in a larger one.
func answersGivenUp(ctx context.Context) bool {
	cause := context.Cause(ctx)
	return modelservice.SignalsAbandoned(ctx) || errors.Is(cause, errScanDecided) || errors.Is(cause, errWindowReplaced)
}

// applyCall applies each rule's answer in one call's response to results.
func (c *Classifier) applyCall(results *SignalResults, call *systemOneCall, result systemOneCallResult, err error, latency float64) {
	deployment := call.deployment
	if result.answeredBy != "" {
		// The responding deployment owns per-rule unknowns and fail-closed
		// logs, even when its response leaves some rules unanswered.
		deployment = result.answeredBy
	}
	recordPrivacyEvidence(results, call, result.response, err)
	for _, asked := range call.rules {
		if result.imagesLeftOut && asked.unread == "" && asked.rule.FullCoverage() {
			asked.unread = unreadImage
		}
		rule := asked.rule
		key := signalConfidenceKey(asked.signalType, rule.Name)
		c.recordSignalExtraction(asked.signalType, rule.Name, latency)
		if err != nil {
			c.recordGuardRead(results, asked, false)
			results.SignalErrors[key] = systemOneSignalErrorPrefix + modelservice.ErrorReason(err)
			recordSignalErrorDeployment(results, key, deployment)
			c.applyFailClosed(results, asked, deployment, modelservice.ErrorReason(err))
			continue
		}
		answer, ok := result.response.Answers[asked.questionID()]
		// A full-coverage rule reads its whole input, and only an answer that
		// attests complete coverage proves it did. The card-backed path
		// derives that requirement in ExecuteQuestions, but a direct decider
		// can return a plausible answer without covering the input, so its
		// answer is unread here. A window call has its own coverage check: it
		// reads one window and applyScan merges what the windows read.
		uncovered := ok && call.scan == nil && asked.unread == "" && answer.Error == "" && rule.FullCoverage() && answer.InputCoverage != "complete"
		if !ok || answer.Error != "" || uncovered {
			c.recordGuardRead(results, asked, false)
			reason := answer.Error
			switch {
			case !ok:
				reason = "missing_answer"
			case uncovered:
				reason = "input_coverage_unknown"
			}
			if ok && rule.FullCoverage() && unscanned(reason) {
				switch rule.EffectiveOnUnscanned() {
				case config.SystemOneUnscannedMatch, config.SystemOneUnscannedNoMatch:
					c.applyUnscanned(results, asked, deployment, reason)
					continue
				}
			}
			results.SignalErrors[key] = systemOneSignalErrorPrefix + reason
			recordSignalErrorDeployment(results, key, deployment)
			modelservice.RecordUnknown(deployment, reason, 1)
			c.applyFailClosed(results, asked, deployment, reason)
			continue
		}
		c.recordGuardRead(results, asked, true)
		if c.resolveUnreadCall(results, asked, deployment, answer) {
			continue
		}
		c.applyRuleAnswer(results, asked, answer)
		if result.answeredBy != "" {
			if results.SignalDeployments == nil {
				results.SignalDeployments = make(map[string]string)
			}
			results.SignalDeployments[key] = result.answeredBy
		}
	}
}

// resolveUnreadCall preserves a decisive finding from a complete reading
// within a guard scan or within the readable text of an incomplete answer.
func (c *Classifier) resolveUnreadCall(results *SignalResults, asked askedRule, deployment string, answer modelservice.Answer) bool {
	canKeepMatch := guardScanned(asked) || asked.unread == unreadAnswer
	if asked.unread == "" || (canKeepMatch && answer.InputCoverage == "complete" && decidedBy(asked, []windowAnswer{{answer: answer}})) {
		return false
	}
	return c.resolveUnread(results, asked, deployment, asked.unread)
}

// recordGuardRead counts the coverage of a guard rule that read its input
// in one call: all of it, or none.
func (c *Classifier) recordGuardRead(results *SignalResults, asked askedRule, read bool) {
	if !guardScanned(asked) {
		return
	}
	if read {
		c.recordScanCoverage(results, asked, 1, 1)
	} else {
		c.recordScanCoverage(results, asked, 0, 1)
	}
}

// applyRuleAnswer publishes a rule's answer and records what it matched.
func (c *Classifier) applyRuleAnswer(results *SignalResults, asked askedRule, answer modelservice.Answer) {
	rule := asked.rule
	for _, matched := range applySystemOneAnswer(results, asked.signalType, rule, answer) {
		results.appendMatched(asked.signalType, rule, matched)
		c.recordSignalMatch(asked.signalType, matched)
	}
	if rule.Question.Type == config.SystemOneQuestionSpan && results.SignalSpans != nil {
		if spans := matchedSpans(rule, answer); len(spans) > 0 {
			results.SignalSpans[signalConfidenceKey(asked.signalType, rule.Name)] = spans
		}
	}
}

// callQuestions are the questions a call asks: each systemone rule's own and
// each preset's once, which reads the options every rule asking it reads (a
// family's trained form answers it when it covers them).
func callQuestions(rules []askedRule) []modelservice.Question {
	var questions []modelservice.Question
	for _, asked := range rules {
		id := asked.questionID()
		index := slices.IndexFunc(questions, func(question modelservice.Question) bool { return question.ID == id })
		if index < 0 {
			questions = append(questions, askedQuestion(asked))
			continue
		}
		questions[index].Reads = mergeReads(questions[index].Reads, ruleReads(asked.rule))
	}
	return questions
}

// askedQuestion is the question a rule asks: a full-coverage rule reads its
// whole input, which ExecuteQuestions requires proof of, and any other only
// its first tokens.
func askedQuestion(asked askedRule) modelservice.Question {
	rule := asked.rule
	question := SystemOneQuestion(asked.questionID(), rule.Question)
	question.TaskID, question.Stage = config.SignalTypeSystemOne, rule.EffectiveStage()
	if asked.preset != "" {
		question.TaskID = modelservice.PresetTask(asked.preset)
		question.Reads = ruleReads(rule)
	}
	question.Truncate = !rule.FullCoverage()
	return question
}

// ruleReads are the options a rule reads: its labels, or nil, every option,
// for a rule without labels, whose conditions may name any.
func ruleReads(rule config.SystemOneRule) []string {
	if len(rule.Labels) == 0 {
		return nil
	}
	return slices.Clone(rule.Labels)
}

// mergeReads joins the options two askers read; nil is every option.
func mergeReads(reads, more []string) []string {
	if reads == nil || more == nil {
		return nil
	}
	merged := slices.Clone(reads)
	for _, label := range more {
		if !slices.Contains(merged, label) {
			merged = append(merged, label)
		}
	}
	return merged
}

// unscanned reports whether an answer failed because the model could not
// read the whole input.
func unscanned(reason string) bool {
	switch reason {
	case "scan_budget_exceeded", "input_coverage_unknown", "max_length_exceeded", "partial_scan", unreadToolResult, unreadUserContent, unreadImage:
		return true
	}
	return false
}

// applyUnscanned resolves a full-coverage rule whose model could not read
// the whole input as its on_unscanned says, when that is not unknown: the
// rule and its counted labels match, or nothing does. An unscanned answer
// has no values, so a condition's own predicate resolves the match as the
// condition without one does. reason is the model's error code, which the
// match is logged under.
func (c *Classifier) applyUnscanned(results *SignalResults, asked askedRule, deployment, reason string) {
	if asked.rule.EffectiveOnUnscanned() != config.SystemOneUnscannedMatch {
		return
	}
	c.appendPolicyMatches(results, asked)
	c.recordSignalFailClosed(asked.signalType, asked.rule.Name, deployment, reason)
}

// resolveUnread resolves a full-coverage rule that read only part of its
// input as its on_unscanned says, and reports whether that settled it:
// best_effort leaves the rule to decide on what it read. reason is why part
// went unread, which a match is logged under and an unknown rule's error
// names.
func (c *Classifier) resolveUnread(results *SignalResults, asked askedRule, deployment, reason string) bool {
	policy := asked.rule.EffectiveOnUnscanned()
	// A systemone rule reads its input in one call, so best_effort has no
	// read part to decide on and reads as unknown, as the docs say.
	if policy == config.SystemOneUnscannedBestEffort && asked.signalType == config.SignalTypeSystemOne {
		policy = config.SystemOneUnscannedUnknown
	}
	switch policy {
	case config.SystemOneUnscannedMatch:
		c.applyUnscanned(results, asked, deployment, reason)
	case config.SystemOneUnscannedNoMatch:
	case config.SystemOneUnscannedUnknown:
		key := signalConfidenceKey(asked.signalType, asked.rule.Name)
		results.SignalErrors[key] = systemOneSignalErrorPrefix + reason
		recordSignalErrorDeployment(results, key, deployment)
		c.applyFailClosed(results, asked, deployment, reason)
	default:
		return false
	}
	return true
}

func recordSignalErrorDeployment(results *SignalResults, key, deployment string) {
	if deployment == "" {
		return
	}
	if results.SignalErrorDeployments == nil {
		results.SignalErrorDeployments = make(map[string]string)
	}
	results.SignalErrorDeployments[key] = deployment
}

// applyFailClosed resolves a fail-closed rule whose deployment gave no answer
// as a match: a guard whose model is down does not pass the request. The
// signal error stays, and SignalErrorMatches marks the match as policy rather
// than evidence, so a decision's rules.on_unknown still decides it. reason is
// why there is no answer, which the match is logged under.
func (c *Classifier) applyFailClosed(results *SignalResults, asked askedRule, deployment, reason string) {
	if !asked.failClosed {
		return
	}
	if results.SignalErrorMatches == nil {
		results.SignalErrorMatches = make(map[string]bool)
	}
	results.SignalErrorMatches[signalConfidenceKey(asked.signalType, asked.rule.Name)] = true
	c.appendPolicyMatches(results, asked)
	c.recordSignalFailClosed(asked.signalType, asked.rule.Name, deployment, reason)
}

// appendPolicyMatches matches a rule and its counted labels without an
// answer to read them from.
func (c *Classifier) appendPolicyMatches(results *SignalResults, asked askedRule) {
	rule := asked.rule
	var matched []string
	if rule.MatchesItself() {
		matched = append(matched, rule.Name)
	}
	for _, label := range rule.CountedLabels() {
		matched = append(matched, rule.Name+":"+label)
	}
	for _, reference := range matched {
		results.appendMatched(asked.signalType, rule, reference)
		c.recordSignalMatch(asked.signalType, reference)
	}
}

// askSystemOneDeployment asks a systemone deployment's remote API. Without
// its client the questions stay unknown.
func askSystemOneDeployment(ctx context.Context, remote modelservice.Remote, deployment string, request modelservice.Request) (modelservice.Response, error) {
	if remote == nil {
		return modelservice.Response{}, modelservice.ErrUnavailable
	}
	card, ok := remote.Card(deployment)
	if !ok {
		return modelservice.Response{}, modelservice.ErrUnknownDeployment
	}
	return modelservice.ExecuteQuestions(ctx, remote, deployment, card, request)
}

// systemOneCallContext bounds a deployment's call by the shortest timeout its
// rules set. Questions to a model_runtime decision model that set none join
// the stage's other questions to it, so they take its deadline rather than
// the default timeout. Questions to a systemone deployment travel with the
// stage's other questions too, but a rule without a timeout takes the
// deployment's own, else the default: the remote API's latency is its own.
// Once the stage sends a call, its questions wait for it as long as its
// latest caller does: a timeout bounds the wait for the other askers, never
// an answer of a call the stage waits for anyway (modelservice.Bundle).
func systemOneCallContext(ctx context.Context, rules []askedRule, remote bool, deploymentTimeout time.Duration) (context.Context, context.CancelFunc) {
	var timeout time.Duration
	for _, asked := range rules {
		rule := asked.rule
		if rule.Deployment == "" && rule.TimeoutMs == 0 && !remote {
			continue
		}
		t := rule.EffectiveTimeout()
		if remote && rule.TimeoutMs == 0 && deploymentTimeout > 0 {
			t = deploymentTimeout
		}
		if timeout == 0 || t < timeout {
			timeout = t
		}
	}
	if timeout == 0 {
		return context.WithCancel(ctx)
	}
	return context.WithTimeout(ctx, timeout)
}

// SystemOneQuestion converts a configured question to the runtime request form.
func SystemOneQuestion(id string, question config.SystemOneQuestion) modelservice.Question {
	converted := modelservice.Question{ID: id, Type: question.Type, Instructions: question.Instructions, Threshold: question.Threshold, Head: question.Head}
	for _, choice := range question.Choices {
		converted.Choices = append(converted.Choices, modelservice.Choice{Key: choice.Key, Description: choice.Description})
	}
	for _, label := range question.Labels {
		converted.Labels = append(converted.Labels, modelservice.Choice{Key: label.Key, Description: label.Description})
	}
	converted.Levels = append(converted.Levels, question.Levels...)
	return converted
}

// applySystemOneAnswer publishes an answer's values and returns the matched
// references: the rule name when the rule matches itself, and "rule:label"
// for each matching option (choice) or label (set, span). A value is
// published under "<type>:<rule>" (P(yes), the expected level, the highest
// probability of a counted label, or for a choice rule without labels the
// chosen option's) and under "<type>:<rule>:<label>" for every option or
// label.
func applySystemOneAnswer(results *SignalResults, signalType string, rule config.SystemOneRule, answer modelservice.Answer) []string {
	key := signalConfidenceKey(signalType, rule.Name)
	predicate := rule.EffectivePredicate()
	publish := func(name string, value float64) {
		results.SignalValues[name] = value
		results.SignalConfidences[name] = value
	}
	switch rule.Question.Type {
	case config.SystemOneQuestionNoul:
		publish(key, answer.Noul)
		if predicateMatches(answer.Noul, predicate) {
			return []string{rule.Name}
		}
	case config.SystemOneQuestionScore:
		results.SignalValues[key] = answer.Score
		results.SignalConfidences[key] = maxProbability(answer.Probabilities)
		if predicateMatches(answer.Score, predicate) {
			return []string{rule.Name}
		}
	case config.SystemOneQuestionSet, config.SystemOneQuestionSpan:
		return applyLabelledAnswer(rule, answer, predicate, key, publish)
	default:
		return applyChoiceAnswer(rule, answer, predicate, key, publish)
	}
	return nil
}

// applyChoiceAnswer publishes each option's probability, and under the rule
// itself the highest of its labels' (the chosen option's for a rule without
// labels), and returns the matching options. With two options and a
// predicate, the predicate is an operating point: an option matches when its
// own probability satisfies it, whichever option the model chose. Otherwise
// the chosen option matches, when the predicate (a confidence floor) holds
// for its probability. The rule matches when a matching option is one of its
// labels.
func applyChoiceAnswer(rule config.SystemOneRule, answer modelservice.Answer, predicate *config.NumericPredicate, key string, publish func(string, float64)) []string {
	for option, probability := range answer.Probabilities {
		publish(key+":"+option, probability)
	}
	best := answer.Probabilities[answer.Choice]
	if len(rule.Labels) > 0 {
		best = 0
		for _, label := range rule.Labels {
			best = max(best, answer.Probabilities[label])
		}
	}
	publish(key, best)
	var matched []string
	if predicate != nil && len(rule.Question.Choices) == 2 {
		for _, option := range rule.Question.OptionKeys() {
			if predicateMatches(answer.Probabilities[option], predicate) {
				matched = append(matched, rule.Name+":"+option)
			}
		}
	} else {
		chosen := answer.Probabilities[answer.Choice]
		if answer.Choice == "" || (predicate != nil && !predicateMatches(chosen, predicate)) {
			return nil
		}
		matched = []string{rule.Name + ":" + answer.Choice}
	}
	for _, reference := range matched {
		if slices.Contains(rule.Labels, strings.TrimPrefix(reference, rule.Name+":")) {
			return append(matched, rule.Name)
		}
	}
	return matched
}

// applyLabelledAnswer publishes each Set label's probability, or each Span
// label's most probable span (0 when the model found none), and the highest
// of the counted labels under the rule itself. A label matches when its
// probability (a Set) or one of its spans' (a Span) meets the predicate, or
// without one when the model selected it or found a span of it; an ignored
// label never does. The rule matches when a counted label does.
func applyLabelledAnswer(rule config.SystemOneRule, answer modelservice.Answer, predicate *config.NumericPredicate, key string, publish func(string, float64)) []string {
	counted := rule.CountedLabels()
	var matched []string
	best, matchesItself := 0.0, false
	for _, label := range rule.Question.Labels {
		probability, found := labelEvidence(rule.Question.Type, answer, label.Key, predicate)
		publish(key+":"+label.Key, probability)
		if !slices.Contains(counted, label.Key) {
			continue
		}
		best = max(best, probability)
		if found {
			matched = append(matched, rule.Name+":"+label.Key)
			matchesItself = true
		}
	}
	publish(key, best)
	if matchesItself {
		matched = append([]string{rule.Name}, matched...)
	}
	return matched
}

// labelEvidence is one label's published probability and whether it
// matches.
func labelEvidence(questionType string, answer modelservice.Answer, label string, predicate *config.NumericPredicate) (float64, bool) {
	if questionType == config.SystemOneQuestionSet {
		probability := answer.Probabilities[label]
		if predicate == nil {
			return probability, slices.Contains(answer.Selected, label)
		}
		return probability, predicateMatches(probability, predicate)
	}
	best, found := 0.0, false
	for _, span := range answer.Spans {
		if span.Label != label {
			continue
		}
		best = max(best, span.Probability)
		found = found || predicate == nil || predicateMatches(span.Probability, predicate)
	}
	return best, found
}

// matchedSpans are the spans of an answer a span rule matches: those of its
// counted labels that satisfy its predicate, or all of them without one.
func matchedSpans(rule config.SystemOneRule, answer modelservice.Answer) []modelservice.Span {
	counted := rule.CountedLabels()
	predicate := rule.EffectivePredicate()
	var spans []modelservice.Span
	for _, span := range answer.Spans {
		if slices.Contains(counted, span.Label) && (predicate == nil || predicateMatches(span.Probability, predicate)) {
			spans = append(spans, span)
		}
	}
	return spans
}

func maxProbability(probabilities map[string]float64) float64 {
	best := 0.0
	for _, probability := range probabilities {
		if probability > best {
			best = probability
		}
	}
	return best
}
