// Package routinginput applies global.router.routing_input: it decides which
// user messages are routing text, past those the agent's harness wrote, and
// cuts configured blocks from that text.
package routinginput

import (
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// Selector is one compiled routing_input configuration. A nil Selector
// selects every message and strips nothing.
type Selector struct {
	skip   []*regexp.Regexp
	blocks []config.RoutingInputStripBlock
	strip  []*regexp.Regexp
}

// maxCachedSelectors bounds the cache across configuration reloads.
const maxCachedSelectors = 16

var cache = struct {
	sync.Mutex
	selectors map[string]*Selector
}{selectors: map[string]*Selector{}}

// For returns the selector for cfg, or nil when cfg changes nothing. Router
// generations with the same settings share one compiled selector. Validation
// rejects settings that do not compile; such settings select nothing here.
func For(cfg config.RoutingInputConfig) *Selector {
	if !cfg.Enabled() {
		return nil
	}
	key := cacheKey(cfg)
	cache.Lock()
	defer cache.Unlock()
	if selector, ok := cache.selectors[key]; ok {
		return selector
	}
	selector, err := Compile(cfg)
	if err != nil {
		return nil
	}
	if len(cache.selectors) >= maxCachedSelectors {
		cache.selectors = map[string]*Selector{}
	}
	cache.selectors[key] = selector
	return selector
}

// Compile compiles cfg without consulting the cache.
func Compile(cfg config.RoutingInputConfig) (*Selector, error) {
	selector := &Selector{blocks: append([]config.RoutingInputStripBlock(nil), cfg.StripBlocks...)}
	for _, pattern := range cfg.SkipUserMessagesMatching {
		compiled, err := regexp.Compile(pattern)
		if err != nil {
			return nil, err
		}
		selector.skip = append(selector.skip, compiled)
	}
	for _, pattern := range cfg.StripMatching {
		compiled, err := regexp.Compile(pattern)
		if err != nil {
			return nil, err
		}
		selector.strip = append(selector.strip, compiled)
	}
	return selector, nil
}

func cacheKey(cfg config.RoutingInputConfig) string {
	var key strings.Builder
	write := func(value string) {
		key.WriteString(strconv.Itoa(len(value)))
		key.WriteByte(':')
		key.WriteString(value)
	}
	for _, pattern := range cfg.SkipUserMessagesMatching {
		write(pattern)
	}
	key.WriteByte('|')
	for _, block := range cfg.StripBlocks {
		write(block.Start)
		write(block.End)
	}
	key.WriteByte('|')
	for _, pattern := range cfg.StripMatching {
		write(pattern)
	}
	return key.String()
}

// Outcome is what routing left out of one request. The removed text serves the
// safety signals and the response cache identity; never log it.
type Outcome struct {
	SkippedMessages int
	StrippedBlocks  int
	// Fallback reports that routing_input left no user message with routing
	// text, so routing read the last user message with text instead of
	// refusing the request. That message is not one the harness wrote.
	Fallback bool
	// MessageIndex is the index of the user message the routing text came
	// from: the last kept user message with routing text, or -1.
	MessageIndex int
	// Stripped holds the blocks cut from that message.
	Stripped []string
	// ExcludedCurrent holds Stripped and the text of every user message after
	// the routing message, which routing skipped or stripped to nothing.
	ExcludedCurrent []string
	// ExcludedPrior holds the user messages before the routing message as sent,
	// skipped ones included.
	ExcludedPrior []string
	// Harness holds the user messages after the routing message that the
	// agent's harness wrote, such as a subagent's report.
	Harness []string
}

// Changed reports whether routing left anything of the request out.
func (o Outcome) Changed() bool {
	return o.SkippedMessages > 0 || o.StrippedBlocks > 0
}

// Walk applies a selector to the user messages of one request, in order.
type Walk struct {
	selector *Selector
	turns    []turn
	// writers are the messages of others than the user, by index.
	writers map[int]Writer
	// routing is the index of the user message the walk routes on, or -1.
	// keep is that of one it routes on although nothing would be left of it,
	// or -1.
	routing, keep int
}

// turn is one user message with text, as sent and as routed.
type turn struct {
	index    int
	text     string
	routed   string
	skipped  bool
	stripped []string
}

// Writer is who wrote a user message.
type Writer int

const (
	// User is the user, or the agent whose task a subagent's conversation
	// carries out.
	User Writer = iota
	// Harness is the agent's harness, with a text of its own, such as a
	// reminder or a subagent's report.
	Harness
	// Summary is the harness too, with a text in place of earlier turns, as
	// after a compaction. It is no instruction, but the instructions after it
	// go on from it.
	Summary
)

// UserText is one user message as routing_input reads it: its index in the
// request, its text, whether text is all it carries, and who wrote it.
type UserText struct {
	Index    int
	Text     string
	TextOnly bool
	Writer   Writer
}

// Walk starts a request walk over the user messages of one request. The walk
// of a nil selector leaves out only what the harness wrote. When none of
// messages would be left with routing text, every one skipped or stripped to
// nothing, the walk routes on the last one that routing_input leaves some of,
// and else on the last with text, so a request is never refused for want of
// routing text.
func (s *Selector) Walk(messages ...UserText) *Walk {
	walk := &Walk{selector: s, writers: map[int]Writer{}, routing: -1, keep: -1}
	for _, message := range messages {
		if message.Writer != User {
			walk.writers[message.Index] = message.Writer
		}
	}
	kept := false
	for _, message := range slices.Backward(messages) {
		routed, _ := s.Strip(message.Text)
		left := routed != "" && (!message.TextOnly || !s.SkipsMessage(message.Text))
		switch {
		case left && (!message.TextOnly || message.Writer == User):
			walk.routing, walk.keep = message.Index, -1
			return walk
		case left && !kept, walk.keep < 0 && message.Text != "":
			walk.routing, walk.keep, kept = message.Index, message.Index, left
		}
	}
	return walk
}

// UserMessage records one user message and returns its routing text and
// whether routing skips it. Only a message whose content is all text can be
// skipped, so its media and tool results keep reaching their signals. The
// message the walk keeps is never skipped: it routes on what the blocks leave
// of it, or on all of it when they leave nothing. A summary is not skipped
// before the message the walk routes on.
func (w *Walk) UserMessage(index int, text string, textOnly bool) (string, bool) {
	if w == nil || text == "" || w.selector == nil && len(w.writers) == 0 {
		return text, false
	}
	current := turn{index: index, text: text}
	switch {
	case index == w.keep:
		if current.routed, current.stripped = w.selector.Strip(text); current.routed == "" {
			current.routed, current.stripped = text, nil
		}
	case textOnly && (w.writers[index] == Harness || w.writers[index] == Summary && index > w.routing || w.selector.SkipsMessage(text)):
		current.skipped = true
	default:
		current.routed, current.stripped = w.selector.Strip(text)
	}
	w.turns = append(w.turns, current)
	return current.routed, current.skipped
}

// Outcome names the routing message and assigns the removed text: the blocks
// cut from the routing message and every user message after it are current
// text, the user messages before it are prior messages.
func (w *Walk) Outcome() Outcome {
	outcome := Outcome{MessageIndex: -1}
	if w == nil {
		return outcome
	}
	routing := -1
	for position, turn := range w.turns {
		if turn.skipped {
			outcome.SkippedMessages++
			continue
		}
		outcome.StrippedBlocks += len(turn.stripped)
		if turn.routed != "" {
			routing = position
		}
	}
	if routing >= 0 {
		outcome.MessageIndex = w.turns[routing].index
		outcome.Stripped = w.turns[routing].stripped
		outcome.Fallback = outcome.MessageIndex == w.keep && w.writers[w.keep] == User
	}
	if !outcome.Changed() {
		return outcome
	}
	for position, turn := range w.turns {
		switch {
		case position < routing:
			outcome.ExcludedPrior = append(outcome.ExcludedPrior, turn.text)
		case position == routing:
			outcome.ExcludedCurrent = append(outcome.ExcludedCurrent, turn.stripped...)
		default:
			outcome.ExcludedCurrent = append(outcome.ExcludedCurrent, turn.text)
			if w.writers[turn.index] != User {
				outcome.Harness = append(outcome.Harness, turn.text)
			}
		}
	}
	return outcome
}

// SkipsMessage reports whether a user message with this text is left out of
// the routing text. Callers decide whether the message carries anything else.
func (s *Selector) SkipsMessage(text string) bool {
	if s == nil || text == "" {
		return false
	}
	for _, pattern := range s.skip {
		if pattern.MatchString(text) {
			return true
		}
	}
	return false
}

// Strip cuts the configured blocks from text, then the matches of the strip
// patterns, in their order. It returns the remaining text, trimmed when
// anything was cut, and what it cut.
func (s *Selector) Strip(text string) (string, []string) {
	if s == nil || text == "" {
		return text, nil
	}
	routed, removed := s.stripBlocks(text)
	cut := false
	for _, pattern := range s.strip {
		routed = pattern.ReplaceAllStringFunc(routed, func(match string) string {
			if match == "" {
				return match
			}
			removed, cut = append(removed, match), true
			return ""
		})
	}
	if cut {
		routed = strings.TrimSpace(routed)
	}
	return routed, removed
}

// stripBlocks cuts the configured blocks from text in one left-to-right pass.
// The earliest start marker opens a block, the block listed first winning a
// tie, and the first matching end marker after it closes the block. A start
// marker without an end marker after it stays, and the pass continues after
// it. It returns the remaining text, trimmed when a block was cut, and the cut
// blocks with their markers.
func (s *Selector) stripBlocks(text string) (string, []string) {
	if len(s.blocks) == 0 {
		return text, nil
	}
	const unknown = -2
	next := make([]int, len(s.blocks))
	for index := range next {
		next[index] = unknown
	}
	var kept strings.Builder
	var removed []string
	keptFrom, position := 0, 0
	for {
		chosen, start := -1, -1
		for index, block := range s.blocks {
			if next[index] == -1 {
				continue
			}
			if next[index] < position {
				offset := strings.Index(text[position:], block.Start)
				if offset < 0 {
					next[index] = -1
					continue
				}
				next[index] = position + offset
			}
			if start < 0 || next[index] < start {
				chosen, start = index, next[index]
			}
		}
		if chosen < 0 {
			break
		}
		block := s.blocks[chosen]
		body := start + len(block.Start)
		offset := strings.Index(text[body:], block.End)
		if offset < 0 {
			// No end marker follows, so no later start of this block closes either.
			next[chosen] = -1
			continue
		}
		end := body + offset + len(block.End)
		kept.WriteString(text[keptFrom:start])
		removed = append(removed, text[start:end])
		keptFrom, position = end, end
	}
	if len(removed) == 0 {
		return text, nil
	}
	kept.WriteString(text[keptFrom:])
	return strings.TrimSpace(kept.String()), removed
}
