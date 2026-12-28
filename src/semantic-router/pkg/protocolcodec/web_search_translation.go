package protocolcodec

import (
	"encoding/json"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// A web search the backend ran reaches the client in its own API's form:
//   - A Responses client receives Anthropic's server_tool_use and
//     web_search_tool_result blocks as one web_search_call item, whose sources
//     are the results, and Anthropic's citations as url_citation annotations
//     spanning the text they annotate.
//   - A Messages client receives a web_search_call item as the two blocks,
//     whose results are the call's sources, and the answer's url_citation
//     annotations as web_search_result_location citations of the text each
//     spans. A buffered reply titles each result by the citations of it; a
//     stream has none by then, and titles it by its URL.
//
// A translated search carries the other vendor's ID behind a prefix that
// marks it when the client sends it back (see llmprotocol.DropTranslatedSearches).

type anthropicSearchBlock struct {
	Type  string `json:"type"`
	ID    string `json:"id"`
	Name  string `json:"name"`
	Input struct {
		Query string `json:"query"`
	} `json:"input"`
	ToolUseID string          `json:"tool_use_id"`
	Content   json.RawMessage `json:"content"`
}

type anthropicSearchUseWire struct {
	Type  string            `json:"type"`
	ID    string            `json:"id"`
	Name  string            `json:"name"`
	Input map[string]string `json:"input"`
}

type anthropicSearchResultBlockWire struct {
	Type      string `json:"type"`
	ToolUseID string `json:"tool_use_id"`
	Content   any    `json:"content"`
}

type anthropicSearchResultWire struct {
	Type             string `json:"type"`
	Title            string `json:"title"`
	URL              string `json:"url"`
	EncryptedContent string `json:"encrypted_content"`
}

type anthropicSearchErrorWire struct {
	Type      string `json:"type"`
	ErrorCode string `json:"error_code"`
}

type anthropicSearchCitationWire struct {
	Type           string `json:"type"`
	URL            string `json:"url"`
	Title          string `json:"title"`
	CitedText      string `json:"cited_text"`
	EncryptedIndex string `json:"encrypted_index"`
}

type responsesSearchCallWire struct {
	ID     string                     `json:"id"`
	Type   string                     `json:"type"`
	Status string                     `json:"status"`
	Action *responsesSearchActionWire `json:"action,omitempty"`
}

type responsesSearchActionWire struct {
	Type    string                      `json:"type"`
	Query   string                      `json:"query,omitempty"`
	Queries []string                    `json:"queries,omitempty"`
	URL     string                      `json:"url,omitempty"`
	Sources []responsesSearchSourceWire `json:"sources,omitempty"`
}

type responsesSearchSourceWire struct {
	Type string `json:"type"`
	URL  string `json:"url"`
}

// decodeAnthropicSearchBlock reads a block of Anthropic's web search: its
// server_tool_use call or its web_search_tool_result.
func decodeAnthropicSearchBlock(content *llmprotocol.Content) (anthropicSearchBlock, bool) {
	var block anthropicSearchBlock
	if content == nil || content.Kind != llmprotocol.ContentServerTool || content.ServerToolFormat() != llmprotocol.AnthropicMessagesV1 ||
		json.Unmarshal(content.Raw, &block) != nil {
		return block, false
	}
	return block, block.Type == "server_tool_use" && block.Name == "web_search" || block.Type == "web_search_tool_result"
}

// decodeResponsesSearchCall reads a web_search_call item.
func decodeResponsesSearchCall(content *llmprotocol.Content) (responsesSearchCallWire, bool) {
	var call responsesSearchCallWire
	if content == nil || content.Kind != llmprotocol.ContentServerTool || content.ServerToolFormat() != llmprotocol.OpenAIResponsesV1 ||
		json.Unmarshal(content.Raw, &call) != nil {
		return call, false
	}
	return call, call.Type == "web_search_call"
}

func translatedResponsesSearchID(toolUseID string) string {
	return llmprotocol.TranslatedResponsesSearchPrefix + strings.TrimPrefix(toolUseID, "srvtoolu_")
}

func translatedAnthropicSearchID(callID string) string {
	return llmprotocol.TranslatedAnthropicSearchPrefix + strings.TrimPrefix(callID, "ws_")
}

func responsesSearchContent(call responsesSearchCallWire) llmprotocol.Content {
	raw, _ := json.Marshal(call)
	return llmprotocol.Content{Kind: llmprotocol.ContentServerTool, Raw: raw, RawFormat: llmprotocol.OpenAIResponsesV1}
}

// responsesSearchStart is the web_search_call item an Anthropic search opens,
// as OpenAI streams one before it completes.
func responsesSearchStart(use anthropicSearchBlock) llmprotocol.Content {
	return responsesSearchContent(responsesSearchCallWire{ID: translatedResponsesSearchID(use.ID), Type: "web_search_call", Status: "in_progress"})
}

// responsesSearchCall writes an Anthropic search, and its result when there
// is one, as a completed web_search_call item. An error result fails it.
func responsesSearchCall(use anthropicSearchBlock, result *anthropicSearchBlock) llmprotocol.Content {
	action := &responsesSearchActionWire{Type: "search", Query: use.Input.Query}
	if use.Input.Query != "" {
		action.Queries = []string{use.Input.Query}
	}
	call := responsesSearchCallWire{ID: translatedResponsesSearchID(use.ID), Type: "web_search_call", Status: "completed", Action: action}
	if result != nil {
		var results []anthropicSearchResultWire
		if json.Unmarshal(result.Content, &results) != nil {
			call.Status = "failed"
		}
		for _, found := range results {
			if found.URL != "" {
				action.Sources = append(action.Sources, responsesSearchSourceWire{Type: "url", URL: found.URL})
			}
		}
	}
	return responsesSearchContent(call)
}

// anthropicSearchBlocks writes a web_search_call item as Anthropic's two
// blocks. Its results are the call's sources, or the URLs the answer cites
// when the backend returned none, titled as the citations title them.
func anthropicSearchBlocks(call responsesSearchCallWire, cited []llmprotocol.Citation) []llmprotocol.Content {
	id := translatedAnthropicSearchID(call.ID)
	query := ""
	if call.Action != nil {
		query = call.Action.Query
		if query == "" && len(call.Action.Queries) > 0 {
			query = call.Action.Queries[0]
		}
		if query == "" {
			query = call.Action.URL
		}
	}
	use, _ := json.Marshal(anthropicSearchUseWire{Type: "server_tool_use", ID: id, Name: "web_search", Input: map[string]string{"query": query}})
	var content any = anthropicSearchErrorWire{Type: "web_search_tool_result_error", ErrorCode: "unavailable"}
	if call.Status != "failed" {
		titles := map[string]string{}
		var urls []string
		for _, citation := range cited {
			if _, seen := titles[citation.URL]; !seen {
				urls = append(urls, citation.URL)
			}
			if titles[citation.URL] == "" {
				titles[citation.URL] = citation.Title
			}
		}
		if call.Action != nil && len(call.Action.Sources) > 0 {
			urls = urls[:0]
			for _, source := range call.Action.Sources {
				urls = append(urls, source.URL)
			}
		}
		results := make([]anthropicSearchResultWire, 0, len(urls))
		for _, url := range urls {
			title := titles[url]
			if title == "" {
				title = url
			}
			results = append(results, anthropicSearchResultWire{Type: "web_search_result", Title: title, URL: url})
		}
		content = results
	}
	result, _ := json.Marshal(anthropicSearchResultBlockWire{Type: "web_search_tool_result", ToolUseID: id, Content: content})
	return []llmprotocol.Content{
		{Kind: llmprotocol.ContentServerTool, Raw: use},
		{Kind: llmprotocol.ContentServerTool, Raw: result},
	}
}

// urlCitations reads the URL citations Anthropic attached to a text block as
// citations spanning its text.
func urlCitations(raw json.RawMessage, text string) []llmprotocol.Citation {
	var wire []anthropicSearchCitationWire
	if json.Unmarshal(raw, &wire) != nil {
		return nil
	}
	end := int64(utf8.RuneCountInString(text))
	citations := make([]llmprotocol.Citation, 0, len(wire))
	for _, citation := range wire {
		if citation.URL != "" {
			citations = append(citations, llmprotocol.Citation{URL: citation.URL, Title: citation.Title, EndIndex: end})
		}
	}
	return citations
}

// anthropicCitations writes URL citations as Anthropic's citations of the text
// each spans. Only Anthropic can index its own results, so the index is empty.
func anthropicCitations(citations []llmprotocol.Citation, text string) json.RawMessage {
	runes := []rune(text)
	bound := func(index int64) int64 { return min(max(index, 0), int64(len(runes))) }
	wire := make([]anthropicSearchCitationWire, 0, len(citations))
	for _, citation := range citations {
		start, end := bound(citation.StartIndex), bound(citation.EndIndex)
		wire = append(wire, anthropicSearchCitationWire{
			Type: "web_search_result_location", URL: citation.URL, Title: citation.Title,
			CitedText: string(runes[start:max(start, end)]),
		})
	}
	raw, _ := json.Marshal(wire)
	return raw
}

// translateSearches writes the searches and citations a reply records for a
// client of target's API, reporting whether any changed.
func translateSearches(response llmprotocol.Response, target llmprotocol.WireFormat) (llmprotocol.Response, bool) {
	translated := response
	changed := false
	switch target {
	case llmprotocol.OpenAIResponsesV1:
		translated.Output, changed = searchesForResponses(response.Output)
	case llmprotocol.AnthropicMessagesV1:
		translated.Output, changed = searchesForAnthropic(response.Output)
	}
	if changed {
		translated.Generation++ // The provider's bytes still carry the other vendor's form.
	}
	return translated, changed
}

func searchesForResponses(output []llmprotocol.OutputItem) ([]llmprotocol.OutputItem, bool) {
	changed := false
	items := make([]llmprotocol.OutputItem, 0, len(output))
	for _, item := range output {
		contents := make([]llmprotocol.Content, 0, len(item.Content))
		calls := map[string]int{}
		uses := map[string]anthropicSearchBlock{}
		for _, content := range item.Content {
			block, ok := decodeAnthropicSearchBlock(&content)
			switch {
			case ok && block.Type == "server_tool_use":
				calls[block.ID], uses[block.ID] = len(contents), block
				contents, changed = append(contents, responsesSearchCall(block, nil)), true
				continue
			case ok:
				if index, found := calls[block.ToolUseID]; found {
					contents[index] = responsesSearchCall(uses[block.ToolUseID], &block)
				}
				changed = true
				continue
			case content.Kind == llmprotocol.ContentText && len(content.Raw) > 0:
				content.Citations = append(append([]llmprotocol.Citation(nil), content.Citations...), urlCitations(content.Raw, content.Text)...)
				content.Raw, changed = nil, true
			}
			contents = append(contents, content)
		}
		item.Content = contents
		items = append(items, item)
	}
	return items, changed
}

func searchesForAnthropic(output []llmprotocol.OutputItem) ([]llmprotocol.OutputItem, bool) {
	var cited []llmprotocol.Citation
	searched := false
	for _, item := range output {
		for _, content := range item.Content {
			cited = append(cited, content.Citations...)
			_, isCall := decodeResponsesSearchCall(&content)
			searched = searched || isCall
		}
	}
	if !searched {
		return output, false
	}
	items := make([]llmprotocol.OutputItem, 0, len(output))
	for _, item := range output {
		contents := make([]llmprotocol.Content, 0, len(item.Content))
		for _, content := range item.Content {
			if call, ok := decodeResponsesSearchCall(&content); ok {
				contents = append(contents, anthropicSearchBlocks(call, cited)...)
				continue
			}
			if content.Kind == llmprotocol.ContentText && len(content.Citations) > 0 {
				content.Raw, content.Citations = anthropicCitations(content.Citations, content.Text), nil
			}
			contents = append(contents, content)
		}
		item.Content = contents
		items = append(items, item)
	}
	return items, true
}

// searchTranslatingEncoder translates the searches and citations of a stream
// for a client of target's API before its encoder writes them.
type searchTranslatingEncoder struct {
	llmprotocol.StreamEncoder
	target llmprotocol.WireFormat

	// For a Responses client: the item each Anthropic search call opened, by
	// its ID; the result items folded into them; and the citations of each
	// text block, held until it completes and its span is known.
	calls     map[string]*translatedSearch
	absorbed  map[int]bool
	citations map[streamContentKey][]llmprotocol.Citation
	runes     map[streamContentKey]int64

	// For a Messages client: each web_search_call item held until it
	// completes with its query and sources, whether any was, and the text of
	// each block for the citations to quote.
	searches map[int]json.RawMessage
	searched bool
	results  int
	texts    map[streamContentKey]*strings.Builder
}

const searchResultItems = 1 << 30

type translatedSearch struct {
	item int
	use  anthropicSearchBlock
	done bool
}

func newSearchTranslatingEncoder(encoder llmprotocol.StreamEncoder, target llmprotocol.WireFormat) llmprotocol.StreamEncoder {
	return &searchTranslatingEncoder{
		StreamEncoder: encoder, target: target,
		calls: map[string]*translatedSearch{}, absorbed: map[int]bool{},
		citations: map[streamContentKey][]llmprotocol.Citation{}, runes: map[streamContentKey]int64{},
		searches: map[int]json.RawMessage{}, texts: map[streamContentKey]*strings.Builder{},
	}
}

func (encoder *searchTranslatingEncoder) Push(event llmprotocol.Event) ([][]byte, llmprotocol.Diagnostics, error) {
	var events []llmprotocol.Event
	switch encoder.target {
	case llmprotocol.OpenAIResponsesV1:
		events = encoder.forResponses(event)
	case llmprotocol.AnthropicMessagesV1:
		events = encoder.forAnthropic(event)
	default:
		events = []llmprotocol.Event{event}
	}
	var frames [][]byte
	var diagnostics llmprotocol.Diagnostics
	for _, translated := range events {
		pushed, pushedDiagnostics, err := encoder.StreamEncoder.Push(translated)
		frames, diagnostics = append(frames, pushed...), append(diagnostics, pushedDiagnostics...)
		if err != nil {
			return frames, diagnostics, err
		}
	}
	return frames, diagnostics, nil
}

func (encoder *searchTranslatingEncoder) forResponses(event llmprotocol.Event) []llmprotocol.Event {
	key := contentKey(event)
	switch event.Type {
	case llmprotocol.EventOutputItemStarted:
		block, ok := decodeAnthropicSearchBlock(event.Content)
		if ok && block.Type == "server_tool_use" {
			encoder.calls[block.ID] = &translatedSearch{item: event.ItemIndex, use: block}
			started := responsesSearchStart(block)
			event.Content, event.ItemID = &started, translatedResponsesSearchID(block.ID)
			return []llmprotocol.Event{event}
		}
		if ok {
			// A result completes the call it answers, and has no item of its own.
			encoder.absorbed[event.ItemIndex] = true
			call := encoder.calls[block.ToolUseID]
			if call == nil || call.done {
				return nil
			}
			call.done = true
			completed := responsesSearchCall(call.use, &block)
			return []llmprotocol.Event{{
				Type: llmprotocol.EventOutputItemCompleted, ItemIndex: call.item, ItemID: translatedResponsesSearchID(call.use.ID),
				Role: llmprotocol.RoleAssistant, Content: &completed,
			}}
		}
		encoder.holdCitations(&event, key)
	case llmprotocol.EventOutputTextDelta:
		encoder.runes[key] += int64(utf8.RuneCountInString(event.Delta))
		if encoder.holdCitations(&event, key) && event.Delta == "" {
			return nil
		}
	case llmprotocol.EventOutputItemCompleted:
		if encoder.absorbed[event.ItemIndex] || encoder.openCall(event.ItemIndex) {
			return nil
		}
		return append(encoder.releaseCitations(event.ItemIndex), withoutCitations(event))
	case llmprotocol.EventResponseCompleted, llmprotocol.EventResponseFailed:
		return append(encoder.closeCalls(), event)
	}
	return []llmprotocol.Event{event}
}

// holdCitations takes the Anthropic citations off a text event, reporting
// whether it carried any.
func (encoder *searchTranslatingEncoder) holdCitations(event *llmprotocol.Event, key streamContentKey) bool {
	if event.Content == nil || event.Content.Kind != llmprotocol.ContentText || len(event.Content.Raw) == 0 {
		return false
	}
	encoder.citations[key] = append(encoder.citations[key], urlCitations(event.Content.Raw, "")...)
	content := *event.Content
	content.Raw = nil
	event.Content = &content
	return true
}

// releaseCitations writes the citations held for an item's text blocks, as
// annotations spanning each block's text.
func (encoder *searchTranslatingEncoder) releaseCitations(item int) []llmprotocol.Event {
	var keys []streamContentKey
	for key, citations := range encoder.citations {
		if key.item == item && len(citations) > 0 {
			keys = append(keys, key)
		}
	}
	slices.SortFunc(keys, func(left, right streamContentKey) int { return left.content - right.content })
	var events []llmprotocol.Event
	for _, key := range keys {
		citations := encoder.citations[key]
		spanned := make([]llmprotocol.Citation, len(citations))
		for index, citation := range citations {
			citation.EndIndex = encoder.runes[key]
			spanned[index] = citation
		}
		delete(encoder.citations, key)
		events = append(events, llmprotocol.Event{
			Type: llmprotocol.EventOutputTextDelta, ItemIndex: key.item, ContentIndex: key.content,
			Content: &llmprotocol.Content{Kind: llmprotocol.ContentText, Citations: spanned},
		})
	}
	return events
}

func withoutCitations(event llmprotocol.Event) llmprotocol.Event {
	if event.Content != nil && event.Content.Kind == llmprotocol.ContentText && len(event.Content.Raw) > 0 {
		content := *event.Content
		content.Raw = nil
		event.Content = &content
	}
	return event
}

// openCall reports whether item is a search call still waiting for its
// result, which completes it.
func (encoder *searchTranslatingEncoder) openCall(item int) bool {
	for _, call := range encoder.calls {
		if call.item == item && !call.done {
			return true
		}
	}
	return false
}

// closeCalls completes each search call whose result never came.
func (encoder *searchTranslatingEncoder) closeCalls() []llmprotocol.Event {
	var events []llmprotocol.Event
	for _, call := range encoder.calls {
		if call.done {
			continue
		}
		call.done = true
		completed := responsesSearchCall(call.use, nil)
		events = append(events, llmprotocol.Event{
			Type: llmprotocol.EventOutputItemCompleted, ItemIndex: call.item, ItemID: translatedResponsesSearchID(call.use.ID),
			Role: llmprotocol.RoleAssistant, Content: &completed,
		})
	}
	return events
}

func (encoder *searchTranslatingEncoder) forAnthropic(event llmprotocol.Event) []llmprotocol.Event {
	key := contentKey(event)
	switch event.Type {
	case llmprotocol.EventOutputItemStarted:
		if _, ok := decodeResponsesSearchCall(event.Content); ok {
			encoder.searches[event.ItemIndex] = event.Content.Raw
			return nil
		}
	case llmprotocol.EventOutputItemCompleted:
		started, held := encoder.searches[event.ItemIndex]
		if !held {
			break
		}
		delete(encoder.searches, event.ItemIndex)
		final := &llmprotocol.Content{Kind: llmprotocol.ContentServerTool, Raw: started, RawFormat: llmprotocol.OpenAIResponsesV1}
		if _, ok := decodeResponsesSearchCall(event.Content); ok {
			final = event.Content
		}
		call, _ := decodeResponsesSearchCall(final)
		encoder.searched = true
		blocks := anthropicSearchBlocks(call, nil)
		// The result is an item of its own, numbered past any a provider uses.
		result := searchResultItems + encoder.results
		encoder.results++
		return []llmprotocol.Event{
			{Type: llmprotocol.EventOutputItemStarted, ItemIndex: event.ItemIndex, Role: llmprotocol.RoleAssistant, Content: &blocks[0]},
			{Type: llmprotocol.EventOutputItemCompleted, ItemIndex: event.ItemIndex},
			{Type: llmprotocol.EventOutputItemStarted, ItemIndex: result, Role: llmprotocol.RoleAssistant, Content: &blocks[1]},
			{Type: llmprotocol.EventOutputItemCompleted, ItemIndex: result},
		}
	case llmprotocol.EventOutputTextDelta:
		text := encoder.texts[key]
		if text == nil {
			text = &strings.Builder{}
			encoder.texts[key] = text
		}
		text.WriteString(event.Delta)
		if encoder.searched && event.Content != nil && len(event.Content.Citations) > 0 {
			content := *event.Content
			content.Raw, content.Citations = anthropicCitations(content.Citations, text.String()), nil
			event.Content = &content
		}
	}
	return []llmprotocol.Event{event}
}
