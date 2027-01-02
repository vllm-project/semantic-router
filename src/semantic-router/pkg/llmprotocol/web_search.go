package llmprotocol

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"
)

// Web search runs on both vendors' backends, as a tool of each one's own:
// OpenAI's hosted web_search on a Responses backend and Anthropic's
// web_search_20250305 on a Messages one. A request's web search tool reaches
// a backend that runs the other vendor's as that tool, and the search the
// reply records comes back to the client in its own API's form.
const (
	// AnthropicWebSearchTool is the version of Anthropic's tool a Responses
	// client's web search is sent as.
	AnthropicWebSearchTool = "web_search_20250305"
	webSearchToolName      = "web_search"

	// A search translated for a client carries the other vendor's ID behind
	// one of these prefixes, which marks it when the client sends it back:
	// neither vendor's backend can take a search the other ran.
	TranslatedResponsesSearchPrefix = "ws_srvtoolu_"
	TranslatedAnthropicSearchPrefix = "srvtoolu_ws_"
)

// IsResponsesWebSearchType reports whether a Responses tool type is OpenAI's
// hosted web search, in any of its versions.
func IsResponsesWebSearchType(toolType string) bool {
	switch toolType {
	case "web_search", "web_search_2025_08_26", "web_search_preview", "web_search_preview_2025_03_11":
		return true
	}
	return false
}

// IsWebSearchTool reports whether tool is OpenAI's hosted web search or
// Anthropic's web search.
func IsWebSearchTool(tool Tool) bool {
	if tool.Kind != ToolKindServer {
		return false
	}
	toolType := serverToolType(tool.Raw)
	if tool.ServerToolFormat() == OpenAIResponsesV1 {
		return IsResponsesWebSearchType(toolType)
	}
	return strings.HasPrefix(toolType, "web_search_")
}

// TranslateWebSearchTool writes a web search tool as the other vendor's for
// target, reporting false when target's API has none. Both keep the allowed
// domains and approximate user location; the settings the other tool lacks
// are left out: the Responses tool's search_context_size and
// external_web_access, and the Anthropic tool's max_uses and blocked_domains.
func TranslateWebSearchTool(tool Tool, target WireFormat) (Tool, bool) {
	if !IsWebSearchTool(tool) || tool.ServerToolFormat() == target {
		return tool, false
	}
	var definition struct {
		Filters *struct {
			AllowedDomains json.RawMessage `json:"allowed_domains"`
		} `json:"filters"`
		AllowedDomains json.RawMessage            `json:"allowed_domains"`
		UserLocation   map[string]json.RawMessage `json:"user_location"`
	}
	if json.Unmarshal(tool.Raw, &definition) != nil {
		return tool, false
	}
	translated := map[string]any{}
	format := target
	switch target {
	case AnthropicMessagesV1:
		translated["type"], translated["name"] = AnthropicWebSearchTool, webSearchToolName
		if definition.Filters != nil && isJSONArray(definition.Filters.AllowedDomains) {
			translated["allowed_domains"] = definition.Filters.AllowedDomains
		}
		format = ""
	case OpenAIResponsesV1:
		translated["type"] = webSearchToolName
		if isJSONArray(definition.AllowedDomains) {
			translated["filters"] = map[string]json.RawMessage{"allowed_domains": definition.AllowedDomains}
		}
	default:
		return tool, false
	}
	if location := searchLocation(definition.UserLocation); location != nil {
		translated["user_location"] = location
	}
	raw, err := json.Marshal(translated)
	if err != nil {
		return tool, false
	}
	return Tool{Kind: ToolKindServer, Name: webSearchToolName, Raw: raw, RawFormat: format}, true
}

// searchLocation keeps the approximate location fields both tools share,
// without the empty ones Anthropic rejects.
func searchLocation(fields map[string]json.RawMessage) map[string]string {
	location := map[string]string{}
	for _, name := range []string{"city", "region", "country", "timezone"} {
		var value string
		if json.Unmarshal(fields[name], &value) == nil && value != "" {
			location[name] = value
		}
	}
	if len(location) == 0 {
		return nil
	}
	location["type"] = "approximate"
	return location
}

// ServerToolPurpose reports whether a request is made for its server tools:
// they are its only tools, as in Claude Code's WebSearch call, or its
// tool_choice names one. Such a request never reaches a backend without them,
// since its answer would be made up. One whose tool_choice is none calls no
// tool, so it only carries them.
func ServerToolPurpose(request Request) bool {
	if request.ToolChoice.Mode == ToolChoiceNone {
		return false
	}
	server, only := false, true
	for _, tool := range request.Tools {
		if tool.Kind != ToolKindServer {
			only = false
			continue
		}
		server = true
		if request.ToolChoice.Mode == ToolChoiceNamed && request.ToolChoice.Name == tool.Name {
			return true
		}
	}
	return server && only
}

// WebSearchHint is what a refused web search says about LossyFieldWebSearchTool:
// the setting that accepts the loss, or, for a request made for the search,
// that the setting never drops it there.
func WebSearchHint(purpose bool) string {
	if purpose {
		return "; " + LossyFieldWebSearchTool + " in allow_lossy_translation never drops a tool the request is made for" +
			" (its only tool, or the one its tool_choice forces), since the answer would be made up"
	}
	return OptInHint(LossyFieldWebSearchTool)
}

// ProjectServerTools sends a backend the server tools it runs, which runs
// tells by the wire format a tool is written in:
//   - a tool the backend runs reaches it as written;
//   - a web search tool reaches a backend that runs the other vendor's as
//     that tool, and a Responses backend is asked for each search's sources,
//     which a Messages client receives as its results;
//   - a web search tool the backend runs in neither form is left out when the
//     operator accepts LossyFieldWebSearchTool, unless the request is made for
//     it (ServerToolPurpose);
//   - refuse refuses any other tool, or keeps it for a later check by
//     returning nil.
func ProjectServerTools(
	request Request,
	target WireFormat,
	accepted []string,
	runs func(WireFormat) bool,
	refuse func(Tool) error,
) (Request, Diagnostics, error) {
	var diagnostics Diagnostics
	projected := request
	tools := make([]Tool, 0, len(request.Tools))
	changed := false
	purpose := ServerToolPurpose(request)
	for _, tool := range request.Tools {
		if tool.Kind != ToolKindServer || runs(tool.ServerToolFormat()) {
			tools = append(tools, tool)
			continue
		}
		if translated, ok := TranslateWebSearchTool(tool, target); ok && runs(translated.ServerToolFormat()) {
			tools, changed = append(tools, translated), true
			projected.IncludeWebSearchSources = projected.IncludeWebSearchSources || target == OpenAIResponsesV1
			diagnostics = append(diagnostics, Diagnostic{
				Source: request.Trusted.SourceFormat, Target: target, Field: LossyFieldWebSearchTool, Action: DiagnosticApproximated,
				Reason: fmt.Sprintf("the web search tool is sent as the %s API's own, without the settings it lacks", target.APIName()),
			})
			continue
		}
		if IsWebSearchTool(tool) && !purpose && slices.Contains(accepted, LossyFieldWebSearchTool) {
			changed = true
			diagnostics = append(diagnostics, Diagnostic{
				Source: request.Trusted.SourceFormat, Target: target, Field: LossyFieldWebSearchTool, Action: DiagnosticDropped,
				Reason: "the web search tool is left out, so the model answers without searching",
			})
			continue
		}
		if err := refuse(tool); err != nil {
			return request, nil, err
		}
		tools = append(tools, tool)
	}
	if changed {
		projected.Tools = tools
		projected.Generation++ // The source envelope still carries the tools as sent.
	}
	return projected, diagnostics, nil
}

// ProjectCitationHistory sends a Messages backend the earlier turns without
// the URL citations on their text, such as those OpenAI's web search attaches:
// Anthropic takes only the citations of its own search, which index results
// it encrypted. The cited text stays.
func ProjectCitationHistory(request Request, target WireFormat) (Request, Diagnostics) {
	if target != AnthropicMessagesV1 {
		return request, nil
	}
	cited := false
	for _, message := range request.Messages {
		for _, content := range message.Content {
			cited = cited || len(content.Citations) > 0
		}
	}
	if !cited {
		return request, nil
	}
	projected := request
	projected.Messages = make([]Message, len(request.Messages))
	for index, message := range request.Messages {
		message.Content = slices.Clone(message.Content)
		for contentIndex := range message.Content {
			message.Content[contentIndex].Citations = nil
		}
		projected.Messages[index] = message
	}
	projected.Generation++ // The source envelope still carries the citations.
	return projected, Diagnostics{{
		Source: request.Trusted.SourceFormat, Target: target, Field: "content.citations", Action: DiagnosticDropped,
		Reason: "URL citations in earlier turns are left out for a Messages backend, which takes only those of its own search; the cited text stays",
	}}
}

// DropTranslatedSearches leaves out of a request's history the searches the
// Router translated for its client, which neither vendor's backend can take:
// OpenAI does not know the call, and Anthropic needs the encrypted results
// only its own search returns. The answers that used them stay, without the
// citations the Router wrote for such a search in the same message.
func DropTranslatedSearches(request *Request) Diagnostics {
	holds := func(message Message) bool { return slices.ContainsFunc(message.Content, isTranslatedSearch) }
	if !slices.ContainsFunc(request.Messages, holds) {
		return nil
	}
	uncited := false
	messages := make([]Message, 0, len(request.Messages))
	for _, message := range request.Messages {
		if holds(message) {
			// translated: the message holds a search the Router wrote in
			// Anthropic's form, the only one it writes citations beside.
			translated := false
			message.Content = slices.DeleteFunc(slices.Clone(message.Content), func(content Content) bool {
				drop := isTranslatedSearch(content)
				translated = translated || drop && content.ServerToolFormat() == AnthropicMessagesV1
				return drop
			})
			if len(message.Content) == 0 {
				continue
			}
			if translated {
				for index := range message.Content {
					if message.Content[index].Kind != ContentText {
						continue
					}
					var removed bool
					message.Content[index].Raw, removed = withoutTranslatedCitations(message.Content[index])
					uncited = uncited || removed
				}
			}
		}
		messages = append(messages, message)
	}
	request.Messages = messages
	request.Generation++ // The source bytes still carry the searches.
	diagnostics := Diagnostics{{
		Source: request.Trusted.SourceFormat, Field: "content.server_tool", Action: DiagnosticDropped,
		Reason: "searches the Router translated from another vendor's are left out of the history, as no backend can take them",
	}}
	if uncited {
		diagnostics = append(diagnostics, Diagnostic{
			Source: request.Trusted.SourceFormat, Field: "content.citations", Action: DiagnosticDropped,
			Reason: "citations the Router wrote for a translated search are left out with it; the cited text stays",
		})
	}
	return diagnostics
}

// withoutTranslatedCitations takes out of a text block's Anthropic citations
// those the Router writes for a translated search: a
// web_search_result_location with no encrypted_index, as only Anthropic can
// index its own results. The Router writes the index as the empty string; a
// client may send it back as null or leave it out. It keeps every other
// citation, and reports whether it took any out.
func withoutTranslatedCitations(content Content) (json.RawMessage, bool) {
	if len(content.Raw) == 0 || content.ServerToolFormat() != AnthropicMessagesV1 {
		return content.Raw, false
	}
	var citations []json.RawMessage
	if json.Unmarshal(content.Raw, &citations) != nil {
		return content.Raw, false
	}
	kept := make([]json.RawMessage, 0, len(citations))
	for _, citation := range citations {
		var location struct {
			Type           string `json:"type"`
			EncryptedIndex string `json:"encrypted_index"`
		}
		if json.Unmarshal(citation, &location) == nil && location.Type == "web_search_result_location" &&
			location.EncryptedIndex == "" {
			continue
		}
		kept = append(kept, citation)
	}
	switch {
	case len(kept) == len(citations):
		return content.Raw, false
	case len(kept) == 0:
		return nil, true
	}
	encoded, err := json.Marshal(kept)
	if err != nil {
		return content.Raw, false
	}
	return encoded, true
}

func isTranslatedSearch(content Content) bool {
	if content.Kind != ContentServerTool {
		return false
	}
	var block struct {
		ID        string `json:"id"`
		ToolUseID string `json:"tool_use_id"`
	}
	if json.Unmarshal(content.Raw, &block) != nil {
		return false
	}
	if content.ServerToolFormat() == OpenAIResponsesV1 {
		return strings.HasPrefix(block.ID, TranslatedResponsesSearchPrefix)
	}
	return strings.HasPrefix(block.ID, TranslatedAnthropicSearchPrefix) ||
		strings.HasPrefix(block.ToolUseID, TranslatedAnthropicSearchPrefix)
}
