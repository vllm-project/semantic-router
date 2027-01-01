package llmprotocol

import "testing"

// A request is made for its server tools when they are its only tools, or
// its tool_choice names one; a request that merely carries one, as Codex
// carries web search beside its own tools, or forbids every tool, is not.
func TestServerToolPurpose(t *testing.T) {
	search := Tool{Kind: ToolKindServer, Name: "web_search", Raw: []byte(`{"type":"web_search_20250305","name":"web_search"}`)}
	function := Tool{Name: "exec_command"}
	cases := map[string]struct {
		request Request
		want    bool
	}{
		"only the search":        {Request{Tools: []Tool{search}}, true},
		"the search and a tool":  {Request{Tools: []Tool{function, search}}, false},
		"the search forced":      {Request{Tools: []Tool{function, search}, ToolChoice: ToolChoice{Mode: ToolChoiceNamed, Name: "web_search"}}, true},
		"another tool forced":    {Request{Tools: []Tool{function, search}, ToolChoice: ToolChoice{Mode: ToolChoiceNamed, Name: "exec_command"}}, false},
		"no server tool":         {Request{Tools: []Tool{function}}, false},
		"no tools":               {Request{}, false},
		"any tool, only servers": {Request{Tools: []Tool{search}, ToolChoice: ToolChoice{Mode: ToolChoiceRequired}}, true},
		"no tool, only servers":  {Request{Tools: []Tool{search}, ToolChoice: ToolChoice{Mode: ToolChoiceNone}}, false},
	}
	for name, test := range cases {
		if got := ServerToolPurpose(test.request); got != test.want {
			t.Errorf("%s: ServerToolPurpose = %t, want %t", name, got, test.want)
		}
	}
}
