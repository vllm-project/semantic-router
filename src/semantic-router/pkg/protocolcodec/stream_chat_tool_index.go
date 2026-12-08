package protocolcodec

import "encoding/json"

// chatToolIndexAssigner gives a position to each streamed tool call that
// omits "index". Gemini's OpenAI-compatible API streams every call of a
// parallel turn whole, one call per chunk, without an index. Decoded as is,
// each call lands on position 0, and the second call reads as the first one
// changing its ID.
//
// Positions are assigned in three rules:
//   - An explicit index is reserved for its call before any missing index in
//     the same frame is assigned, whatever the order of the array.
//   - A call whose ID is new takes the next free position, unless the latest
//     call was index-less and has no ID yet: a name and an ID that arrive in
//     separate chunks are then one call, so the ID binds to that call.
//   - A call without an ID continues the latest call, or takes a free
//     position when no call has been seen. A name that differs from the
//     latest call's name starts a new call instead, as a call's name never
//     changes: a second call's name and ID may also arrive apart.
type chatToolIndexAssigner struct {
	byID          map[string]int
	hasID         map[int]bool
	names         map[int]string
	reserved      map[int]bool
	next          int
	latest        int
	hasLatest     bool
	latestImplied bool
}

func (assigner *chatToolIndexAssigner) assign(data []byte, choices []chatChunkChoiceWire) {
	if !chatChunkHasToolCalls(choices) {
		return
	}
	var probe struct {
		Choices []struct {
			Delta struct {
				ToolCalls []struct {
					Index *int `json:"index"`
				} `json:"tool_calls"`
			} `json:"delta"`
		} `json:"choices"`
	}
	if json.Unmarshal(data, &probe) != nil || len(probe.Choices) != len(choices) {
		return
	}
	defer func() { assigner.reserved = nil }()
	for choiceIndex := range choices {
		calls := choices[choiceIndex].Delta.ToolCalls
		probed := probe.Choices[choiceIndex].Delta.ToolCalls
		if len(probed) != len(calls) {
			continue
		}
		for callIndex := range probed {
			if probed[callIndex].Index != nil && *probed[callIndex].Index >= 0 {
				assigner.reserve(*probed[callIndex].Index)
			}
		}
	}
	for choiceIndex := range choices {
		calls := choices[choiceIndex].Delta.ToolCalls
		probed := probe.Choices[choiceIndex].Delta.ToolCalls
		if len(probed) != len(calls) {
			continue
		}
		for callIndex := range calls {
			call := &calls[callIndex]
			if probed[callIndex].Index == nil {
				call.Index = assigner.position(call.ID, chatToolCallName(*call))
				assigner.observe(call.ID, chatToolCallName(*call), call.Index, true)
				continue
			}
			assigner.observe(call.ID, chatToolCallName(*call), call.Index, false)
		}
	}
}

func (assigner *chatToolIndexAssigner) reserve(index int) {
	if assigner.reserved == nil {
		assigner.reserved = make(map[int]bool)
	}
	assigner.reserved[index] = true
	assigner.next = max(assigner.next, index+1)
}

// freeSlot is the first position at or after next that no explicit index of
// the current frame names.
func (assigner *chatToolIndexAssigner) freeSlot() int {
	slot := assigner.next
	for assigner.reserved[slot] {
		slot++
	}
	return slot
}

func (assigner *chatToolIndexAssigner) position(id, name string) int {
	if id == "" {
		if !assigner.hasLatest {
			return assigner.freeSlot()
		}
		if latestName := assigner.names[assigner.latest]; name != "" && latestName != "" && name != latestName {
			return assigner.freeSlot()
		}
		return assigner.latest
	}
	if index, found := assigner.byID[id]; found {
		return index
	}
	if assigner.hasLatest && assigner.latestImplied && !assigner.hasID[assigner.latest] {
		return assigner.latest
	}
	return assigner.freeSlot()
}

func (assigner *chatToolIndexAssigner) observe(id, name string, index int, implied bool) {
	if index < 0 {
		return
	}
	if name != "" && assigner.names[index] == "" {
		if assigner.names == nil {
			assigner.names = make(map[int]string)
		}
		assigner.names[index] = name
	}
	if id != "" {
		if assigner.byID == nil {
			assigner.byID = make(map[string]int)
		}
		if _, found := assigner.byID[id]; !found {
			assigner.byID[id] = index
		}
		if assigner.hasID == nil {
			assigner.hasID = make(map[int]bool)
		}
		assigner.hasID[index] = true
	}
	assigner.latest = index
	assigner.hasLatest = true
	assigner.latestImplied = implied
	assigner.next = max(assigner.next, index+1)
}

func chatToolCallName(call chatChunkToolCallWire) string {
	if call.Custom != nil && call.Custom.Name != "" {
		return call.Custom.Name
	}
	return call.Function.Name
}

func chatChunkHasToolCalls(choices []chatChunkChoiceWire) bool {
	for _, choice := range choices {
		if len(choice.Delta.ToolCalls) > 0 {
			return true
		}
	}
	return false
}
