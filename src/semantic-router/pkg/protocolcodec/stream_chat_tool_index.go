package protocolcodec

import (
	"encoding/json"
	"slices"
)

// chatToolIndexAssigner gives a position to each streamed tool call that
// omits "index". Gemini's OpenAI-compatible API streams every call of a
// parallel turn whole, one call per chunk, without an index. Decoded as is,
// each call lands on position 0, and the second call reads as the first one
// changing its ID.
//
// Explicit indexes in a frame are reserved first, whatever the array order.
// Then each index-less call is placed:
//   - A known ID rejoins its call.
//   - A new ID completes the earliest pending call, an index-less call still
//     waiting for its ID, unless the two carry different names. Otherwise it
//     starts a new call.
//   - A call without an ID continues the latest call. A name starts a new call
//     instead when the latest call already has a different name, or has its
//     name and ID both: a call's name never changes and is sent once.
type chatToolIndexAssigner struct {
	byID      map[string]int
	hasID     map[int]bool
	names     map[int]string
	pending   []int
	reserved  map[int]bool
	next      int
	latest    int
	hasLatest bool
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
			}
			assigner.observe(call.ID, chatToolCallName(*call), call.Index)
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
	if id != "" {
		if index, found := assigner.byID[id]; found {
			return index
		}
		for _, index := range assigner.pending {
			if pendingName := assigner.names[index]; name == "" || pendingName == "" || name == pendingName {
				return index
			}
		}
		return assigner.freeSlot()
	}
	if !assigner.hasLatest {
		return assigner.openSlot()
	}
	if latestName := assigner.names[assigner.latest]; name != "" && latestName != "" &&
		(name != latestName || assigner.hasID[assigner.latest]) {
		return assigner.openSlot()
	}
	return assigner.latest
}

// openSlot takes a free position for a new call without an ID. The call is
// pending until its ID arrives, so a later chunk with only the ID completes it.
func (assigner *chatToolIndexAssigner) openSlot() int {
	slot := assigner.freeSlot()
	assigner.pending = append(assigner.pending, slot)
	return slot
}

func (assigner *chatToolIndexAssigner) observe(id, name string, index int) {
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
		assigner.pending = slices.DeleteFunc(assigner.pending, func(pending int) bool { return pending == index })
	}
	assigner.latest = index
	assigner.hasLatest = true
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
