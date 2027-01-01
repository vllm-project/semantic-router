package llmprotocol

// StripTools removes tool controls, the hosted image_generation tool among
// them, and optionally linked calls/results.
//
//nolint:cyclop // Tool history removal walks every closed neutral content variant.
func StripTools(request *Request, stripHistory bool) (bool, int) {
	if request == nil {
		return false, 0
	}
	changed := len(request.Tools) > 0 || request.ImageGeneration != nil || request.ToolChoice.Mode != "" ||
		request.ToolChoice.Name != "" || request.ParallelToolCalls != nil
	request.Tools = nil
	request.ImageGeneration = nil
	request.ToolChoice = ToolChoice{}
	request.ParallelToolCalls = nil
	if !stripHistory {
		return changed, 0
	}
	filtered := make([]Message, 0, len(request.Messages))
	kept := make([]bool, len(request.Messages))
	removed := 0
	for index, message := range request.Messages {
		if message.Role == RoleTool {
			removed++
			changed = true
			continue
		}
		content := make([]Content, 0, len(message.Content))
		for _, block := range message.Content {
			if block.Kind == ContentToolCall || block.Kind == ContentToolResult {
				removed++
				changed = true
				continue
			}
			content = append(content, block)
		}
		if len(content) == 0 {
			if len(message.Content) > 0 {
				removed++
				changed = true
			}
			continue
		}
		message.Content = content
		filtered = append(filtered, message)
		kept[index] = true
	}
	request.Messages = filtered
	request.Instructions = KeepInstructionPositions(request.Instructions, kept)
	return changed, removed
}
