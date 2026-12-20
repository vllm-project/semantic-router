package protocolcodec

import (
	"encoding/json"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// A hosted tool's item, such as a web search call, streams to a Responses
// client as written: its added event when it starts, with the progress OpenAI
// streams for it, and its done event with the item as it completed.

// errForeignCitations refuses text citations written for another API, such as
// Anthropic's web search results, which a Responses client has no form for.
var errForeignCitations = llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_server_tool_content",
	"citations a server tool of another API attached to text cannot be sent as Responses annotations", nil)

// responsesHostedProgress is the progress a hosted tool's item streams, by
// item type: the events after its added event, and the one before its done.
var responsesHostedProgress = map[string]struct {
	started   []string
	completed string
}{
	"web_search_call": {
		started:   []string{"response.web_search_call.in_progress", "response.web_search_call.searching"},
		completed: "response.web_search_call.completed",
	},
}

// startResponsesHostedTool sends a hosted tool output's added event, as its
// item reads in progress, and the progress that follows it.
func (encoder *responsesStreamEncoder) startResponsesHostedTool(event llmprotocol.Event, key responsesOutputKey) ([][]byte, error) {
	if event.Content == nil || event.Content.ServerToolFormat() != llmprotocol.OpenAIResponsesV1 {
		return nil, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_server_tool_content",
			"a server tool block written for another API cannot stream as a Responses item", nil)
	}
	item, err := decodeResponsesHostedItem(event.Content.Raw)
	if err != nil {
		return nil, err
	}
	if item.id == "" {
		item.id = encoder.responsesOutputID(event, key, item.itemType)
	}
	encoder.outputIDs[key] = item.id
	encoder.hostedItems[key] = event.Content.Raw
	added, err := item.with(item.id, "in_progress", false)
	if err != nil {
		return nil, err
	}
	index := responsesOutputIndex(encoder.outputIndexes[key])
	frame, err := encoder.encodeResponsesStreamFrame(responsesEventWire{
		Type: "response.output_item.added", Sequence: encoder.nextWireSequence(), OutputIndex: index, Item: added,
	})
	if err != nil {
		return nil, err
	}
	frames := [][]byte{frame}
	for _, progress := range responsesHostedProgress[item.itemType].started {
		frame, err := encoder.encodeResponsesStreamFrame(responsesEventWire{
			Type: progress, Sequence: encoder.nextWireSequence(), ItemID: item.id, OutputIndex: index,
		})
		if err != nil {
			return nil, err
		}
		frames = append(frames, frame)
	}
	return frames, nil
}

// encodeCompletedResponsesHostedTool sends a hosted tool output's last
// progress, which a failed one has none of, and its done event, with the
// item as it completed, or as it started, completed, when its completion
// carries none.
func (encoder *responsesStreamEncoder) encodeCompletedResponsesHostedTool(
	event llmprotocol.Event,
	key responsesOutputKey,
) ([][]byte, llmprotocol.Diagnostics, error) {
	raw := encoder.hostedItems[key]
	if event.Content != nil && event.Content.Kind == llmprotocol.ContentServerTool && len(event.Content.Raw) > 0 {
		raw = event.Content.Raw
	}
	item, err := decodeResponsesHostedItem(raw)
	if err != nil {
		return nil, nil, err
	}
	status := item.status
	if status == "" || status == "in_progress" || status == "searching" {
		status = "completed"
	}
	done, err := item.with(encoder.outputIDs[key], status, true)
	if err != nil {
		return nil, nil, err
	}
	index := encoder.outputIndexes[key]
	var frames [][]byte
	if progress := responsesHostedProgress[item.itemType].completed; progress != "" && status != "failed" {
		frame, frameErr := encoder.encodeResponsesStreamFrame(responsesEventWire{
			Type: progress, Sequence: encoder.nextWireSequence(), ItemID: encoder.outputIDs[key], OutputIndex: responsesOutputIndex(index),
		})
		if frameErr != nil {
			return nil, nil, frameErr
		}
		frames = append(frames, frame)
	}
	encoder.recordResponsesCompletedOutput(index, done)
	frame, err := encoder.encodeResponsesStreamFrame(responsesEventWire{
		Type: "response.output_item.done", Sequence: encoder.nextWireSequence(), OutputIndex: responsesOutputIndex(index), Item: done,
	})
	return append(frames, frame), nil, err
}

// responsesHostedItem is a hosted tool's item as written, with the members a
// stream sets read out.
type responsesHostedItem struct {
	raw              json.RawMessage
	fields           map[string]json.RawMessage
	id, status       string
	itemType         string
	hasAction        bool
	statusWasPresent bool
}

func decodeResponsesHostedItem(raw json.RawMessage) (responsesHostedItem, error) {
	item := responsesHostedItem{raw: raw}
	if err := json.Unmarshal(raw, &item.fields); err != nil || item.fields == nil {
		return item, llmprotocol.NewError(llmprotocol.ErrorInternal, "invalid_hosted_tool_item", "a hosted tool item is not a JSON object", err)
	}
	_ = json.Unmarshal(item.fields["id"], &item.id)
	_ = json.Unmarshal(item.fields["type"], &item.itemType)
	_, item.statusWasPresent = item.fields["status"]
	_ = json.Unmarshal(item.fields["status"], &item.status)
	_, item.hasAction = item.fields["action"]
	return item, nil
}

// with is the item with id and status, and with its action only when
// keepAction is set. An item that already reads so is returned as written.
func (item responsesHostedItem) with(id, status string, keepAction bool) (json.RawMessage, error) {
	if item.id == id && item.status == status && item.statusWasPresent && (keepAction || !item.hasAction) {
		return item.raw, nil
	}
	fields := make(map[string]json.RawMessage, len(item.fields))
	for name, value := range item.fields {
		fields[name] = value
	}
	fields["id"], _ = json.Marshal(id)
	fields["status"], _ = json.Marshal(status)
	if !keepAction {
		delete(fields, "action")
	}
	return json.Marshal(fields)
}
