package protocolcodec

import (
	"bytes"
	"encoding/json"
	"slices"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/wirejson"
)

// chatClientMetadata is what a Chat request decode drops from the messages a
// client replays as its library returned them: LiteLLM's
// provider_specific_fields, which holds the reply members its message type
// has no attribute for, and the parse results that the openai SDK's stream
// and parse helpers add, parsed on the message and parsed_arguments on each
// function. No backend reads them, so nobody loses them and none is reported.
type chatClientMetadata struct {
	// body is the request to decode, without the parse results.
	body []byte
	// removed reports whether the decode drops a member, null or not, so the
	// source bytes no longer describe the request.
	removed bool
}

// withoutChatParseResults removes the openai SDK's parse results from the
// messages, which the strict decode would refuse as members the wire contract
// does not declare. A body it cannot rewrite is left to that decode.
func withoutChatParseResults(body []byte, policy llmprotocol.Policy) (chatClientMetadata, error) {
	metadata := chatClientMetadata{body: body}
	if !bytes.Contains(body, []byte(`"parsed`)) {
		return metadata, nil
	}
	// The body is checked as received, so a duplicate member cannot hide
	// behind the rewrite.
	if err := validateClientJSONDocument(body, policy, true, nil); err != nil {
		return metadata, err
	}
	var document map[string]json.RawMessage
	var messages []map[string]json.RawMessage
	if wirejson.Unmarshal(body, &document) != nil || wirejson.Unmarshal(document["messages"], &messages) != nil {
		return metadata, nil
	}
	stripped := chatClientMetadata{}
	for _, message := range messages {
		if err := stripped.removeParseResults(message); err != nil {
			return metadata, nil
		}
	}
	if !stripped.removed {
		return metadata, nil
	}
	encoded, err := json.Marshal(messages)
	if err != nil {
		return metadata, nil
	}
	document["messages"] = encoded
	if stripped.body, err = json.Marshal(document); err != nil {
		return metadata, nil
	}
	return stripped, nil
}

func (metadata *chatClientMetadata) removeParseResults(message map[string]json.RawMessage) error {
	metadata.take(message, "parsed")
	var calls []map[string]json.RawMessage
	if wirejson.Unmarshal(message["tool_calls"], &calls) != nil {
		return nil
	}
	changed := false
	for _, call := range calls {
		var function map[string]json.RawMessage
		if wirejson.Unmarshal(call["function"], &function) != nil ||
			!metadata.take(function, "parsed_arguments") {
			continue
		}
		encoded, err := json.Marshal(function)
		if err != nil {
			return err
		}
		call["function"] = encoded
		changed = true
	}
	if !changed {
		return nil
	}
	encoded, err := json.Marshal(calls)
	message["tool_calls"] = encoded
	return err
}

func (metadata *chatClientMetadata) take(object map[string]json.RawMessage, name string) bool {
	if _, found := object[name]; !found {
		return false
	}
	delete(object, name)
	metadata.removed = true
	return true
}

// noteProviderSpecificFields drops LiteLLM's provider_specific_fields, which
// the message wire declares for upstream replies.
func (metadata *chatClientMetadata) noteProviderSpecificFields(messages []chatMessageWire) {
	metadata.removed = metadata.removed || slices.ContainsFunc(messages, func(message chatMessageWire) bool {
		return len(message.ProviderSpecificFields) > 0
	})
}
