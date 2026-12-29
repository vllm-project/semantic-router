package protocolcodec

import (
	"bytes"
	"encoding/json"
	"fmt"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// OpenAI's Responses API labels an assistant message with phase: commentary
// for text between tool calls, final_answer for the answer. Clients such as
// Codex send the label back with the history, since a model can do worse
// without it. The Router carries it between a Responses client and a
// Responses backend in both directions. Chat Completions and Messages have no
// such label. A request that loses it on the way to such a backend says so. A
// reply to such a client doesn't, since the Router sets it again when the
// history comes back (llmprotocol.NameAssistantPhases).

// decodeResponsesInputPhase reads the label of a history message item. OpenAI
// labels only assistant messages, so a label on any other message stays
// unsupported, as before labels were carried; null leaves it unset.
func decodeResponsesInputPhase(item responsesItemWire) (llmprotocol.MessagePhase, error) {
	phase, present, err := decodeResponsesPhase(item.Phase)
	if !present {
		return "", nil
	}
	if role, roleErr := canonicalRole(item.Role); roleErr != nil || role != llmprotocol.RoleAssistant {
		return "", rejectUnsupportedRequestField("input.phase", item.Phase)
	}
	if err != nil {
		return "", llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_input_phase", "input.phase must be commentary or final_answer", nil)
	}
	return phase, nil
}

// decodeResponsesOutputPhase reads an output message's label. A label the
// Router does not know is dropped with a diagnostic rather than failing the
// reply, so a new OpenAI label cannot break every answer.
func decodeResponsesOutputPhase(item responsesItemWire, policy llmprotocol.Policy, diagnostics *llmprotocol.Diagnostics) llmprotocol.MessagePhase {
	phase, present, err := decodeResponsesPhase(item.Phase)
	if present && err != nil {
		appendProviderFieldOmission(diagnostics, policy, llmprotocol.OpenAIResponsesV1, "output.phase", "the message phase is not commentary or final_answer")
	}
	return phase
}

// decodeResponsesPhase reads a Responses message label; present is false for
// a missing or null one.
func decodeResponsesPhase(raw json.RawMessage) (phase llmprotocol.MessagePhase, present bool, err error) {
	if len(raw) == 0 || bytes.Equal(bytes.TrimSpace(raw), []byte("null")) {
		return "", false, nil
	}
	if err := json.Unmarshal(raw, &phase); err != nil {
		return "", true, err
	}
	if !phase.Valid() {
		return "", true, fmt.Errorf("unknown message phase %q", phase)
	}
	return phase, true, nil
}

func encodeResponsesPhase(phase llmprotocol.MessagePhase) json.RawMessage {
	if phase == "" {
		return nil
	}
	encoded, _ := json.Marshal(phase)
	return encoded
}

// hasMessagePhases reports a history label that a Chat or Messages backend
// cannot receive.
func hasMessagePhases(request llmprotocol.Request) bool {
	for _, message := range request.Messages {
		if message.Phase != "" {
			return true
		}
	}
	return false
}

// messagePhaseDiagnostics reports the label of a streamed item that the Router
// does not know, and that no client will see.
func (decoder *responsesStreamDecoder) messagePhaseDiagnostics(body json.RawMessage) llmprotocol.Diagnostics {
	var item responsesItemWire
	if json.Unmarshal(body, &item) != nil {
		return nil
	}
	var diagnostics llmprotocol.Diagnostics
	decodeResponsesOutputPhase(item, decoder.policy, &diagnostics)
	return diagnostics
}
