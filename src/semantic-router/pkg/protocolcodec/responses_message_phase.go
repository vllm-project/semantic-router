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
// Responses backend in both directions, and drops it with a diagnostic where
// the other side is Chat Completions or Messages, which have no such label.

const messagePhaseDroppedReason = "the client format has no message phases"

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

// projectMessagePhases drops the labels of a reply's messages on its way to a
// client format that has none, and reports the loss once.
func projectMessagePhases(source, target llmprotocol.WireFormat, response *llmprotocol.Response) llmprotocol.Diagnostics {
	if target == llmprotocol.OpenAIResponsesV1 {
		return nil
	}
	dropped := false
	for index := range response.Output {
		if response.Output[index].Phase != "" {
			response.Output[index].Phase = ""
			dropped = true
		}
	}
	if !dropped {
		return nil
	}
	return llmprotocol.Diagnostics{{
		Source: source, Target: target, Field: "output.phase",
		Action: llmprotocol.DiagnosticDropped, Reason: messagePhaseDroppedReason,
	}}
}

// messagePhaseDiagnostics reports the label of a streamed item that the
// client will not see: one the Router does not know, or any label on its way
// to a client format that has none.
func (decoder *responsesStreamDecoder) messagePhaseDiagnostics(body json.RawMessage) llmprotocol.Diagnostics {
	var item responsesItemWire
	if json.Unmarshal(body, &item) != nil {
		return nil
	}
	var diagnostics llmprotocol.Diagnostics
	if _, present, err := decodeResponsesPhase(item.Phase); !present {
		return nil
	} else if err != nil {
		appendProviderFieldOmission(&diagnostics, decoder.policy, llmprotocol.OpenAIResponsesV1, "output.phase", "the message phase is not commentary or final_answer")
		return diagnostics
	}
	if target := decoder.context.Target; target != "" && target != llmprotocol.OpenAIResponsesV1 {
		diagnostics = append(diagnostics, llmprotocol.Diagnostic{
			Source: llmprotocol.OpenAIResponsesV1, Target: target, Field: "output.phase",
			Action: llmprotocol.DiagnosticDropped, Reason: messagePhaseDroppedReason,
		})
	}
	return diagnostics
}

// applyCompletedMessagePhase reads the label a message item's done event
// carries. A backend may label a message only when it completes; a label that
// differs from the one the item started with is refused, as a changed item type
// is.
func (decoder *responsesStreamDecoder) applyCompletedMessagePhase(
	event *llmprotocol.Event, wire responsesEventWire, item responsesItemWire,
) error {
	phase, _, _ := decodeResponsesPhase(item.Phase)
	index := responsesWireOutputIndex(wire)
	if started := decoder.itemPhases[index]; phase != "" && started != "" && phase != started {
		return invalidProviderResponse("stream_item_phase_mismatch", "Responses output item completion changed its message phase")
	}
	if phase != "" {
		decoder.itemPhases[index] = phase
	}
	event.Phase = phase
	return nil
}
