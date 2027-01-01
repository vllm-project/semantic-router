package services

import (
	"encoding/json"
	"slices"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routinginput"
)

const (
	previewQuestion = "Compare the three supplier contracts and draft a summary."
	previewMemories = "<relevant-memories>- prefers short answers</relevant-memories>"
	previewContext  = "OpenClaw runtime context:\nConversation info: {\"chat_id\": \"chat-example\"}\nEnd OpenClaw runtime context."
)

func previewSelector(t *testing.T) *routinginput.Selector {
	t.Helper()
	selector, err := routinginput.Compile(config.RoutingInputConfig{
		SkipUserMessagesMatching: []string{`(?s)^\s*OpenClaw runtime context:.*End OpenClaw runtime context\.\s*$`},
		StripBlocks:              []config.RoutingInputStripBlock{{Start: "<relevant-memories>", End: "</relevant-memories>"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	return selector
}

func previewMessage(t *testing.T, role string, content any) IntentMessage {
	t.Helper()
	encoded, err := json.Marshal(content)
	if err != nil {
		t.Fatal(err)
	}
	return IntentMessage{Role: role, Content: encoded}
}

// The routing preview must score the text live routing scores.
func TestResolveSignalInputAppliesRoutingInput(t *testing.T) {
	req := IntentRequest{Messages: []IntentMessage{
		previewMessage(t, "system", "You are a helpful agent."),
		previewMessage(t, "user", previewMemories+"\n\n"+previewQuestion),
		previewMessage(t, "user", previewContext),
	}}
	plain, err := req.resolveSignalInput()
	if err != nil || plain.evaluationText != previewContext {
		t.Fatalf("without routing_input the preview scores %q (%v), want the runtime-context turn", plain.evaluationText, err)
	}

	input, err := req.resolveSignalInputWith(previewSelector(t), nil)
	if err != nil {
		t.Fatal(err)
	}
	if input.evaluationText != previewQuestion || input.currentUserText != previewQuestion || len(input.priorUserMessages) != 0 {
		t.Fatalf("preview routing text = %q, current = %q, prior = %q", input.evaluationText, input.currentUserText, input.priorUserMessages)
	}
	if facts := input.conversationFacts; facts.UserMessageCount != 1 || facts.LastMessageRole != "user" {
		t.Fatalf("conversation facts = %+v, want the skipped turn uncounted", facts)
	}
	routing := input.requestFacts.RoutingInput
	if routing.SkippedMessages != 1 || routing.StrippedBlocks != 1 ||
		!slices.Equal(routing.ExcludedCurrent, []string{previewMemories, previewContext}) {
		t.Fatalf("safety signals would not see the removed text: %+v", routing)
	}
	if input.requestFacts.ContextTokenFloor != plain.requestFacts.ContextTokenFloor {
		t.Fatal("the context estimate must keep the request as sent")
	}
}

// A conversation whose every user message matches routing_input is scored
// on its last user message, as live routing routes it, not on the assistant's
// text or nothing.
func TestResolveSignalInputScoresTheLastUserMessageWhenEveryOneMatches(t *testing.T) {
	req := IntentRequest{Messages: []IntentMessage{
		previewMessage(t, "user", previewContext),
		previewMessage(t, "assistant", "Noted."),
		previewMessage(t, "user", previewMemories),
	}}
	input, err := req.resolveSignalInputWith(previewSelector(t), nil)
	if err != nil {
		t.Fatal(err)
	}
	if input.evaluationText != previewMemories || input.currentUserText != previewMemories {
		t.Fatalf("preview routing text = %q, current = %q, want the last user message", input.evaluationText, input.currentUserText)
	}
	if facts := input.conversationFacts; facts.UserMessageCount != 1 {
		t.Fatalf("conversation facts = %+v, want the routed turn counted", facts)
	}
}

func TestResolveSignalInputNeverSkipsMessagesWithMedia(t *testing.T) {
	req := IntentRequest{Messages: []IntentMessage{previewMessage(t, "user", []map[string]any{
		{"type": "text", "text": previewContext},
		{"type": "image_url", "image_url": map[string]string{"url": "data:image/png;base64,iVBORw0KGgo="}},
	})}}
	input, err := req.resolveSignalInputWith(previewSelector(t), nil)
	if err != nil {
		t.Fatal(err)
	}
	if input.requestFacts.RoutingInput.SkippedMessages != 0 || input.evaluationText != previewContext {
		t.Fatalf("a message with an image was skipped: %+v", input.requestFacts.RoutingInput)
	}
}

// A preview reads past what the harness of its agent wrote, with the message
// apart in its text parts as a harness's form is told by them, and an
// interrupt marker there still says that the user stopped the assistant.
func TestResolveSignalInputReadsPastWhatTheHarnessWrote(t *testing.T) {
	const report, stopped = "Agent helper sent a message: ", "[Request interrupted by user]"
	writerOf := func(message llmprotocol.Message, agent classification.AgentFacts) routinginput.Writer {
		if agent.Harness == config.AgentHarnessDeepSeekHarness && (message.Content[0].Text == report || message.Content[0].Text == stopped) {
			return routinginput.Harness
		}
		return routinginput.User
	}
	req := IntentRequest{
		PreviewContext: &PreviewContext{Agent: &PreviewAgent{Harness: config.AgentHarnessDeepSeekHarness}},
		Messages: []IntentMessage{
			previewMessage(t, "user", previewQuestion),
			previewMessage(t, "assistant", "Two of them"),
			previewMessage(t, "user", stopped),
			previewMessage(t, "user", []map[string]any{{"type": "text", "text": report}, {"type": "text", "text": "The third is done."}}),
		},
	}
	input, err := req.resolveSignalInputWith(nil, writerOf)
	if err != nil {
		t.Fatal(err)
	}
	if input.evaluationText != previewQuestion || len(input.priorUserMessages) != 0 {
		t.Fatalf("preview routing text = %q, prior = %q", input.evaluationText, input.priorUserMessages)
	}
	if facts := input.conversationFacts; facts.UserMessageCount != 1 || facts.LastMessageRole != "assistant" || !facts.TurnOutcome.InterruptedTurn {
		t.Fatalf("conversation facts = %+v, want one user turn, which the user stopped", facts)
	}
	if got := input.requestFacts.RoutingInput; !slices.Equal(got.ExcludedCurrent, []string{stopped, report + " The third is done."}) {
		t.Fatalf("safety signals would not see what the harness wrote: %+v", got)
	}

	req.PreviewContext = nil
	if input, err = req.resolveSignalInputWith(nil, writerOf); err != nil || input.evaluationText != report+" The third is done." {
		t.Fatalf("without the harness the preview scores %q (%v), want the last message", input.evaluationText, err)
	}
}
