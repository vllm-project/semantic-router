package extproc

import (
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
)

// A GPT whose thought has no summary shows a Messages or a Chat client nothing of it,
// and the encrypted part has no place in the client's API. The client gets no empty
// block for it, and the Router keeps the rest of the reply: its usage, and the loop
// of its call.
func TestAReplyIsKeptWhoseReasoningShowsNothing(t *testing.T) {
	for _, harness := range []matrixHarness{matrixHarnesses[0], matrixHarnesses[2]} {
		for _, stream := range []bool{true, false} {
			t.Run(fmt.Sprintf("%s, streamed %t", harness.name, stream), func(t *testing.T) {
				core, logs := observer.New(zapcore.WarnLevel)
				t.Cleanup(zap.ReplaceGlobals(zap.New(core)))
				providers, server := matrixProviders(t)
				resetReasoningSigners(t)
				resetToolCallIDsForTesting()
				resetLoopCallsForTesting()
				h := newServedModelHarness(t, func(string) string {
					return strings.ReplaceAll(matrixDocument(strings.TrimPrefix(server.URL, "http://")), ", sealed_reasoning: [messages, chat]", "")
				})
				cell := newMatrixCell(t, matrixPlace{harness: harness, backend: matrixBackends[1], from: matrixBackends[1], stream: stream}, 1, loadHarnessRecordings(t), providers)
				cell.session.Quiet()
				s := &boundSession{matrixCell: cell, h: h}
				if harness.name == "Claude Code" {
					s.change(t, "thinking", `,"display":"updates"`, "")
				}
				s.instruct()
				call, requests, _ := s.send(t, 1)
				require.Equal(t, http.StatusOK, call.status, string(call.body))
				require.NotContains(t, string(call.body), `"type":"thinking"`)
				require.Zero(t, logs.FilterMessage("neutral_stream_reconstruction_skipped").Len())
				record, found := h.router.findRouterReplayRecord(call.header.Get("x-vsr-replay-id"))
				require.True(t, found)
				require.NotNil(t, record.CompletionTokens, "the usage of the reply")
				require.Equal(t, requests[0].Usage.Output, *record.CompletionTokens)
				require.NotEmpty(t, routerLoopCalls.entries, "the loop of its call")
			})
		}
	}
}
