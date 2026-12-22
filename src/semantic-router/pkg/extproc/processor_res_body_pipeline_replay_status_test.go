package extproc

import (
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responsestore"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
)

// A turn whose Responses store write fails reaches the client as 503; the
// replay record must carry that status, not the 200 the upstream returned.
func TestReplayRecordsTheStatusTheClientReceived(t *testing.T) {
	memory, err := responsestore.NewMemoryStore(responsestore.StoreConfig{Enabled: true})
	if err != nil {
		t.Fatal(err)
	}
	router, ctx := storeUnavailableTurn(t, failingWriteStore{memory})
	openReplay(t, router, ctx, "m", "all")
	router.updateRouterReplayStatus(ctx, 200, false)
	reply := router.handleNonStreamingResponseBody(incompleteResponseFixture(t, "completed", "", false), ctx, 0, false)
	status := int(reply.GetImmediateResponse().GetStatus().GetCode())
	if status != 503 {
		t.Fatalf("client status = %d, want 503", status)
	}
	record, ok := router.ReplayRecorder.GetRecord(ctx.RouterReplayID)
	if !ok {
		t.Fatal("replay record missing")
	}
	if record.ResponseStatus != status || record.LifecycleState != routerreplay.LifecycleFailed {
		t.Fatalf("replay recorded HTTP %d (%s), client received HTTP %d; want replay HTTP 503 (failed)", record.ResponseStatus, record.LifecycleState, status)
	}
	if got := string(record.ResponseBody); got != string(reply.GetImmediateResponse().GetBody()) {
		t.Fatalf("replay body = %q, client got %q", got, string(reply.GetImmediateResponse().GetBody()))
	}
}
