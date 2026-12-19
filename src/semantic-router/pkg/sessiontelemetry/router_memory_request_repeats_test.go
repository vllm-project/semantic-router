package sessiontelemetry

import (
	"testing"
	"time"
)

// A session counts the requests a client resends: the run grows while the same
// request arrives, and any other request starts a new run.
func TestRecordSessionDecisionCountsRepeatedRequests(t *testing.T) {
	ResetRouterSessionMemoryForTesting()
	t.Cleanup(ResetRouterSessionMemoryForTesting)
	now := time.Now()
	record := func(fingerprint string) {
		RecordSessionDecision(SessionDecisionParams{
			SessionID:          "repeat",
			SelectedModel:      "fast",
			RequestFingerprint: fingerprint,
			Timestamp:          now,
		})
	}
	repeatsOf := func() (string, int) {
		t.Helper()
		snapshot, ok := GetRouterSessionSnapshot("repeat", now)
		if !ok {
			t.Fatal("session memory is missing")
		}
		return snapshot.RequestFingerprint, snapshot.RequestRepeats
	}

	record("first")
	if fingerprint, repeats := repeatsOf(); fingerprint != "first" || repeats != 0 {
		t.Fatalf("first request = %q/%d, want first/0", fingerprint, repeats)
	}
	record("first")
	record("first")
	if fingerprint, repeats := repeatsOf(); fingerprint != "first" || repeats != 2 {
		t.Fatalf("resent request = %q/%d, want first/2", fingerprint, repeats)
	}
	record("second")
	if fingerprint, repeats := repeatsOf(); fingerprint != "second" || repeats != 0 {
		t.Fatalf("new request = %q/%d, want second/0", fingerprint, repeats)
	}
	record("")
	if fingerprint, repeats := repeatsOf(); fingerprint != "second" || repeats != 0 {
		t.Fatalf("a request without a fingerprint changed the run: %q/%d", fingerprint, repeats)
	}
}
