package sessiontelemetry

import (
	"testing"
	"time"
)

func withLastModelClock(t *testing.T, now *time.Time) {
	t.Helper()
	ResetLastModelForTesting()
	setLastModelNowForTesting(func() time.Time { return *now })
	t.Cleanup(func() {
		setLastModelNowForTesting(nil)
		ResetLastModelForTesting()
	})
}

// A side call to another model must not erase the model whose prefix is still
// warm: both stay, each with its own idle age, while the last model moves on.
func TestWarmModelsKeepEveryModelWithinTTL(t *testing.T) {
	t0 := time.Date(2026, 12, 13, 12, 0, 0, 0, time.UTC)
	now := t0
	withLastModelClock(t, &now)

	RecordLastModel("s", "opus")
	now = t0.Add(time.Minute)
	RecordLastModel("s", "haiku")
	now = t0.Add(2 * time.Minute)

	warm := GetWarmModels("s", time.Time{})
	if len(warm) != 2 || warm["opus"] != 2*time.Minute || warm["haiku"] != time.Minute {
		t.Fatalf("GetWarmModels = %v, want opus 2m and haiku 1m", warm)
	}
	if got, _ := GetLastModel("s"); got != "haiku" {
		t.Fatalf("last model = %q, want haiku", got)
	}
}

func TestWarmModelsExpireAfterTTL(t *testing.T) {
	t0 := time.Date(2026, 12, 13, 12, 0, 0, 0, time.UTC)
	now := t0
	withLastModelClock(t, &now)

	RecordLastModel("s", "opus")
	now = t0.Add(50 * time.Minute)
	RecordLastModel("s", "haiku")

	warm := GetWarmModels("s", t0.Add(ttl+time.Minute))
	if _, ok := warm["opus"]; ok || len(warm) != 1 {
		t.Fatalf("GetWarmModels after opus's TTL = %v, want haiku only", warm)
	}
	if GetWarmModels("missing", time.Time{}) != nil {
		t.Fatal("an unknown session must have no warm models")
	}
}

func TestPeekWarmModelsLeavesTheStoreUntouched(t *testing.T) {
	t0 := time.Date(2026, 12, 13, 12, 0, 0, 0, time.UTC)
	now := t0
	withLastModelClock(t, &now)

	RecordLastModel("s", "opus")
	if warm := PeekWarmModels("s", t0.Add(ttl+time.Minute)); warm != nil {
		t.Fatalf("PeekWarmModels after the TTL = %v, want none", warm)
	}
	// The peek must not have dropped the entry: read at an earlier time, it is there.
	if warm := GetWarmModels("s", t0.Add(time.Minute)); warm["opus"] != time.Minute {
		t.Fatalf("GetWarmModels after a peek = %v, want opus 1m", warm)
	}
}

func TestWarmModelsAreBoundedPerSession(t *testing.T) {
	t0 := time.Date(2026, 12, 13, 12, 0, 0, 0, time.UTC)
	now := t0
	withLastModelClock(t, &now)

	models := []string{"m0", "m1", "m2", "m3", "m4", "m5", "m6", "m7", "m8", "m9"}
	for i, m := range models {
		now = t0.Add(time.Duration(i) * time.Second)
		RecordLastModel("s", m)
	}
	warm := GetWarmModels("s", time.Time{})
	if len(warm) != maxWarmModelsPerSession {
		t.Fatalf("kept %d warm models, want %d: %v", len(warm), maxWarmModelsPerSession, warm)
	}
	for _, oldest := range models[:len(models)-maxWarmModelsPerSession] {
		if _, ok := warm[oldest]; ok {
			t.Fatalf("the least recently used model %q should have been dropped: %v", oldest, warm)
		}
	}
}
