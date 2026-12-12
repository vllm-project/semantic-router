package services

import (
	"context"
	"fmt"
	"testing"
	"time"
)

// Separate the clock boundary from the parent timer notification. The
// classifier's derived same-deadline timer can be delivered before the
// caller's timer, which otherwise makes this ordering nondeterministic.
type typedBoundaryContext struct {
	context.Context
	deadline time.Time
}

func (c typedBoundaryContext) Deadline() (time.Time, bool) { return c.deadline, true }

func TestPrivateTypedClassifyCallerDeadlineBoundary(t *testing.T) {
	svc, fake := typedImageService(t)
	fake.entered = make(chan struct{}, 1)
	// Keep a separate watchdog so a regression which ignores the derived
	// stage deadline cannot hang this test indefinitely.
	parent, cancel := context.WithTimeout(t.Context(), 4*time.Second)
	defer cancel()
	ctx := typedBoundaryContext{Context: parent, deadline: time.Now().Add(400 * time.Millisecond)}
	input := typedBatchInputs(t, `[{"type":"image","image_url":"data:image/png;base64,YQ=="}]`)
	out, err := svc.ClassifyInputsContext(ctx, input, "intent", nil)
	if err != nil || out == nil || len(out.Results) != 1 {
		t.Fatalf("response: %+v %v", out, err)
	}
	select {
	case <-fake.entered:
	default:
		t.Fatal("expected the model to start before the caller boundary")
	}
	if ctx.Err() != nil || time.Now().Before(ctx.deadline) {
		t.Fatalf("test did not separate elapsed deadline from parent notification: %v", ctx.Err())
	}
	if got := out.Results[0].Error; got == nil || got.Code != "DEADLINE_EXCEEDED" {
		t.Fatalf("elapsed caller deadline mapped to %s, want DEADLINE_EXCEEDED", boundaryCode(got))
	}
}

func TestPrivateTypedClassifySignalTimeoutBeforeCallerDeadline(t *testing.T) {
	svc, fake := typedImageService(t)
	fake.entered = make(chan struct{}, 1)
	// The signal stage reserves one second of the caller's budget.
	ctx, cancel := context.WithTimeout(t.Context(), 1600*time.Millisecond)
	defer cancel()
	input := typedBatchInputs(t, `[{"type":"image","image_url":"data:image/png;base64,YQ=="}]`)
	out, err := svc.ClassifyInputsContext(ctx, input, "intent", nil)
	if err != nil || out == nil || len(out.Results) != 1 {
		t.Fatalf("response: %+v %v", out, err)
	}
	select {
	case <-fake.entered:
	default:
		t.Fatal("expected the model to start before the signal limit")
	}
	if ctx.Err() != nil {
		t.Fatalf("caller's context was not supposed to expire: %v", ctx.Err())
	}
	if got := out.Results[0].Error; got == nil || got.Code != "CLASSIFICATION_ERROR" {
		t.Fatalf("separate signal timeout mapped to %s, want CLASSIFICATION_ERROR", boundaryCode(got))
	}
}

func boundaryCode(item *ClassificationItemError) string {
	if item == nil {
		return "<success>"
	}
	return fmt.Sprintf("%s (%s)", item.Code, item.Message)
}
