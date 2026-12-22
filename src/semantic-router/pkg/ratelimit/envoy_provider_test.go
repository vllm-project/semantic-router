package ratelimit

import (
	"context"
	"testing"
	"time"

	ratelimitv3 "github.com/envoyproxy/go-control-plane/envoy/service/ratelimit/v3"
	"google.golang.org/grpc"
	"google.golang.org/protobuf/types/known/durationpb"
)

type fakeRLSClient struct {
	resp *ratelimitv3.RateLimitResponse
}

func (f fakeRLSClient) ShouldRateLimit(context.Context, *ratelimitv3.RateLimitRequest, ...grpc.CallOption) (*ratelimitv3.RateLimitResponse, error) {
	return f.resp, nil
}

func status(code ratelimitv3.RateLimitResponse_Code, remaining uint32, reset time.Duration) *ratelimitv3.RateLimitResponse_DescriptorStatus {
	return &ratelimitv3.RateLimitResponse_DescriptorStatus{
		Code:               code,
		LimitRemaining:     remaining,
		DurationUntilReset: durationpb.New(reset),
	}
}

// The provider sends one descriptor per scope (the user, then each group), and
// the RLS answers with one status per descriptor, in the same order. The one
// that blocked the request is not necessarily the first: a user under their own
// limit but in a group that is over theirs gets OK first, OVER_LIMIT second.
// Retry-After must come from the blocking status, not from the user's.
func TestEnvoyRLSRetryAfterComesFromTheBlockingDescriptor(t *testing.T) {
	p := &EnvoyRLSProvider{
		domain: "d",
		client: fakeRLSClient{resp: &ratelimitv3.RateLimitResponse{
			OverallCode: ratelimitv3.RateLimitResponse_OVER_LIMIT,
			Statuses: []*ratelimitv3.RateLimitResponse_DescriptorStatus{
				status(ratelimitv3.RateLimitResponse_OK, 40, 30*time.Second),
				status(ratelimitv3.RateLimitResponse_OVER_LIMIT, 0, time.Hour),
			},
		}},
		timeout: time.Second,
	}

	decision, err := p.Check(Context{UserID: "u", Groups: []string{"g"}})
	if err != nil {
		t.Fatal(err)
	}
	if decision.Allowed {
		t.Fatal("expected the request to be denied")
	}
	if decision.RetryAfter != time.Hour {
		t.Fatalf("RetryAfter = %v, want the blocking group's %v", decision.RetryAfter, time.Hour)
	}
	if decision.Remaining != 0 {
		t.Fatalf("Remaining = %d, want 0 from the blocking descriptor", decision.Remaining)
	}
}

func TestDecisiveStatus(t *testing.T) {
	ok := status(ratelimitv3.RateLimitResponse_OK, 7, 10*time.Second)
	soon := status(ratelimitv3.RateLimitResponse_OVER_LIMIT, 0, time.Minute)
	late := status(ratelimitv3.RateLimitResponse_OVER_LIMIT, 0, time.Hour)

	cases := []struct {
		name     string
		statuses []*ratelimitv3.RateLimitResponse_DescriptorStatus
		allowed  bool
		want     *ratelimitv3.RateLimitResponse_DescriptorStatus
	}{
		{"none", nil, false, nil},
		{"allowed uses the first status", []*ratelimitv3.RateLimitResponse_DescriptorStatus{ok, late}, true, ok},
		{"denied skips an OK status", []*ratelimitv3.RateLimitResponse_DescriptorStatus{ok, soon}, false, soon},
		{"denied waits for the last reset", []*ratelimitv3.RateLimitResponse_DescriptorStatus{soon, late, soon}, false, late},
		{"denied without an OVER_LIMIT status falls back to the first", []*ratelimitv3.RateLimitResponse_DescriptorStatus{ok}, false, ok},
	}
	for _, tc := range cases {
		if got := decisiveStatus(tc.statuses, tc.allowed); got != tc.want {
			t.Errorf("%s: got %v, want %v", tc.name, got, tc.want)
		}
	}
}
