package runtimemetrics

import "testing"

func f64(v float64) *float64 { return &v }
func u64(v uint64) *uint64   { return &v }

func TestAdmitLargeRequestUsesHeadroomAndKV(t *testing.T) {
	d := Demand{TokensNeeded: 1024}
	if v, reason := Admit(d, Pressure{HeadroomTokens: u64(200)}); v != Infeasible || reason != "headroom" {
		t.Fatalf("headroom: %v %s", v, reason)
	}
	if v, reason := Admit(d, Pressure{KVUsage: f64(0.80)}); v != Infeasible || reason != "kv" {
		t.Fatalf("kv: %v %s", v, reason)
	}
	if v, reason := Admit(d, Pressure{KVUsage: f64(0.5), HeadroomTokens: u64(4000)}); v != Feasible || reason != "ok" {
		t.Fatalf("feasible: %v %s", v, reason)
	}
}

func TestAdmitUnknownWhenEvidenceMissingOrShort(t *testing.T) {
	if v, reason := Admit(Demand{TokensNeeded: 2048}, Pressure{}); v != Unknown || reason != "no_capacity_evidence" {
		t.Fatalf("missing: %v %s", v, reason)
	}
	if v, reason := Admit(Demand{TokensNeeded: 64}, Pressure{KVUsage: f64(0.99)}); v != Unknown || reason != "short_request" {
		t.Fatalf("short: %v %s", v, reason)
	}
}

func TestQueueHotRelativeAndAbsolute(t *testing.T) {
	own := u64(10)
	if !QueueHot(own, []uint64{10}) {
		t.Fatal("absolute queue hotspot was missed without peers")
	}
	if QueueHot(u64(3), []uint64{3}) {
		t.Fatal("shallow absolute queue marked hot")
	}
	if !QueueHot(own, []uint64{10, 1, 1}) {
		t.Fatal("clear hotspot over median was missed")
	}
	if QueueHot(u64(0), []uint64{0, 0, 0}) {
		t.Fatal("quiet fleet marked hot")
	}
	if QueueHot(u64(3), []uint64{3, 0, 0}) {
		t.Fatal("median-zero shallow queue marked hot")
	}
}
