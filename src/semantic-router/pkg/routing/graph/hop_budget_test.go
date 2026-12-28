package graph

import (
	"context"
	"errors"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing/budget"
)

// A parallel step's branches are hops of the same run, so the run's hop
// budget bounds them together and the run fails closed at the limit.
func TestParallelBranchesShareTheRunHopBudget(t *testing.T) {
	caller := &fakeCaller{}
	program := &Program{
		Steps: Sequence{
			parallel("panel", &Parallel{Branches: branchesOf("a", "b", "c", "d"), MaxConcurrency: 1}),
			aggregate("join", Concat{Separator: ","}),
			respond(),
		},
		Limits: Limits{MaxHops: 2},
	}
	outcome, err := run(t, program, caller)
	if !errors.Is(err, ErrHopLimit) {
		t.Fatalf("err %v", err)
	}
	if outcome.Hops != 2 || len(caller.requests()) != 2 {
		t.Fatalf("hops %d sent %d", outcome.Hops, len(caller.requests()))
	}
}

// Nested steps draw from the same budget: a loop running a parallel panel
// cannot amplify past the run's hop limit across rounds.
func TestNestedStepsShareTheRunHopBudget(t *testing.T) {
	caller := &fakeCaller{}
	program := &Program{
		Steps: Sequence{
			{ID: "rounds", Type: TypeLoop, Node: &Loop{
				Body:      Sequence{parallel("panel", &Parallel{Branches: branchesOf("a", "b"), MaxConcurrency: 1})},
				MaxRounds: 5,
			}},
			respond(),
		},
		Limits: Limits{MaxHops: 3},
	}
	outcome, err := run(t, program, caller)
	if !errors.Is(err, ErrHopLimit) {
		t.Fatalf("err %v", err)
	}
	if outcome.Hops != 3 {
		t.Fatalf("hops %d", outcome.Hops)
	}
}

// A parallel step may skip ordinary branch failures, but exhausting the
// request-wide hop budget must still fail the whole run.
func TestParallelSkipCannotHideHopBudgetExhaustion(t *testing.T) {
	program := &Program{
		Steps: Sequence{
			parallel("panel", &Parallel{Branches: branchesOf("a", "b"), MaxConcurrency: 1, OnError: OnErrorSkip}),
			aggregate("join", Concat{Separator: ","}),
			respond(),
		},
		Limits: Limits{MaxHops: 1},
	}
	outcome, err := run(t, program, &fakeCaller{})
	if !errors.Is(err, ErrHopLimit) {
		t.Fatalf("err %v, want ErrHopLimit", err)
	}
	if outcome.Hops != 1 {
		t.Fatalf("hops %d, want 1", outcome.Hops)
	}
}

func TestPhysicalRetryBudgetExhaustionFailsTheGraph(t *testing.T) {
	calls := 0
	program := &Program{
		Steps:  Sequence{call("retry", "model"), respond()},
		Limits: Limits{MaxHops: 1},
	}
	outcome, err := run(t, program, &budgetCaller{calls: &calls})
	if !errors.Is(err, ErrHopLimit) {
		t.Fatalf("err %v, want ErrHopLimit", err)
	}
	if calls != 1 || outcome.Hops != 1 || outcome.PhysicalCalls != 1 {
		t.Fatalf("physical calls=%d ledger=%d logical hops=%d, want one of each", calls, outcome.PhysicalCalls, outcome.Hops)
	}
}

type budgetCaller struct{ calls *int }

func (c *budgetCaller) Call(ctx context.Context, req *HopRequest) (*HopResponse, error) {
	if err := budget.Consume(ctx); err != nil {
		return nil, err
	}
	*c.calls++
	// Model one upstream attempt followed by a retry inside the same logical
	// hop. The graph must account for the retry even though Caller.Call is
	// entered only once.
	if err := budget.Consume(ctx); err != nil {
		return nil, err
	}
	return completion(req.Model, "ok", 1), nil
}

type reserveFinalHopNode struct{}

func (reserveFinalHopNode) Run(ctx context.Context, x *Exec, st *State) error {
	if err := x.ReserveFinalHop(ctx); err != nil {
		return err
	}
	st.Response = &Response{Final: &Final{Model: "judge"}}
	return nil
}

func TestReserveFinalHopEnforcesHopTokenCostAndLedgerBudgets(t *testing.T) {
	t.Run("MaxHops=1 rejects intermediate call after ReserveFinalHop", func(t *testing.T) {
		caller := &fakeCaller{}
		var sent int
		program := &Program{
			Steps: Sequence{{ID: "step", Type: "custom", Node: nodeFunc(func(ctx context.Context, x *Exec, st *State) error {
				if err := x.ReserveFinalHop(ctx); err != nil {
					return err
				}
				body, _ := st.Request.Body()
				_, err := x.Call(ctx, &HopRequest{Model: "panel-a", Request: routing.Request{Header: ChatHeader(), Body: body}})
				sent = len(caller.requests())
				return err
			})}},
			Limits: Limits{MaxHops: 1},
		}
		outcome, err := run(t, program, caller)
		if !errors.Is(err, ErrHopLimit) {
			t.Fatalf("err = %v, want ErrHopLimit", err)
		}
		if outcome.Hops != 0 || outcome.PhysicalCalls != 1 || sent != 0 {
			t.Fatalf("hops=%d physical=%d sent=%d, want 0/1/0", outcome.Hops, outcome.PhysicalCalls, sent)
		}
	})

	t.Run("MaxHops=2 allows one intermediate hop and excludes reserved hop from Outcome.Hops", func(t *testing.T) {
		caller := &fakeCaller{
			answer: func(ctx context.Context, req *HopRequest) (*HopResponse, error) {
				if err := budget.Consume(ctx); err != nil {
					return nil, err
				}
				return completion(modelOf(req), "ok", 1), nil
			},
		}
		program := &Program{
			Steps: Sequence{{ID: "step", Type: "custom", Node: nodeFunc(func(ctx context.Context, x *Exec, st *State) error {
				if err := x.ReserveFinalHop(ctx); err != nil {
					return err
				}
				body, _ := st.Request.Body()
				if _, err := x.Call(ctx, &HopRequest{Model: "panel-a", Request: routing.Request{Header: ChatHeader(), Body: body}}); err != nil {
					return err
				}
				st.Response = &Response{Final: &Final{Model: "judge"}}
				return nil
			})}},
			Limits: Limits{MaxHops: 2},
		}
		outcome, err := run(t, program, caller)
		if err != nil {
			t.Fatalf("err = %v, want nil", err)
		}
		if outcome.Hops != 1 || outcome.PhysicalCalls != 2 || len(caller.requests()) != 1 {
			t.Fatalf("hops=%d physical=%d sent=%d, want 1/2/1", outcome.Hops, outcome.PhysicalCalls, len(caller.requests()))
		}
	})

	t.Run("physical retry inside hop exhausts ledger reserved by ReserveFinalHop", func(t *testing.T) {
		calls := 0
		program := &Program{
			Steps: Sequence{{ID: "step", Type: "custom", Node: nodeFunc(func(ctx context.Context, x *Exec, st *State) error {
				if err := x.ReserveFinalHop(ctx); err != nil {
					return err
				}
				body, _ := st.Request.Body()
				_, err := x.Call(ctx, &HopRequest{Model: "panel-a", Request: routing.Request{Header: ChatHeader(), Body: body}})
				return err
			})}},
			Limits: Limits{MaxHops: 2},
		}
		outcome, err := run(t, program, &budgetCaller{calls: &calls})
		if !errors.Is(err, ErrHopLimit) {
			t.Fatalf("err = %v, want ErrHopLimit", err)
		}
		if calls != 1 || outcome.Hops != 1 || outcome.PhysicalCalls != 2 {
			t.Fatalf("calls=%d hops=%d physical=%d, want 1/1/2", calls, outcome.Hops, outcome.PhysicalCalls)
		}
	})

	t.Run("MaxTokens and MaxCost ceilings fail ReserveFinalHop", func(t *testing.T) {
		caller := &fakeCaller{}
		tokProgram := &Program{
			Steps: Sequence{
				call("c1", "m"),
				{ID: "reserve", Type: "custom", Node: reserveFinalHopNode{}},
			},
			Limits: Limits{MaxTokens: 1},
		}
		if _, err := run(t, tokProgram, caller); !errors.Is(err, ErrTokenLimit) {
			t.Fatalf("token ceiling err = %v, want ErrTokenLimit", err)
		}
		costProgram := &Program{
			Steps: Sequence{
				call("c1", "m"),
				{ID: "reserve", Type: "custom", Node: reserveFinalHopNode{}},
			},
			Limits: Limits{MaxCost: 1.0},
		}
		if _, err := run(t, costProgram, caller, func(o *Options) { o.Pricing = pricePerToken{"m": 1.0} }); !errors.Is(err, ErrCostLimit) {
			t.Fatalf("cost ceiling err = %v, want ErrCostLimit", err)
		}
	})
}
