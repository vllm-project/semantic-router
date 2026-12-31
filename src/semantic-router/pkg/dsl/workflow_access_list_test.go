package dsl

import (
	"reflect"
	"strings"
	"testing"
)

func TestWorkflowRoleAccessListRoundTrip(t *testing.T) {
	src := `
ROUTE review_flow {
  PRIORITY 1
  MODEL "notes-model", "draft-model", "review-model"
  ALGORITHM workflows {
    mode: "static"
    roles: [
      { name: "notes", models: ["notes-model"] },
      { name: "draft", models: ["draft-model"] },
      { name: "review", models: ["review-model"], access_list: ["draft"] }
    ]
  }
}
`

	cfg, errs := Compile(src)
	if len(errs) > 0 {
		t.Fatalf("Compile failed: %v", errs)
	}
	if len(cfg.Decisions) != 1 || cfg.Decisions[0].Algorithm == nil || cfg.Decisions[0].Algorithm.Workflows == nil {
		t.Fatalf("expected compiled workflows algorithm, got %#v", cfg.Decisions)
	}
	roles := cfg.Decisions[0].Algorithm.Workflows.Roles
	if len(roles) != 3 {
		t.Fatalf("expected 3 roles, got %d", len(roles))
	}
	if len(roles[0].AccessList) != 0 || len(roles[1].AccessList) != 0 {
		t.Fatalf("expected empty access_list for notes/draft, got %#v / %#v", roles[0].AccessList, roles[1].AccessList)
	}
	wantAccess := []string{"draft"}
	if !reflect.DeepEqual(roles[2].AccessList, wantAccess) {
		t.Fatalf("compiled review role AccessList = %#v, want %#v", roles[2].AccessList, wantAccess)
	}

	decompiled, err := Decompile(cfg)
	if err != nil {
		t.Fatalf("Decompile failed: %v", err)
	}
	if !strings.Contains(decompiled, "access_list:") {
		t.Fatalf("Decompile dropped access_list:\n%s", decompiled)
	}

	recompiled, errs := Compile(decompiled)
	if len(errs) > 0 {
		t.Fatalf("re-Compile failed: %v\n%s", errs, decompiled)
	}
	gotRoles := recompiled.Decisions[0].Algorithm.Workflows.Roles
	if !reflect.DeepEqual(gotRoles[2].AccessList, wantAccess) {
		t.Fatalf("round-tripped review role AccessList = %#v, want %#v", gotRoles[2].AccessList, wantAccess)
	}
}
