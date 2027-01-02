package dsl

import (
	"fmt"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

const workflowAccessListDSL = `
ROUTE review_flow {
  PRIORITY 1
  MODEL "notes-model", "draft-model", "review-model"
  ALGORITHM workflows {
    mode: "static"
    roles: [
      { name: "notes", models: ["notes-model"] },
      { name: "draft", models: ["draft-model"], access_list: [] },
      { name: "review", models: ["review-model"], access_list: ["draft"] },
      { name: "summary", models: ["notes-model"], access_list: ["notes", "review"] }
    ]
  }
}`

// A static role's access_list limits which earlier outputs the role reads, and
// a role without one reads them all. The DSL must keep the list, and keep an
// empty one apart from an omitted one, as canonical YAML does.
func TestWorkflowRoleAccessListSurvivesDSL(t *testing.T) {
	canonical, err := config.ParseRoutingYAMLBytes([]byte(`version: v0.5
recipes:
  - name: default
    decisions:
      - name: review_flow
        priority: 1
        modelRefs: [{model: notes-model}, {model: draft-model}, {model: review-model}]
        algorithm:
          type: workflows
          workflows:
            mode: static
            roles:
              - {name: notes, models: [notes-model]}
              - {name: draft, models: [draft-model], access_list: []}
              - {name: review, models: [review-model], access_list: [draft]}
              - {name: summary, models: [notes-model], access_list: [notes, review]}
`))
	if err != nil {
		t.Fatal(err)
	}
	check := func(stage string, cfg *config.RouterConfig) {
		t.Helper()
		want, got := canonical.Decisions[0].Algorithm.Workflows.Roles, cfg.Decisions[0].Algorithm.Workflows.Roles
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("%s: roles differ from canonical YAML (-want +got):\n%s", stage, diff)
		}
	}

	check("compiled", mustCompilePolicyDSL(t, workflowAccessListDSL))

	source, err := DecompileRouting(canonical)
	if err != nil {
		t.Fatal(err)
	}
	check("decompiled and compiled", mustCompilePolicyDSL(t, source))

	written, err := EmitRoutingYAMLFromConfig(canonical)
	if err != nil {
		t.Fatal(err)
	}
	if got := strings.Count(string(written), "access_list:"); got != 3 {
		t.Errorf("written YAML has %d access_list keys, want 3: an omitted list stays omitted\n%s", got, written)
	}
	loaded, err := config.ParseRoutingYAMLBytes(written)
	if err != nil {
		t.Fatal(err)
	}
	check("written as YAML and loaded", loaded)
}

// A value that is not a list is reported, as it is in canonical YAML. Dropping
// it would show the role every earlier output.
func TestWorkflowRoleAccessListRejectsAString(t *testing.T) {
	source := strings.Replace(workflowAccessListDSL, `access_list: ["draft"]`, `access_list: "draft"`, 1)
	if source == workflowAccessListDSL {
		t.Fatal("test DSL was not modified")
	}
	_, errs := Compile(source)
	if !strings.Contains(fmt.Sprint(errs), `role "review" access_list`) {
		t.Fatalf("compile errors %v do not name the role's access_list", errs)
	}
}
