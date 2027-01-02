package looper

import (
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/dsl"
)

// Roles written in the DSL, compiled and loaded as YAML, read the earlier
// outputs that their access_list names: all without a list, none with an
// empty one.
func TestDSLRoleAccessListLimitsPriorOutputs(t *testing.T) {
	compiled, errs := dsl.Compile(`
ROUTE review_flow {
  PRIORITY 1
  MODEL "worker"
  ALGORITHM workflows {
    mode: "static"
    roles: [
      { name: "notes", models: ["worker"] },
      { name: "draft", models: ["worker"], access_list: [] },
      { name: "review", models: ["worker"], access_list: ["draft"] },
      { name: "summary", models: ["worker"] }
    ]
  }
}`)
	if len(errs) > 0 {
		t.Fatalf("compile errors: %v", errs)
	}
	written, err := dsl.EmitRoutingYAMLFromConfig(compiled)
	if err != nil {
		t.Fatal(err)
	}
	loaded, err := config.ParseRoutingYAMLBytes(written)
	if err != nil {
		t.Fatal(err)
	}

	cfg := workflowsExecutionConfig{
		Roles:    loaded.Decisions[0].Algorithm.Workflows.Roles,
		MaxSteps: 4, MaxParallel: 1,
	}
	plan, err := buildStaticWorkflowPlan(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if err := validateWorkflowPlan(plan, []string{"worker"}, cfg); err != nil {
		t.Fatal(err)
	}

	got := map[string][]string{}
	var previous []workflowStepResult
	for _, step := range plan.Steps {
		for _, result := range workflowVisibleStepResults(step, previous) {
			got[step.ID] = append(got[step.ID], result.step.ID)
		}
		previous = append(previous, workflowStepResult{step: step})
	}
	want := map[string][]string{
		"review":  {"draft"},
		"summary": {"notes", "draft", "review"},
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Fatalf("earlier outputs read by each role (-want +got):\n%s", diff)
	}
}
