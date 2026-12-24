package handlers

import (
	"context"
	"encoding/json"
	"net/http"
	"reflect"
	"testing"

	"github.com/vllm-project/semantic-router/dashboard/backend/recipesetup"
)

var fakeHarnesses = []recipesetup.Harness{
	{ID: "claude-code", Title: "Claude Code", RouterID: "claude_code", Level: "supported", Command: "vllm-sr connect claude-code --check", Note: "settings.json's env keys", Docs: "https://vllm-sr.ai/docs/installation/agent-harness#claude-code-and-codex-cli"},
	{ID: "pi", Title: "Pi", RouterID: "pi", Level: "supported", Command: "vllm-sr connect pi --check", Note: "a vllm-sr provider in models.json", Docs: "https://vllm-sr.ai/docs/installation/agent-harness#pi"},
}

// Harnesses lists what the packaged CLI would, or harnessOutput when set.
func (f *fakeRecipeSetupRunner) Harnesses(context.Context) ([]byte, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.harnessCalls++
	if f.harnessOutput != nil {
		return f.harnessOutput, nil
	}
	return json.Marshal(RecipeSetupHarnesses{Harnesses: fakeHarnesses})
}

func TestTheHarnessListNeedsNoRecipeAndAsksThePackageOnce(t *testing.T) {
	fixture := newRecipeSetupFixture(t)
	if err := recipesetup.RemoveMarker(fixture.configPath); err != nil {
		t.Fatal(err)
	}
	for range 2 {
		recorder := fixture.call(fixture.service.Harnesses, http.MethodGet, "/api/setup/harnesses", nil)
		var listed RecipeSetupHarnesses
		if recorder.Code != http.StatusOK || json.Unmarshal(recorder.Body.Bytes(), &listed) != nil {
			t.Fatalf("status = %d, body = %s", recorder.Code, recorder.Body.String())
		}
		if !reflect.DeepEqual(listed.Harnesses, fakeHarnesses) {
			t.Fatalf("harnesses = %+v, want the package's, in its order", listed.Harnesses)
		}
	}
	if fixture.runner.harnessCalls != 1 {
		t.Fatalf("the package was asked %d times, want once", fixture.runner.harnessCalls)
	}
	if recorder := fixture.call(fixture.service.Harnesses, http.MethodPost, "/api/setup/harnesses", nil); recorder.Code != http.StatusMethodNotAllowed {
		t.Fatalf("POST status = %d, want 405", recorder.Code)
	}
}

func TestAnUnreadableHarnessListIsRetried(t *testing.T) {
	fixture := newRecipeSetupFixture(t)
	fixture.runner.harnessOutput = []byte(`{"harness": []}`)
	if recorder := fixture.call(fixture.service.Harnesses, http.MethodGet, "/api/setup/harnesses", nil); recorder.Code != http.StatusBadGateway {
		t.Fatalf("status = %d, body = %s; want 502 for a list in an unknown form", recorder.Code, recorder.Body.String())
	}
	fixture.runner.harnessOutput = nil
	if recorder := fixture.call(fixture.service.Harnesses, http.MethodGet, "/api/setup/harnesses", nil); recorder.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s; want the list once the package answers", recorder.Code, recorder.Body.String())
	}
}
