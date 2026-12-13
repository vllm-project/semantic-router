package config

import (
	"strings"
	"testing"
)

// singleRouterDocument is a canonical document that loads on its own. The second
// document in the multi-document cases below renames its model, so a loader that
// reads only the first document is visible in the parsed result.
const singleRouterDocument = `version: v0.5
providers:
  models:
    - name: model-a
      backend_refs: [{name: local, endpoint: 127.0.0.1:8000}]
recipes:
  - name: default
    decisions:
      - name: route
        priority: 100
        rules:
          operator: AND
          conditions:
            - {type: keyword, name: greeting}
        modelRefs: [{model: model-a}]
    signals:
      keywords:
        - name: greeting
          operator: OR
          keywords: [hello]
`

const secondRouterDocument = `version: v0.5
providers:
  models:
    - name: model-green
      backend_refs: [{name: local, endpoint: 127.0.0.1:8001}]
recipes:
  - name: default
    decisions:
      - name: route
        priority: 100
        rules:
          operator: AND
          conditions:
            - {type: keyword, name: greeting}
        modelRefs: [{model: model-green}]
    signals:
      keywords:
        - name: greeting
          operator: OR
          keywords: [hello]
`

func TestParseYAMLBytesReadsASingleDocument(t *testing.T) {
	cfg, err := ParseYAMLBytes([]byte(singleRouterDocument))
	if err != nil {
		t.Fatalf("single document did not load: %v", err)
	}
	if len(cfg.Decisions) != 1 || cfg.Decisions[0].Name != "route" {
		t.Fatalf("decisions = %+v", cfg.Decisions)
	}
}

func TestParseYAMLBytesRejectsASecondDocument(t *testing.T) {
	_, err := ParseYAMLBytes([]byte(singleRouterDocument + "---\n" + secondRouterDocument))
	if err == nil {
		t.Fatal("a file with two documents loaded without an error")
	}
	if !strings.Contains(err.Error(), "more than one YAML document") {
		t.Fatalf("error does not name the problem: %v", err)
	}
}

func TestParseYAMLBytesRejectsASecondDocumentThatCannotBeRead(t *testing.T) {
	_, err := ParseYAMLBytes([]byte(singleRouterDocument + "---\nmodels: [unclosed\n"))
	if err == nil {
		t.Fatal("a file with a malformed second document loaded without an error")
	}
	if !strings.Contains(err.Error(), "more than one YAML document") {
		t.Fatalf("error does not name the problem: %v", err)
	}
}

func TestValidateRawFieldsRejectsASecondDocument(t *testing.T) {
	err := ValidateRawFields([]byte(singleRouterDocument + "---\n" + secondRouterDocument))
	if err == nil {
		t.Fatal("a file with two documents validated without an error")
	}
	if !strings.Contains(err.Error(), "more than one YAML document") {
		t.Fatalf("error does not name the problem: %v", err)
	}
}
