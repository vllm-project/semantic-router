package config

import (
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
)

func TestDecodeDocumentKeepsDatesAsText(t *testing.T) {
	got, err := DecodeDocument([]byte(`
a: &a {date: 2026-09-09, quoted: "2026-09-09", runs: 3}
b: [2026-09-09T10:00:00+02:00, 2026-9-9, {2026-09-09: 1.5}]
c: {<<: *a, runs: 4}
`))
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]interface{}{
		"a": map[string]interface{}{"date": "2026-09-09", "quoted": "2026-09-09", "runs": 3},
		"b": []interface{}{"2026-09-09T10:00:00+02:00", "2026-9-9", map[string]interface{}{"2026-09-09": 1.5}},
		"c": map[string]interface{}{"date": "2026-09-09", "quoted": "2026-09-09", "runs": 4},
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("decoded document (-want +got):\n%s", diff)
	}
}

// A plain YAML 1.1 boolean word is the boolean the loader reads, so a recipe named
// on is found as true; a quoted word stays text. In a nested map, a key that isn't
// text keeps its type, so writing the document doesn't make it a setting.
func TestDecodeDocumentReadsLoaderScalars(t *testing.T) {
	got, err := DecodeDocument([]byte("recipes: [{name: on}, {name: \"no\"}]\nnested: {12: a, on: c}\n"))
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]interface{}{
		"recipes": []interface{}{map[string]interface{}{"name": true}, map[string]interface{}{"name": "no"}},
		"nested":  map[interface{}]interface{}{12: "a", true: "c"},
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("decoded document (-want +got):\n%s", diff)
	}
}

func TestDecodeDocumentRefusesDuplicateKeys(t *testing.T) {
	_, err := DecodeDocument([]byte("global:\n  router: {}\n  router: {}\n"))
	if err == nil || !strings.Contains(err.Error(), "already defined") {
		t.Errorf("error is %v, want a duplicate key error", err)
	}
}

func TestDecodeDocumentOfEmptyInputIsAnEmptyMap(t *testing.T) {
	for _, document := range []string{"", "# only a comment\n", "null\n"} {
		got, err := DecodeDocument([]byte(document))
		if err != nil || got == nil || len(got) != 0 {
			t.Errorf("%q: got %v, %v, want an empty map", document, got, err)
		}
	}
}
