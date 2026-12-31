package config

import (
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
)

func TestDecodeDocumentReadsValuesAsTheLoader(t *testing.T) {
	got, err := DecodeDocument([]byte(`
a: &a {date: 2026-09-09, quoted: "2026-09-09", flag: on, runs: 3}
b: [off, 1.5, {c: yes}]
c: {<<: *a, runs: 4}
`))
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]interface{}{
		"a": map[string]interface{}{"date": "2026-09-09", "quoted": "2026-09-09", "flag": true, "runs": 3},
		"b": []interface{}{false, 1.5, map[string]interface{}{"c": true}},
		"c": map[string]interface{}{"date": "2026-09-09", "quoted": "2026-09-09", "flag": true, "runs": 4},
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
	got, err := DecodeDocument(nil)
	if err != nil || got == nil || len(got) != 0 {
		t.Errorf("got %v, %v, want an empty map", got, err)
	}
}

func TestDecodeDocumentKeepsQuotedWordsAndTimes(t *testing.T) {
	got, err := DecodeDocument([]byte(`
quoted: ["on", 'no', "2026-09-09"]
plain: [on, no, 2026-09-09T10:00:00+02:00, 2026-9-9]
12: top
nested: {12: a, on: b, n: c}
`))
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]interface{}{
		"quoted": []interface{}{"on", "no", "2026-09-09"},
		"plain":  []interface{}{true, false, "2026-09-09T10:00:00+02:00", "2026-9-9"},
		"12":     "top",
		"nested": map[string]interface{}{"12": "a", "true": "b", "false": "c"},
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("decoded document (-want +got):\n%s", diff)
	}
}
