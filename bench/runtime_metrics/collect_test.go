package main

import "testing"

func TestOwnersRejectAmbiguousDeclarations(t *testing.T) {
	value := owners{}
	if err := value.Set("model=http://owner/prefix"); err != nil {
		t.Fatal(err)
	}
	for _, input := range []string{"missing-url", "=http://owner", "model=http://other"} {
		if value.Set(input) == nil {
			t.Fatalf("accepted %s", input)
		}
	}
	if value["model"] != "http://owner/prefix" {
		t.Fatal("duplicate changed owner")
	}
}
