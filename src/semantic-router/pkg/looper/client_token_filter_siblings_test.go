package looper

import "testing"

func TestToolArgsIgnoreSiblings(t *testing.T) {
	for _, tc := range []struct{ input, want string }{
		{`{"name":"move","arguments":{"x":1}}`, "1"},
		{`{"arguments":{"x":1},"name":"move"}`, "1"},
		{`{"name":"move","arguments":{"x":1},"id":"abc"}`, "1"},
		{`{"arguments":{},"name":"noop"}`, ""},
		{`<|tool_call|>[{"arguments": {"md": "text"}, "name": "from_markdown"}]`, "text"},
	} {
		got := semanticChars(tc.input, classifyToolCallChars(tc.input))
		if got != tc.want {
			t.Errorf("%s: got %q, want %q", tc.input, got, tc.want)
		}
	}
}

func TestClassifyToolCallChars_ArgumentsArrayIgnoresSiblings(t *testing.T) {
	for _, tc := range []struct{ input, want string }{
		{`{"arguments":[1,2],"name":"move"}`, "12"},
		{`{"name":"move","arguments":[1,2],"id":"abc"}`, "12"},
		{`{"arguments":[],"name":"noop"}`, ""},
		{`{"arguments":[{"x":1},2],"name":"move"}`, "12"},
		{`<|tool_call|>[{"arguments":[1,2],"name":"a"},{"arguments":{"y":3},"name":"b"}]`, "123"},
	} {
		got := semanticChars(tc.input, classifyToolCallChars(tc.input))
		if got != tc.want {
			t.Errorf("%s: got %q, want %q", tc.input, got, tc.want)
		}
	}
}

func TestClassifyToolCallChars_ArgumentsNestedValuesIgnoreSiblings(t *testing.T) {
	for _, tc := range []struct{ input, want string }{
		{`{"arguments":{"outer":{"inner":[1,2]}},"name":"move"}`, "12"},
		{`{"arguments" : {"x":1} , "name":"move"}`, "1"},
		{`{"arguments":{"x":1},"name":"move","id":"abc","extra":{"k":"v"}}`, "1"},
		{`{"arguments":{"x":1},"name":"move"}{"arguments":{"y":2},"name":"other"}`, "12"},
		{`{"arguments":{"a":{"arguments":{"b":1}}},"name":"move"}`, "1"},
	} {
		got := semanticChars(tc.input, classifyToolCallChars(tc.input))
		if got != tc.want {
			t.Errorf("%s: got %q, want %q", tc.input, got, tc.want)
		}
	}
}

func TestClassifyToolCallChars_ArgumentsScalarValues(t *testing.T) {
	for _, tc := range []struct{ input, want string }{
		{`{"name":"move","arguments":"go north","id":"c1"}`, "go north"},
		{`{"arguments":"go north","name":"move"}`, "go north"},
		{`{"arguments":"go north"}`, "go north"},
		{`{"arguments":"","name":"move"}`, ""},
		{`{"arguments":"go north","name":"move","extra":{"k":"v"}}`, "go north"},
		{`{"arguments":5,"name":"move"}`, "5"},
		{`{"arguments":-12.5,"name":"move"}`, "-12.5"},
		{`{"arguments":true,"name":"move"}`, "true"},
		{`{"arguments":null,"name":"move"}`, "null"},
		{`{"arguments":"say \"hi\"","name":"move"}`, `say \"hi\"`},
		{`<|tool_call|>[{"arguments":"go north","name":"move"}]`, "go north"},
		{`{"arguments":"a","name":"x"}{"arguments":"b","name":"y"}`, "ab"},
	} {
		got := semanticChars(tc.input, classifyToolCallChars(tc.input))
		if got != tc.want {
			t.Errorf("%s: got %q, want %q", tc.input, got, tc.want)
		}
	}
}

func TestClassifyToolCallChars_EmptyArgumentsArrayEndsTheValue(t *testing.T) {
	for _, tc := range []struct{ input, want string }{
		{`{"arguments":[]}{"name":"move","arguments":{"y":1}}`, "1"},
		{`{"arguments":[],"name":"move"}`, ""},
		{`{"arguments":[]}`, ""},
		{`{"arguments":[[]],"name":"move"}`, ""},
		{`{"arguments":[[]]}{"name":"move","arguments":{"y":2}}`, "2"},
		{`{"arguments":[],"name":"move","arguments":{"y":3}}`, "3"},
	} {
		got := semanticChars(tc.input, classifyToolCallChars(tc.input))
		if got != tc.want {
			t.Errorf("%s: got %q, want %q", tc.input, got, tc.want)
		}
	}
}
