package wirejson

import (
	"encoding/json"
	"reflect"
	"testing"

	"github.com/stretchr/testify/require"
)

// sameWriting holds Marshal to encoding/json on what a document was read into.
func sameWriting(t testing.TB, document []byte) {
	t.Helper()
	for _, value := range targets() {
		if json.Unmarshal(document, value) != nil {
			continue
		}
		for _, v := range []any{value, reflect.ValueOf(value).Elem().Interface()} {
			want, wantErr := json.Marshal(v)
			got, gotErr := Marshal(v)
			require.Equal(t, wantErr, gotErr, "%T: %q", v, document)
			require.Equal(t, string(want), string(got), "%T: %q", v, document)
		}
	}
	want, wantErr := json.Marshal(json.RawMessage(document))
	got, gotErr := Marshal(json.RawMessage(document))
	require.Equal(t, wantErr, gotErr, "%q", document)
	require.Equal(t, string(want), string(got), "%q", document)
}

func TestWritesAsEncodingJSONDoes(t *testing.T) {
	for _, document := range documents {
		sameWriting(t, []byte(document))
	}
	for _, body := range recorded(t) {
		sameWriting(t, body)
	}
	for document := range brokenDocuments() {
		sameWriting(t, document)
	}
}

// Marshal writes into a buffer that it uses again, and what it returns is the caller's.
func TestWhatMarshalReturnsStays(t *testing.T) {
	first, err := Marshal(outer{Text: "first"})
	require.NoError(t, err)
	kept := string(first)
	for range 20 {
		_, err = Marshal(outer{Text: "another, and longer than the first"})
		require.NoError(t, err)
	}
	require.Equal(t, kept, string(first))
}

func FuzzWritesAsEncodingJSONDoes(f *testing.F) {
	for _, document := range documents {
		f.Add([]byte(document))
	}
	f.Fuzz(func(t *testing.T, document []byte) {
		sameWriting(t, document)
		text, _ := json.Marshal(string(document))
		require.Equal(t, string(text), string(AppendString(nil, string(document))))
	})
}

// AppendSorted is json.Marshal of a map with the members of the struct.
func TestSortedMembersAreThoseOfAMap(t *testing.T) {
	for _, document := range documents {
		var value outer
		if json.Unmarshal([]byte(document), &value) != nil {
			continue
		}
		plain, err := json.Marshal(value)
		require.NoError(t, err)
		var members map[string]json.RawMessage
		require.NoError(t, json.Unmarshal(plain, &members))
		want, err := json.Marshal(members)
		require.NoError(t, err)
		got, err := AppendSorted(nil, value)
		require.NoError(t, err)
		require.Equal(t, string(want), string(got))
	}
	got, err := AppendSorted([]byte("before "), outer{Raw: json.RawMessage("1")}, "maybe", "flag", "raws")
	require.NoError(t, err)
	require.Equal(t, `before {"NoTag":"","flag":false,"maybe":null,"names":null,"raw":1,"raws":null,"small":0,"text":""}`, string(got))
	_, err = AppendSorted(nil, outer{Raw: json.RawMessage("{")})
	require.Error(t, err)
	_, err = AppendSorted(nil, struct{ inner }{})
	require.Error(t, err)
}
