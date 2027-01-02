package llmprotocol

import (
	"reflect"
	"testing"

	"github.com/stretchr/testify/require"
)

// fill gives every field below value something of its own, in lists and maps two of it.
func fill(t *testing.T, value reflect.Value, depth int) {
	t.Helper()
	if depth > 9 { // a tool result holds content, which can hold a tool result
		return
	}
	switch value.Kind() {
	case reflect.String:
		value.SetString("text")
	case reflect.Bool:
		value.SetBool(true)
	case reflect.Int, reflect.Int64:
		value.SetInt(7)
	case reflect.Uint8, reflect.Uint64:
		value.SetUint(7)
	case reflect.Float64:
		value.SetFloat(0.5)
	case reflect.Pointer:
		value.Set(reflect.New(value.Type().Elem()))
		fill(t, value.Elem(), depth+1)
	case reflect.Slice:
		value.Set(reflect.MakeSlice(value.Type(), 2, 4))
		for index := range value.Len() {
			fill(t, value.Index(index), depth+1)
		}
	case reflect.Map:
		value.Set(reflect.MakeMap(value.Type()))
		for _, name := range []string{"one", "two"} {
			member := reflect.New(value.Type().Elem()).Elem()
			fill(t, member, depth+1)
			value.SetMapIndex(reflect.ValueOf(name).Convert(value.Type().Key()), member)
		}
	case reflect.Struct:
		for index := range value.NumField() {
			field := value.Type().Field(index)
			if !field.IsExported() {
				require.False(t, holdsReferences(field.Type), "Clone cannot reach %s.%s", value.Type(), field.Name)
				continue
			}
			fill(t, value.Field(index), depth+1)
		}
	default:
		t.Fatalf("Clone does not know %s", value.Type())
	}
}

// requireApart fails where a and b point to the same thing.
func requireApart(t *testing.T, a, b reflect.Value, path string) {
	t.Helper()
	switch a.Kind() {
	case reflect.Pointer, reflect.Slice, reflect.Map:
		if a.IsNil() || a.Kind() != reflect.Pointer && a.Len() == 0 {
			return
		}
		require.NotEqual(t, a.Pointer(), b.Pointer(), "%s is shared", path)
	}
	switch a.Kind() {
	case reflect.Pointer:
		requireApart(t, a.Elem(), b.Elem(), path)
	case reflect.Slice:
		for index := range a.Len() {
			requireApart(t, a.Index(index), b.Index(index), path+"[]")
		}
	case reflect.Map:
		for _, name := range a.MapKeys() {
			requireApart(t, a.MapIndex(name), b.MapIndex(name), path+"[]")
		}
	case reflect.Struct:
		for index := range a.NumField() {
			requireApart(t, a.Field(index), b.Field(index), path+"."+a.Type().Field(index).Name)
		}
	}
}

func TestACloneIsEqualAndSharesNothing(t *testing.T) {
	var request Request
	fill(t, reflect.ValueOf(&request).Elem(), 0)
	request.ToolNameOrigins = ToolNameOrigins{"flat": {namespace: "space", name: "tool"}}

	cloned := request.Clone()
	require.Equal(t, &request, cloned)
	requireApart(t, reflect.ValueOf(&request), reflect.ValueOf(cloned), "Request")

	instructions, messages := CloneConversation(request.Instructions, request.Messages)
	require.Equal(t, request.Instructions, instructions)
	require.Equal(t, request.Messages, messages)
	requireApart(t, reflect.ValueOf(request.Messages), reflect.ValueOf(messages), "Messages")
	requireApart(t, reflect.ValueOf(request.Instructions), reflect.ValueOf(instructions), "Instructions")

	// What isn't there stays so, and an empty list stays one.
	require.Equal(t, &Request{Tools: []Tool{}}, (&Request{Tools: []Tool{}}).Clone())
	require.Nil(t, (*Request)(nil).Clone())
}
