package llmprotocol

import (
	"reflect"
	"sync"
)

// Clone returns a copy of request that no change to request reaches, nor the other way
// round. Only the strings are shared, which nothing can change. A field added to Request
// or to anything in it is copied without a line here.
func (request *Request) Clone() *Request {
	if request == nil {
		return nil
	}
	cloned := detached(*request)
	return &cloned
}

// CloneConversation is Clone for the instructions and the messages of a request alone.
func CloneConversation(instructions []InstructionBlock, messages []Message) ([]InstructionBlock, []Message) {
	return detached(instructions), detached(messages)
}

func detached[T any](value T) T {
	if of := reflect.TypeFor[T](); holdsReferences(of) {
		detach(reflect.ValueOf(&value).Elem())
	}
	return value
}

// detach gives value, a copy of another, its own of all that both point to.
func detach(value reflect.Value) {
	switch value.Kind() {
	case reflect.Pointer:
		if value.IsNil() {
			return
		}
		own := reflect.New(value.Type().Elem())
		own.Elem().Set(value.Elem())
		value.Set(own)
		if holdsReferences(value.Type().Elem()) {
			detach(own.Elem())
		}
	case reflect.Slice:
		if value.IsNil() {
			return
		}
		own := reflect.MakeSlice(value.Type(), value.Len(), value.Len())
		reflect.Copy(own, value)
		value.Set(own)
		if holdsReferences(value.Type().Elem()) {
			for index := range own.Len() {
				detach(own.Index(index))
			}
		}
	case reflect.Map:
		if value.IsNil() {
			return
		}
		own := reflect.MakeMapWithSize(value.Type(), value.Len())
		for members := value.MapRange(); members.Next(); {
			member := reflect.New(value.Type().Elem()).Elem()
			member.Set(members.Value())
			if holdsReferences(member.Type()) {
				detach(member)
			}
			own.SetMapIndex(members.Key(), member)
		}
		value.Set(own)
	case reflect.Struct:
		for _, index := range referenceFields(value.Type()) {
			detach(value.Field(index))
		}
	}
}

// fieldsWithReferences are, by struct type, the fields that detach has to look into.
var fieldsWithReferences sync.Map

func referenceFields(of reflect.Type) []int {
	if known, ok := fieldsWithReferences.Load(of); ok {
		return known.([]int)
	}
	var fields []int
	for index := range of.NumField() {
		if holdsReferences(of.Field(index).Type) {
			fields = append(fields, index)
		}
	}
	known, _ := fieldsWithReferences.LoadOrStore(of, fields)
	return known.([]int)
}

// holdsReferences reports a type whose values can share something that can be changed.
func holdsReferences(of reflect.Type) bool {
	switch of.Kind() {
	case reflect.Pointer, reflect.Slice, reflect.Map, reflect.Interface, reflect.Func, reflect.Chan:
		return true
	case reflect.Struct:
		return len(referenceFields(of)) > 0
	case reflect.Array:
		return holdsReferences(of.Elem())
	default:
		return false
	}
}
