package wirejson

import (
	"bytes"
	"encoding"
	"encoding/json"
	"reflect"
	"strconv"
	"strings"
	"sync"
	"unicode/utf8"
)

// Unmarshal is json.Unmarshal: the same value for a document it takes, and the same error
// for one it doesn't.
func Unmarshal(data []byte, target any) error {
	if Decode(data, target, Options{}) {
		return nil
	}
	return json.Unmarshal(data, target)
}

// Options are where Decode does something else than json.Unmarshal.
type Options struct {
	// Strict takes no member that a struct doesn't have, as a json.Decoder with
	// DisallowUnknownFields.
	Strict bool
	// Shared makes each json.RawMessage a part of the data and not a copy of it. So
	// nobody may write to the data any more.
	Shared bool
	// Checked says that the data is known to be JSON in UTF-8 with no half of a surrogate
	// pair, as Check finds it, or a part of such a document. Then its strings are only
	// looked at where they are read.
	Checked bool
}

// Decode reads data into target, which points to a zero value, as json.Unmarshal does. ok
// is false for what encoding/json has to read or to refuse; then target is as it was.
func Decode(data []byte, target any, options Options) (ok bool) {
	value := reflect.ValueOf(target)
	if value.Kind() != reflect.Pointer || value.IsNil() {
		return false
	}
	value = value.Elem()
	decode := decoderOf(value.Type())
	if decode == nil || !value.IsZero() {
		return false
	}
	r := &reading{document: document{data: data, checked: options.Checked}, Options: options}
	if at := decode(r, space(data, 0), 0, value); at >= 0 && space(data, at) == len(data) {
		return true
	}
	value.SetZero()
	return false
}

// reading is a document on its way into a value.
type reading struct {
	document
	Options
}

// raw is the value between at and end.
func (r *reading) raw(at, end int) json.RawMessage {
	if r.Shared {
		return r.data[at:end:end]
	}
	return append(json.RawMessage(nil), r.data[at:end]...)
}

// decoder reads the value at at into a zero target. It returns the index after the value,
// or -1 for one that encoding/json has to read.
type decoder func(r *reading, at, depth int, target reflect.Value) int

var (
	decoders sync.Map // reflect.Type to decoder, nil for a type of encoding/json's own

	rawType             = reflect.TypeFor[json.RawMessage]()
	rawsType            = reflect.TypeFor[[]json.RawMessage]()
	rawMapType          = reflect.TypeFor[map[string]json.RawMessage]()
	numberType          = reflect.TypeFor[json.Number]()
	unmarshalerType     = reflect.TypeFor[json.Unmarshaler]()
	textUnmarshalerType = reflect.TypeFor[encoding.TextUnmarshaler]()
)

func decoderOf(t reflect.Type) decoder {
	if known, ok := decoders.Load(t); ok {
		return known.(decoder)
	}
	known, _ := decoders.LoadOrStore(t, newDecoder(t))
	return known.(decoder)
}

func newDecoder(t reflect.Type) decoder {
	switch t {
	case rawType:
		return decodeRaw
	case rawsType:
		return decodeRaws
	case rawMapType:
		return decodeRawMap
	case numberType:
		return nil
	}
	if pointer := reflect.PointerTo(t); pointer.Implements(unmarshalerType) || pointer.Implements(textUnmarshalerType) {
		return nil
	}
	switch t.Kind() {
	case reflect.String:
		return decodeString
	case reflect.Bool:
		return decodeBool
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		return decodeInt
	case reflect.Float32, reflect.Float64:
		return decodeFloat
	case reflect.Pointer:
		return decodePointer
	case reflect.Slice:
		if t.Elem().Kind() == reflect.Uint8 {
			return nil // base64
		}
		return decodeSlice
	case reflect.Struct:
		return structDecoder(t)
	default:
		return nil
	}
}

// decodeAny reads a value of any type, by encoding/json where decoderOf has nothing.
func decodeAny(r *reading, at, depth int, target reflect.Value) int {
	if decode := decoderOf(target.Type()); decode != nil {
		return decode(r, at, depth, target)
	}
	end := r.skip(at, depth)
	if end < 0 {
		return -1
	}
	own := json.NewDecoder(bytes.NewReader(r.data[at:end]))
	if r.Strict {
		own.DisallowUnknownFields()
	}
	if own.Decode(target.Addr().Interface()) != nil {
		return -1
	}
	return end
}

func (r *reading) isNull(at int) bool {
	return len(r.data)-at >= 4 && string(r.data[at:at+4]) == "null"
}

// opens reports that the value at at begins with first.
func (r *reading) opens(at int, first byte) bool { return at < len(r.data) && r.data[at] == first }

func decodeRaw(r *reading, at, depth int, target reflect.Value) int {
	end := r.skip(at, depth)
	if end >= 0 {
		target.SetBytes(r.raw(at, end))
	}
	return end
}

func decodeRaws(r *reading, at, depth int, target reflect.Value) int {
	if r.isNull(at) {
		return at + 4
	}
	if !r.opens(at, '[') {
		return -1
	}
	raws := []json.RawMessage{}
	end := r.elements(at, depth, func(at int) int {
		end := r.skip(at, depth+1)
		if end >= 0 {
			raws = append(raws, r.raw(at, end))
		}
		return end
	})
	if end >= 0 {
		target.Set(reflect.ValueOf(raws))
	}
	return end
}

func decodeRawMap(r *reading, at, depth int, target reflect.Value) int {
	if r.isNull(at) {
		return at + 4
	}
	if !r.opens(at, '{') {
		return -1
	}
	raws := map[string]json.RawMessage{}
	end := r.members(at, depth, func(found text, at int) int {
		name, ok := r.unquote(found)
		end := r.skip(at, depth+1)
		if !ok || end < 0 {
			return -1
		}
		raws[name] = r.raw(at, end)
		return end
	})
	if end >= 0 {
		target.Set(reflect.ValueOf(raws))
	}
	return end
}

func decodeString(r *reading, at, _ int, target reflect.Value) int {
	if r.isNull(at) {
		return at + 4
	}
	if !r.opens(at, '"') {
		return -1
	}
	found, ok := r.text(at + 1)
	if !ok {
		return -1
	}
	value, ok := r.unquote(found)
	if !ok {
		return -1
	}
	target.SetString(value)
	return found.to + 1
}

func decodeBool(r *reading, at, _ int, target reflect.Value) int {
	if at >= len(r.data) || r.data[at] != 't' && r.data[at] != 'f' && r.data[at] != 'n' {
		return -1
	}
	end := scalar(r.data, at)
	if end >= 0 && r.data[at] != 'n' {
		target.SetBool(r.data[at] == 't')
	}
	return end
}

func decodeInt(r *reading, at, _ int, target reflect.Value) int {
	return r.number(at, func(literal string) bool {
		value, err := strconv.ParseInt(literal, 10, 64)
		if err != nil || target.OverflowInt(value) {
			return false
		}
		target.SetInt(value)
		return true
	})
}

func decodeFloat(r *reading, at, _ int, target reflect.Value) int {
	return r.number(at, func(literal string) bool {
		value, err := strconv.ParseFloat(literal, target.Type().Bits())
		if err != nil || target.OverflowFloat(value) {
			return false
		}
		target.SetFloat(value)
		return true
	})
}

func (r *reading) number(at int, set func(string) bool) int {
	if r.isNull(at) {
		return at + 4
	}
	if at >= len(r.data) {
		return -1
	}
	end := number(r.data, at)
	if end < 0 || !set(string(r.data[at:end])) {
		return -1
	}
	return end
}

func decodePointer(r *reading, at, depth int, target reflect.Value) int {
	if r.isNull(at) {
		return at + 4
	}
	value := reflect.New(target.Type().Elem())
	end := decodeAny(r, at, depth, value.Elem())
	if end >= 0 {
		target.Set(value)
	}
	return end
}

func decodeSlice(r *reading, at, depth int, target reflect.Value) int {
	if r.isNull(at) {
		return at + 4
	}
	if !r.opens(at, '[') {
		return -1
	}
	target.Set(reflect.MakeSlice(target.Type(), 0, 0))
	return r.elements(at, depth, func(at int) int {
		length := target.Len()
		target.Grow(1)
		target.SetLen(length + 1)
		target.Index(length).SetZero()
		return decodeAny(r, at, depth+1, target.Index(length))
	})
}

// structField is a member of a struct by its name.
type structField struct {
	name                string
	index               int
	omitEmpty, omitZero bool
}

// structFields are the members of a struct type. ok is false for one whose members
// encoding/json finds by more than their names, as it does embedded ones, or reads out of
// strings.
func structFields(t reflect.Type) (fields []structField, ok bool) {
	names := map[string]bool{}
	for index := range t.NumField() {
		field := t.Field(index)
		if field.Anonymous {
			return nil, false
		}
		name, options, _ := strings.Cut(field.Tag.Get("json"), ",")
		if !field.IsExported() || name == "-" && options == "" {
			continue
		}
		if name == "" {
			name = field.Name
		}
		if names[name] || !plainName(name) || options != "" && options != "omitempty" && options != "omitzero" {
			return nil, false
		}
		names[name] = true
		fields = append(fields, structField{name: name, index: index, omitEmpty: options == "omitempty", omitZero: options == "omitzero"})
	}
	return fields, len(fields) <= 64
}

func plainName(name string) bool {
	return strings.IndexFunc(name, func(c rune) bool {
		return c != '_' && c != '-' && (c < '0' || c > '9') && (c < 'A' || c > 'Z') && (c < 'a' || c > 'z')
	}) < 0
}

func structDecoder(t reflect.Type) decoder {
	fields, ok := structFields(t)
	if !ok {
		return nil
	}
	byName := make(map[string]int, len(fields))
	for position, field := range fields {
		byName[field.name] = position
	}
	return func(r *reading, at, depth int, target reflect.Value) int {
		if r.isNull(at) {
			return at + 4
		}
		if !r.opens(at, '{') {
			return -1
		}
		seen := uint64(0)
		return r.members(at, depth, func(found text, at int) int {
			name := r.data[found.from:found.to]
			if position, known := byName[string(name)]; known {
				if seen&(1<<position) != 0 {
					return -1 // encoding/json merges the second into the first
				}
				seen |= 1 << position
				return decodeAny(r, at, depth+1, target.Field(fields[position].index))
			}
			// encoding/json also takes a name that differs in case, and beyond ASCII one
			// letter is another's: the long s is an s.
			if r.Strict || found.escaped || !ascii(name) || likeAName(fields, name) {
				return -1
			}
			return r.skip(at, depth+1)
		})
	}
}

func ascii(name []byte) bool {
	for _, c := range name {
		if c >= utf8.RuneSelf {
			return false
		}
	}
	return true
}

func likeAName(fields []structField, name []byte) bool {
	for _, field := range fields {
		if len(field.name) == len(name) && strings.EqualFold(field.name, string(name)) {
			return true
		}
	}
	return false
}
