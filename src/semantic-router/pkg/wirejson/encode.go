package wirejson

import (
	"bytes"
	"encoding"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"maps"
	"math/bits"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"sync"
	"unicode/utf8"
)

// Marshal is json.Marshal: the same bytes, or the same error.
func Marshal(value any) ([]byte, error) {
	if v := reflect.ValueOf(value); v.IsValid() {
		if encode := encoderOf(v.Type()); encode != nil {
			buffer := buffers.Get().(*[]byte)
			defer buffers.Put(buffer)
			if out, ok := encode((*buffer)[:0], v, 0); ok {
				*buffer = out
				return bytes.Clone(out), nil
			}
		}
	}
	return json.Marshal(value)
}

// buffers are where Marshal writes, so that a long conversation doesn't grow a new one at
// each level.
var buffers = sync.Pool{New: func() any { return new([]byte) }}

// Appender is a type that appends its own JSON. The bytes have to be those that
// json.Marshal gives for it, so compact and with HTML escaped.
type Appender interface {
	AppendJSON(out []byte) ([]byte, error)
}

// encoder appends a value. ok is false for one that encoding/json has to write.
type encoder func(out []byte, value reflect.Value, depth int) (appended []byte, ok bool)

var (
	encoders sync.Map // reflect.Type to encoder, nil for a type of encoding/json's own

	appenderType      = reflect.TypeFor[Appender]()
	marshalerType     = reflect.TypeFor[json.Marshaler]()
	textMarshalerType = reflect.TypeFor[encoding.TextMarshaler]()
	isZeroerType      = reflect.TypeFor[interface{ IsZero() bool }]()
)

func encoderOf(t reflect.Type) encoder {
	if known, ok := encoders.Load(t); ok {
		return known.(encoder)
	}
	known, _ := encoders.LoadOrStore(t, newEncoder(t))
	return known.(encoder)
}

func newEncoder(t reflect.Type) encoder {
	switch {
	case t == rawType:
		return encodeRaw
	case t == rawMapType:
		return encodeRawMap
	case t.Implements(appenderType) && t.Kind() != reflect.Pointer:
		return encodeAppender
	case t == numberType || reflect.PointerTo(t).Implements(marshalerType) || reflect.PointerTo(t).Implements(textMarshalerType):
		return nil
	}
	switch t.Kind() {
	case reflect.String:
		return func(out []byte, value reflect.Value, _ int) ([]byte, bool) {
			return AppendString(out, value.String()), true
		}
	case reflect.Bool:
		return func(out []byte, value reflect.Value, _ int) ([]byte, bool) {
			return strconv.AppendBool(out, value.Bool()), true
		}
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		return func(out []byte, value reflect.Value, _ int) ([]byte, bool) {
			return strconv.AppendInt(out, value.Int(), 10), true
		}
	case reflect.Pointer:
		return encodePointer
	case reflect.Slice:
		if t.Elem().Kind() == reflect.Uint8 {
			return nil // base64
		}
		return encodeSlice
	case reflect.Struct:
		return structEncoder(t)
	default:
		return nil
	}
}

// encodeAny appends a value of any type, by encoding/json where encoderOf has nothing.
func encodeAny(out []byte, value reflect.Value, depth int) ([]byte, bool) {
	if depth >= maxNesting {
		return nil, false
	}
	if encode := encoderOf(value.Type()); encode != nil {
		return encode(out, value, depth)
	}
	if value.CanAddr() && !value.Type().Implements(marshalerType) && !value.Type().Implements(textMarshalerType) {
		if pointer := reflect.PointerTo(value.Type()); pointer.Implements(marshalerType) || pointer.Implements(textMarshalerType) {
			return nil, false // written by its pointer's method, which a copy doesn't have
		}
	}
	own, err := json.Marshal(value.Interface())
	return append(out, own...), err == nil
}

func encodeAppender(out []byte, value reflect.Value, _ int) ([]byte, bool) {
	out, err := value.Interface().(Appender).AppendJSON(out)
	return out, err == nil
}

func encodeRaw(out []byte, value reflect.Value, _ int) ([]byte, bool) {
	if value.IsNil() {
		return append(out, "null"...), true
	}
	return AppendCompact(out, value.Bytes())
}

func encodeRawMap(out []byte, value reflect.Value, _ int) ([]byte, bool) {
	if value.IsNil() {
		return append(out, "null"...), true
	}
	raws := value.Interface().(map[string]json.RawMessage)
	out = append(out, '{')
	for index, name := range slices.Sorted(maps.Keys(raws)) {
		if index > 0 {
			out = append(out, ',')
		}
		out = append(AppendString(out, name), ':')
		if raws[name] == nil {
			out = append(out, "null"...)
			continue
		}
		var ok bool
		if out, ok = AppendCompact(out, raws[name]); !ok {
			return nil, false
		}
	}
	return append(out, '}'), true
}

func encodePointer(out []byte, value reflect.Value, depth int) ([]byte, bool) {
	if value.IsNil() {
		return append(out, "null"...), true
	}
	return encodeAny(out, value.Elem(), depth+1)
}

func encodeSlice(out []byte, value reflect.Value, depth int) ([]byte, bool) {
	if value.IsNil() {
		return append(out, "null"...), true
	}
	out = append(out, '[')
	for index := range value.Len() {
		if index > 0 {
			out = append(out, ',')
		}
		var ok bool
		if out, ok = encodeAny(out, value.Index(index), depth+1); !ok {
			return nil, false
		}
	}
	return append(out, ']'), true
}

func structEncoder(t reflect.Type) encoder {
	fields, ok := encodedFields(t)
	if !ok {
		return nil
	}
	return func(out []byte, value reflect.Value, depth int) ([]byte, bool) {
		return appendMembers(out, value, fields, depth, nil)
	}
}

func encodedFields(t reflect.Type) (fields []structField, ok bool) {
	fields, ok = structFields(t)
	for _, field := range fields {
		if of := t.Field(field.index).Type; field.omitZero && (of.Implements(isZeroerType) || reflect.PointerTo(of).Implements(isZeroerType)) {
			return nil, false
		}
	}
	return fields, ok
}

func appendMembers(out []byte, value reflect.Value, fields []structField, depth int, always []string) ([]byte, bool) {
	out = append(out, '{')
	empty := len(out)
	for _, field := range fields {
		member := value.Field(field.index)
		if (field.omitEmpty && isEmpty(member) || field.omitZero && member.IsZero()) && !slices.Contains(always, field.name) {
			continue
		}
		if len(out) > empty {
			out = append(out, ',')
		}
		out = append(append(append(out, '"'), field.name...), '"', ':')
		var ok bool
		if out, ok = encodeAny(out, member, depth+1); !ok {
			return nil, false
		}
	}
	return append(out, '}'), true
}

var sortedFields sync.Map // reflect.Type to []structField

// AppendSorted appends a struct as json.Marshal writes it, but with its members in the
// order of their names, as json.Marshal writes a map's. The members in always are written
// also when their tag would leave them out for being empty.
func AppendSorted(out []byte, value any, always ...string) ([]byte, error) {
	v := reflect.ValueOf(value)
	known, ok := sortedFields.Load(v.Type())
	if !ok {
		fields, plain := encodedFields(v.Type())
		if !plain {
			return nil, fmt.Errorf("wirejson: the members of %T cannot be sorted", value)
		}
		slices.SortFunc(fields, func(a, b structField) int { return strings.Compare(a.name, b.name) })
		known, _ = sortedFields.LoadOrStore(v.Type(), fields)
	}
	if out, ok = appendMembers(out, v, known.([]structField), 0, always); ok {
		return out, nil
	}
	if _, err := json.Marshal(value); err != nil {
		return nil, err
	}
	return nil, fmt.Errorf("wirejson: %T cannot be written", value)
}

// isEmpty is what encoding/json leaves out for omitempty.
func isEmpty(value reflect.Value) bool {
	switch value.Kind() {
	case reflect.Array, reflect.Map, reflect.Slice, reflect.String:
		return value.Len() == 0
	case reflect.Struct, reflect.Chan, reflect.Func, reflect.Complex64, reflect.Complex128:
		return false
	default:
		return value.IsZero()
	}
}

const hexDigits = "0123456789abcdef"

// textEscapes has the high bit set in the first byte of word that json.Marshal doesn't
// write as it is in a string, beyond textEnds: what HTML reads, and all that isn't ASCII,
// which may be a line separator or no UTF-8.
func textEscapes(word uint64) uint64 {
	html := (((word ^ eachByte*'<') - eachByte) | ((word ^ eachByte*'>') - eachByte) | ((word ^ eachByte*'&') - eachByte)) &^ word
	return (html | textEnds(word) | word) & highBits
}

// eight is the first eight bytes of text as binary.LittleEndian reads them.
func eight(text string) uint64 {
	_ = text[7]
	return uint64(text[0]) | uint64(text[1])<<8 | uint64(text[2])<<16 | uint64(text[3])<<24 |
		uint64(text[4])<<32 | uint64(text[5])<<40 | uint64(text[6])<<48 | uint64(text[7])<<56
}

// AppendString appends text as json.Marshal writes it.
func AppendString(out []byte, text string) []byte {
	out = append(slices.Grow(out, len(text)+2), '"')
	from, at := 0, 0
	for at < len(text) {
		if at+8 <= len(text) {
			escapes := textEscapes(eight(text[at : at+8]))
			if escapes == 0 {
				at += 8
				continue
			}
			at += bits.TrailingZeros64(escapes) / 8
		}
		c := text[at]
		if c >= utf8.RuneSelf {
			char, size := utf8.DecodeRuneInString(text[at:])
			switch {
			case char == utf8.RuneError && size == 1:
				out = append(append(out, text[from:at]...), `\ufffd`...)
				from = at + size
			case char == '\u2028' || char == '\u2029':
				out = append(append(out, text[from:at]...), '\\', 'u', '2', '0', '2', hexDigits[char&0xF])
				from = at + size
			}
			at += size
			continue
		}
		if c >= ' ' && c != '"' && c != '\\' && c != '<' && c != '>' && c != '&' {
			at++
			continue
		}
		out = append(out, text[from:at]...)
		switch c {
		case '"', '\\':
			out = append(out, '\\', c)
		case '\b':
			out = append(out, '\\', 'b')
		case '\f':
			out = append(out, '\\', 'f')
		case '\n':
			out = append(out, '\\', 'n')
		case '\r':
			out = append(out, '\\', 'r')
		case '\t':
			out = append(out, '\\', 't')
		default:
			out = append(out, '\\', 'u', '0', '0', hexDigits[c>>4], hexDigits[c&0xF])
		}
		at++
		from = at
	}
	return append(append(out, text[from:]...), '"')
}

// AppendCompact appends a JSON value as json.Marshal does that of a json.RawMessage:
// without the space between its tokens, and with HTML and line separators escaped. ok is
// false when raw is no JSON.
func AppendCompact(out, raw []byte) (appended []byte, ok bool) {
	at := space(raw, 0)
	end := (&document{data: raw}).skip(at, 0)
	if end < 0 || space(raw, end) != len(raw) {
		return nil, false
	}
	out = slices.Grow(out, end-at)
	from := at
	for at < end {
		switch raw[at] {
		case '"':
			quote, marked := textMarks(raw, at+1)
			if marked {
				out = append(out, raw[from:at]...)
				out = appendMarked(out, raw[at:quote])
				from = quote
			}
			at = quote + 1
		case ' ', '\n', '\r', '\t':
			out = append(out, raw[from:at]...)
			at = space(raw, at)
			from = at
		default:
			at++
		}
	}
	return append(out, raw[from:end]...), true
}

// marks has the high bit set in the bytes of word that begin what json.Marshal escapes in
// a json.RawMessage, or may: <, >, & and the first byte of a line separator.
func marks(word uint64) uint64 {
	wide := word ^ eachByte*0xE2
	html := (((word ^ eachByte*'<') - eachByte) | ((word ^ eachByte*'>') - eachByte) | ((word ^ eachByte*'&') - eachByte)) &^ word
	return (html | (wide-eachByte)&^wide) & highBits
}

// textMarks is the end of a string's text that skip has been over, as text gives it, and
// whether marks are in it.
func textMarks(data []byte, at int) (end int, marked bool) {
	var seen uint64
	for {
		for at+8 <= len(data) {
			word := binary.LittleEndian.Uint64(data[at:])
			ends := textEnds(word)
			if ends != 0 {
				break
			}
			seen |= marks(word)
			at += 8
		}
		for data[at] != '"' && data[at] != '\\' {
			seen |= marks(uint64(data[at]) | (eachByte - 1))
			at++
		}
		if data[at] == '"' {
			return at, seen != 0
		}
		at += 2
	}
}

// appendMarked appends a string's text with what marks finds in it escaped.
func appendMarked(out, text []byte) []byte {
	from := 0
	for at := 0; at < len(text); at++ {
		switch c := text[at]; {
		case c == '<' || c == '>' || c == '&':
			out = append(append(out, text[from:at]...), '\\', 'u', '0', '0', hexDigits[c>>4], hexDigits[c&0xF])
			from = at + 1
		case c == 0xE2 && at+2 < len(text) && text[at+1] == 0x80 && text[at+2]&^1 == 0xA8:
			out = append(append(out, text[from:at]...), '\\', 'u', '2', '0', '2', hexDigits[text[at+2]&0xF])
			at += 2
			from = at + 1
		}
	}
	return append(out, text[from:]...)
}
