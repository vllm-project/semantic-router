// Package wirejson reads and writes the JSON of model requests with the results of
// encoding/json, in a fraction of its time.
//
// An agent sends its whole conversation with every step, and most of it is long strings.
// encoding/json reads those byte by byte, and once more at each level that a codec takes
// apart. This package goes over them eight bytes at a time.
//
// It never decides what is wrong with a document. Where it meets anything but a plain
// document for a plain type, encoding/json or the caller's own check does the whole work,
// so that errors and rare cases stay theirs.
package wirejson

import (
	"bytes"
	"encoding/binary"
	"math/bits"
	"strings"
	"unicode/utf16"
	"unicode/utf8"
)

// maxNesting bounds the recursion. encoding/json reads what is deeper.
const maxNesting = 1000

const (
	eachByte = 0x0101010101010101
	highBits = 0x8080808080808080
)

// textEnds has the high bit set in the first byte of word that ends plain text in a
// string: a quote, a backslash or a control character. Bytes after it may be marked too.
func textEnds(word uint64) uint64 {
	return ((word - eachByte*' ') | ((word ^ eachByte*'"') - eachByte) | ((word ^ eachByte*'\\') - eachByte)) &^ word & highBits
}

// document is JSON that is gone through. In a checked one (Options.Checked) a string ends at
// the first quote that isn't escaped, whatever else is in it.
type document struct {
	data    []byte
	checked bool
}

// text is what stands between the quotes of a string.
type text struct {
	from, to int
	// escaped reports escapes in it, coded those of UTF-16 among them, and wide bytes beyond
	// ASCII, whose UTF-8 is not checked here.
	escaped, coded, wide bool
}

// text finds the text that begins at at. ok is false when no quote ends it or when it holds
// what JSON forbids.
func (d *document) text(at int) (found text, ok bool) {
	found.from = at
	if d.checked {
		found.to = d.textEnd(at)
		found.escaped = found.to >= 0 && bytes.IndexByte(d.data[at:found.to], '\\') >= 0
		return found, found.to >= 0
	}
	data := d.data
	var seen uint64
	for {
		for at+8 <= len(data) {
			word := binary.LittleEndian.Uint64(data[at:])
			if ends := textEnds(word); ends != 0 {
				plain := bits.TrailingZeros64(ends) &^ 7
				seen |= word & (1<<plain - 1)
				at += plain / 8
				break
			}
			seen |= word
			at += 8
		}
		for at < len(data) && data[at] >= ' ' && data[at] != '"' && data[at] != '\\' {
			seen |= uint64(data[at])
			at++
		}
		if at+1 < len(data) && data[at] == '\\' {
			found.escaped = true
			switch data[at+1] {
			case '"', '\\', '/', 'b', 'f', 'n', 'r', 't':
				at += 2
				continue
			case 'u':
				if _, ok := hexQuad(data, at+2); ok {
					found.coded = true
					at += 6
					continue
				}
			}
			return found, false
		}
		found.to, found.wide = at, seen&highBits != 0
		return found, at < len(data) && data[at] == '"'
	}
}

// textEnd is where the text that begins at at ends, or -1.
func (d *document) textEnd(at int) int {
	if !d.checked {
		if found, ok := d.text(at); ok {
			return found.to
		}
		return -1
	}
	for from := at; ; at++ {
		next := bytes.IndexByte(d.data[at:], '"')
		if next < 0 {
			return -1
		}
		at += next
		escapes := at
		for escapes > from && d.data[escapes-1] == '\\' {
			escapes--
		}
		if (at-escapes)%2 == 0 {
			return at
		}
	}
}

func hexQuad(data []byte, at int) (rune, bool) {
	if at+4 > len(data) {
		return 0, false
	}
	var value rune
	for _, c := range data[at : at+4] {
		switch {
		case '0' <= c && c <= '9':
			c -= '0'
		case 'a' <= c && c <= 'f':
			c -= 'a' - 10
		case 'A' <= c && c <= 'F':
			c -= 'A' - 10
		default:
			return 0, false
		}
		value = value<<4 | rune(c)
	}
	return value, true
}

// unquote is what a text says. ok is false for one that encoding/json would mend: a lone
// surrogate, or bytes that are not UTF-8.
func (d *document) unquote(t text) (value string, ok bool) {
	data := d.data[t.from:t.to]
	if t.wide && !utf8.Valid(data) {
		return "", false
	}
	if !t.escaped {
		return string(data), true
	}
	var out strings.Builder
	out.Grow(len(data))
	for {
		next := bytes.IndexByte(data, '\\')
		if next < 0 {
			out.Write(data)
			return out.String(), true
		}
		out.Write(data[:next])
		switch c := data[next+1]; c {
		case 'b':
			out.WriteByte('\b')
		case 'f':
			out.WriteByte('\f')
		case 'n':
			out.WriteByte('\n')
		case 'r':
			out.WriteByte('\r')
		case 't':
			out.WriteByte('\t')
		case 'u':
			char, _ := hexQuad(data, next+2)
			if utf16.IsSurrogate(char) {
				low, ok := lowSurrogate(data, next+6)
				if char = utf16.DecodeRune(char, low); !ok || char == utf8.RuneError {
					return "", false
				}
				next += 6
			}
			out.WriteRune(char)
			next += 4
		default:
			out.WriteByte(c)
		}
		data = data[next+2:]
	}
}

// lowSurrogate is the second half of a surrogate pair, an escape at at.
func lowSurrogate(data []byte, at int) (rune, bool) {
	if at+6 > len(data) || data[at] != '\\' || data[at+1] != 'u' {
		return 0, false
	}
	return hexQuad(data, at+2)
}

func space(data []byte, at int) int {
	for at < len(data) && (data[at] == ' ' || data[at] == '\n' || data[at] == '\r' || data[at] == '\t') {
		at++
	}
	return at
}

// skip is the index after the value that begins at at, or -1 where no JSON value does.
func (d *document) skip(at, depth int) int {
	if at >= len(d.data) {
		return -1
	}
	switch d.data[at] {
	case '"':
		end := d.textEnd(at + 1)
		if end < 0 {
			return -1
		}
		return end + 1
	case '{':
		return d.members(at, depth, func(_ text, at int) int { return d.skip(at, depth+1) })
	case '[':
		return d.elements(at, depth, func(at int) int { return d.skip(at, depth+1) })
	default:
		return scalar(d.data, at)
	}
}

// scalar is the index after the literal or number at at, or -1.
func scalar(data []byte, at int) int {
	word := ""
	switch data[at] {
	case 't':
		word = "true"
	case 'f':
		word = "false"
	case 'n':
		word = "null"
	default:
		return number(data, at)
	}
	if len(data)-at < len(word) || string(data[at:at+len(word)]) != word {
		return -1
	}
	return at + len(word)
}

func number(data []byte, at int) int {
	digits := func() bool {
		from := at
		for at < len(data) && '0' <= data[at] && data[at] <= '9' {
			at++
		}
		return at > from
	}
	if data[at] == '-' {
		at++
	}
	if at < len(data) && data[at] == '0' {
		at++
	} else if !digits() {
		return -1
	}
	if at < len(data) && data[at] == '.' {
		at++
		if !digits() {
			return -1
		}
	}
	if at < len(data) && (data[at] == 'e' || data[at] == 'E') {
		at++
		if at < len(data) && (data[at] == '+' || data[at] == '-') {
			at++
		}
		if !digits() {
			return -1
		}
	}
	return at
}

// members goes over the members of the object at at. value gets a member's name and where
// its value begins, and returns the index after it, or -1.
func (d *document) members(at, depth int, value func(name text, at int) int) int {
	data := d.data
	if depth >= maxNesting {
		return -1
	}
	at = space(data, at+1)
	if at < len(data) && data[at] == '}' {
		return at + 1
	}
	for {
		if at >= len(data) || data[at] != '"' {
			return -1
		}
		name, ok := d.text(at + 1)
		if !ok {
			return -1
		}
		at = space(data, name.to+1)
		if at >= len(data) || data[at] != ':' {
			return -1
		}
		if at = value(name, space(data, at+1)); at < 0 {
			return -1
		}
		at = space(data, at)
		if at >= len(data) {
			return -1
		}
		switch data[at] {
		case ',':
			at = space(data, at+1)
		case '}':
			return at + 1
		default:
			return -1
		}
	}
}

// elements goes over the elements of the array at at, as members does over an object's.
func (d *document) elements(at, depth int, value func(at int) int) int {
	data := d.data
	if depth >= maxNesting {
		return -1
	}
	at = space(data, at+1)
	if at < len(data) && data[at] == ']' {
		return at + 1
	}
	for {
		if at = value(at); at < 0 {
			return -1
		}
		at = space(data, at)
		if at >= len(data) {
			return -1
		}
		switch data[at] {
		case ',':
			at = space(data, at+1)
		case ']':
			return at + 1
		default:
			return -1
		}
	}
}
