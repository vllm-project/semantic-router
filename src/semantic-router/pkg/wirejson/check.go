package wirejson

import (
	"bytes"
	"strings"
	"unicode/utf16"
	"unicode/utf8"
)

// Rules are what Check holds a document to beside JSON's own.
type Rules struct {
	// Depth is how deep a value may lie, the document itself at 0.
	Depth int
	// FoldNames takes two members of one object for the same when their names differ in
	// case alone, as encoding/json does for a struct.
	FoldNames bool
	// Shape is what the document has to be, nil for anything.
	Shape *Shape
}

// Shape is the form of a value: an object of known members, or an array. A null passes
// for either.
type Shape struct {
	// Members are an object's, each with its shape or nil for anything. Nil for an array.
	Members map[string]*Shape
	// Element is the shape of an array's elements, nil for anything.
	Element *Shape
}

func (s *Shape) opens() byte {
	if s.Members != nil {
		return '{'
	}
	return '['
}

// Check reports whether body is one JSON document in UTF-8 that keeps to rules, with no
// member twice in an object and no half of a surrogate pair. It says nothing of what is
// wrong with one that isn't.
func Check(body []byte, rules Rules) bool {
	if rules.Depth <= 0 || rules.Depth >= maxNesting || !utf8.Valid(body) {
		return false
	}
	c := checker{document: document{data: body}, rules: rules, names: make([]memberName, 0, 32)}
	at := c.value(space(body, 0), 0, rules.Shape)
	return at >= 0 && space(body, at) == len(body)
}

type checker struct {
	document
	rules Rules
	// names are those of the open objects, each object's after its parent's.
	names []memberName
}

// memberName is a name as members are compared by it. simple says that it is as it stands
// in the document: ASCII without an escape, perhaps in capitals.
type memberName struct {
	text   []byte
	simple bool
}

func (c *checker) value(at, depth int, shape *Shape) int {
	if depth > c.rules.Depth || at >= len(c.data) {
		return -1
	}
	first := c.data[at]
	if shape != nil && first != 'n' && first != shape.opens() {
		return -1
	}
	switch first {
	case '"':
		found, ok := c.text(at + 1)
		if !ok || found.coded && !wholePairs(c.data[found.from:found.to]) {
			return -1
		}
		return found.to + 1
	case '{':
		return c.object(at, depth, shape)
	case '[':
		var element *Shape
		if shape != nil {
			element = shape.Element
		}
		return c.elements(at, depth, func(at int) int { return c.value(at, depth+1, element) })
	default:
		return scalar(c.data, at)
	}
}

func (c *checker) object(at, depth int, shape *Shape) int {
	parents := len(c.names)
	var many map[string]struct{}
	end := c.members(at, depth, func(found text, at int) int {
		name := memberName{text: c.data[found.from:found.to], simple: !found.escaped && !found.wide}
		if !name.simple {
			decoded, ok := c.unquote(found)
			if !ok {
				return -1
			}
			name.text = []byte(decoded)
		}
		var member *Shape
		if shape != nil {
			known := false
			if member, known = shape.Members[string(name.text)]; !known {
				return -1
			}
		}
		if !name.simple && c.rules.FoldNames {
			name.text = []byte(strings.ToLower(string(name.text)))
		}
		if !c.first(name, parents, &many) {
			return -1
		}
		return c.value(at, depth+1, member)
	})
	c.names = c.names[:parents]
	return end
}

// first adds a name to those after parents, unless one of them is the same. many holds the
// names of an object with more than a few.
func (c *checker) first(name memberName, parents int, many *map[string]struct{}) bool {
	const few = 24
	own := c.names[parents:]
	if len(own) < few {
		for _, other := range own {
			if c.same(name, other) {
				return false
			}
		}
		c.names = append(c.names, name)
		return true
	}
	if *many == nil {
		*many = make(map[string]struct{}, 4*few)
		for _, other := range own {
			(*many)[c.key(other)] = struct{}{}
		}
	}
	key := c.key(name)
	if _, twice := (*many)[key]; twice {
		return false
	}
	(*many)[key] = struct{}{}
	return true
}

func (c *checker) same(a, b memberName) bool {
	if len(a.text) != len(b.text) {
		return false
	}
	if !c.rules.FoldNames || !a.simple && !b.simple {
		return bytes.Equal(a.text, b.text)
	}
	for i := range a.text {
		if lower(a.text[i]) != lower(b.text[i]) {
			return false
		}
	}
	return true
}

func (c *checker) key(name memberName) string {
	if c.rules.FoldNames {
		return strings.ToLower(string(name.text))
	}
	return string(name.text)
}

func lower(c byte) byte {
	if 'A' <= c && c <= 'Z' {
		return c + ('a' - 'A')
	}
	return c
}

// wholePairs reports that no escape in the text of a string is half a surrogate pair.
func wholePairs(data []byte) bool {
	for {
		next := bytes.IndexByte(data, '\\')
		if next < 0 {
			return true
		}
		after := next + 2
		if data[next+1] == 'u' {
			after = next + 6
			if char, _ := hexQuad(data, next+2); utf16.IsSurrogate(char) {
				low, ok := lowSurrogate(data, next+6)
				if !ok || utf16.DecodeRune(char, low) == utf8.RuneError {
					return false
				}
				after = next + 12
			}
		}
		data = data[after:]
	}
}
