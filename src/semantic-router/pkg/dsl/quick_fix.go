package dsl

import (
	"fmt"
	"strings"

	"github.com/alecthomas/participle/v2/lexer"
)

// QuickFix suggests an automated repair.
type QuickFix struct {
	Description string // e.g. "Change to \"math\""
	NewText     string // the DSL text that replaces Target
	// Target is the text the repair replaces. It is nil when the repair is
	// advice that no single edit carries out, and nothing may be replaced then.
	Target *SourceSpan
}

// SourceSpan is the half-open byte range [Start, End) of the validated source.
// A quick fix's span is not its diagnostic's position, which may be the block
// that holds the invalid value. An empty span is where text is inserted.
type SourceSpan struct {
	Start int
	End   int
}

// sourceToken is one token of the source, as written. Its zero value belongs
// to an AST that was not parsed from source, where no fix has a target.
type sourceToken struct {
	offset int
	raw    string
}

func tokenAt(pos lexer.Position, raw string) sourceToken {
	return sourceToken{offset: pos.Offset, raw: raw}
}

// stringToken is the token of a value read as a string, quoted or bare.
func stringToken(v *Val) sourceToken {
	switch {
	case v == nil:
		return sourceToken{}
	case v.Str != nil:
		return tokenAt(v.Pos, *v.Str)
	case v.BareStr != nil:
		return tokenAt(v.Pos, *v.BareStr)
	}
	return sourceToken{}
}

func (t sourceToken) quoted() bool {
	return strings.HasPrefix(t.raw, `"`)
}

func (t sourceToken) span() *SourceSpan {
	if t.raw == "" {
		return nil
	}
	return &SourceSpan{Start: t.offset, End: t.offset + len(t.raw)}
}

// valueSpan is the whole of a field's value, or nil when it is not in the source.
func valueSpan(v *Val) *SourceSpan {
	if v == nil {
		return nil
	}
	return &SourceSpan{Start: v.Pos.Offset, End: v.EndPos.Offset}
}

// renameFix replaces a name with the one it was probably meant to be. A quoted
// name keeps its quotes, and a bare one gets them when the new name needs them.
func renameFix(written sourceToken, name, suggestion string) *QuickFix {
	if suggestion == "" || suggestion == name {
		return nil
	}
	fix := &QuickFix{
		Description: fmt.Sprintf("Change to %q", suggestion),
		NewText:     suggestion,
		Target:      written.span(),
	}
	quoted := fmt.Sprintf("%q", suggestion)
	switch {
	case written.quoted():
		fix.Target.Start++
		fix.Target.End--
		fix.NewText = quoted[1 : len(quoted)-1]
	case written.raw != "" && (!bareIdentifier.MatchString(suggestion) || suggestion == "true" || suggestion == "false"):
		fix.NewText = quoted
	}
	return fix
}

// setFieldFix sets a block's field: it replaces the value the field has, or
// writes the field in front of the block's first one, or of its closing brace.
func (v *Validator) setFieldFix(description string, fields []*FieldEntry, blockEnd int, key, value string) *QuickFix {
	if written := fieldValues(fields)[key]; written != nil {
		return &QuickFix{Description: description, NewText: value, Target: valueSpan(written)}
	}
	at := blockEnd - len("}")
	if len(fields) > 0 {
		at = fields[0].Pos.Offset
	}
	fix := &QuickFix{Description: description, NewText: key + ": " + value}
	if at <= 0 || at > len(v.source) {
		return fix
	}
	fix.Target = &SourceSpan{Start: at, End: at}
	fix.NewText += separatorBefore(v.source, at)
	return fix
}

// separatorBefore is the line break and indentation in front of offset when
// nothing else precedes it on its line, and a space otherwise.
func separatorBefore(source string, offset int) string {
	line := strings.LastIndexByte(source[:offset], '\n') + 1
	indent := source[line:offset]
	if line == 0 || strings.Trim(indent, " \t") != "" {
		return " "
	}
	if strings.HasSuffix(source[:line], "\r\n") {
		return "\r\n" + indent
	}
	return "\n" + indent
}

// fieldValues are the values of a block's fields where the source has them. As
// in entriesToMap, the last of two entries for one key counts.
func fieldValues(entries []*FieldEntry) map[string]*Val {
	values := make(map[string]*Val, len(entries))
	for _, entry := range entries {
		if entry != nil && entry.Value != nil {
			values[entry.Key] = entry.Value
		}
	}
	return values
}

// objectValues are the values of an object's entries where the source has them.
func (v *Val) objectValues() map[string]*Val {
	if v == nil || v.Object == nil {
		return nil
	}
	values := make(map[string]*Val, len(v.Object.Fields))
	for _, entry := range v.Object.Fields {
		if entry != nil && entry.Value != nil {
			values[unquoteIdent(entry.Key)] = entry.Value
		}
	}
	return values
}

// stringItem is the token of the index-th string in an array of values, which
// is how the AST's string lists count them.
func (v *Val) stringItem(index int) sourceToken {
	if v == nil || v.ArrayVal == nil {
		return sourceToken{}
	}
	for _, item := range v.ArrayVal.Items {
		token := stringToken(item)
		if token.raw == "" {
			continue
		}
		if index == 0 {
			return token
		}
		index--
	}
	return sourceToken{}
}

// item is the value's array item at index, or nil when it has none.
func (v *Val) item(index int) *Val {
	if v == nil || v.ArrayVal == nil || index >= len(v.ArrayVal.Items) {
		return nil
	}
	return v.ArrayVal.Items[index]
}
