package llmprotocol

import (
	"bytes"
	"compress/zlib"
	"encoding/base64"
	"io"
	"net/http"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// A file counts what a provider reads out of it, not its bytes. A PDF counts
// by the page: providers read a page's text, some 1,500 to 3,000 tokens when
// it is full, and most a picture of it as well. A text file goes in whole.
// Of any other document, and of a PDF whose pages the Router cannot count,
// the size is all there is to go by, and pictures and fonts take most of it:
// a token for each InputFileBytesPerToken, up to what a hundred pages count.
const (
	InputFilePageTokens    = 3000
	InputFileBytesPerToken = 16
	InputFileMaxTokens     = 100 * InputFilePageTokens

	// A PDF keeps the root of its page tree near one of its ends: these are
	// the base64 characters read of each, and the bytes of compressed objects
	// unpacked at most. A multiple of four starts at a whole byte.
	fileHeadChars    = 64 << 10
	fileTailChars    = 256 << 10
	pdfUnpackedBytes = 1 << 20
)

var (
	pdfTreeToken    = regexp.MustCompile(`<<|>>|/Type\s*/Pages\b|/Parent\b|/Count\s+\d+`)
	pdfPageCount    = regexp.MustCompile(`/Count\s+(\d+)`)
	pdfLinearized   = regexp.MustCompile(`/Linearized\b[^<>]*/N\s+(\d+)`)
	pdfObjectStream = regexp.MustCompile(`/ObjStm\b[^<>]*>>\s*stream\r?\n`)
)

// InlineFileTokens estimates the tokens of a file sent inline as base64 data.
func InlineFileTokens(data string) int {
	size := base64.StdEncoding.DecodedLen(len(data))
	head, _ := base64.StdEncoding.DecodeString(data[:min(len(data), fileHeadChars)])
	switch kind := http.DetectContentType(head); {
	case strings.HasPrefix(kind, "text/"):
		return textRateTokens(size)
	case kind == "application/pdf":
		tail, _ := base64.StdEncoding.DecodeString(data[max(0, len(data)-fileTailChars)/4*4:])
		if pages := pdfPages(head, tail); pages > 0 {
			return saturatedMultiply(pages, InputFilePageTokens)
		}
	}
	return min(size/InputFileBytesPerToken, InputFileMaxTokens)
}

// pdfPages is the page count of a PDF with these ends: the count at the root of
// its page tree, in plain or in a compressed object stream, or the one that a
// PDF made for the web has in its first object. Zero when neither end names it.
func pdfPages(head, tail []byte) int {
	pages := max(pdfNumber(pdfLinearized, head), pdfRootPages(head), pdfRootPages(tail))
	unpack := int64(pdfUnpackedBytes)
	for _, part := range [][]byte{tail, head} {
		// Writers put the tree after the pages, so the last streams have it.
		for _, at := range slices.Backward(pdfObjectStream.FindAllIndex(part, -1)) {
			if pages > 0 {
				return pages
			}
			stream, err := zlib.NewReader(bytes.NewReader(part[at[1]:]))
			if err != nil {
				continue
			}
			// A stream that the end of part cuts off still gives what it has.
			objects, _ := io.ReadAll(io.LimitReader(stream, unpack))
			unpack -= int64(len(objects))
			pages = pdfRootPages(objects)
		}
	}
	return pages
}

// pdfRootPages is the count of a page tree's root in objects. A node with a
// parent counts only the pages below it.
func pdfRootPages(objects []byte) int {
	if !bytes.Contains(objects, []byte("/Pages")) {
		return 0
	}
	// Keep the fields of each dictionary together across nested resources.
	// Only a complete dictionary can contribute a root count.
	type node struct {
		tree, parent bool
		count        int
	}
	var stack [64]node
	depth := 0
	pages := 0
	for {
		at := pdfTreeToken.FindIndex(objects)
		if at == nil {
			break
		}
		token := objects[at[0]:at[1]]
		objects = objects[at[1]:]
		if token[0] == '<' {
			// Bound scratch space even for a run of unmatched delimiters.
			if depth == len(stack) {
				return pages
			}
			stack[depth] = node{}
			depth++
			continue
		}
		if depth == 0 {
			continue
		}
		top := &stack[depth-1]
		switch {
		case bytes.HasPrefix(token, []byte("/Type")):
			top.tree = true
		case bytes.Equal(token, []byte("/Parent")):
			top.parent = true
		case bytes.HasPrefix(token, []byte("/Count")):
			top.count = pdfNumber(pdfPageCount, token)
		case token[0] == '>':
			if top.tree && !top.parent {
				pages = max(pages, top.count)
			}
			depth--
		}
	}
	return pages
}

// pdfNumber is the number that pattern finds in text, or zero.
func pdfNumber(pattern *regexp.Regexp, text []byte) int {
	found := pattern.FindSubmatch(text)
	if found == nil {
		return 0
	}
	number, err := strconv.Atoi(string(found[1]))
	if err != nil {
		return 0
	}
	return number
}
