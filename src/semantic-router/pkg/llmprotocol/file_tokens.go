package llmprotocol

import (
	"bytes"
	"compress/zlib"
	"encoding/base64"
	"io"
	"net/http"
	"regexp"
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
	pdfObjectHeader = regexp.MustCompile(`(?:^|[\x00\s])([0-9]+)\s+([0-9]+)\s+obj(?:[\x00\t\n\f\r ]|%[^\r\n]*(?:\r\n?|\n))*(<<)`)
	pdfPageTree     = regexp.MustCompile(`/Type\s*/Pages(?:[\s/<>()\[\]%]|$)`)
	pdfTrailerRoot  = regexp.MustCompile(`/Root\s+([0-9]+)\s+([0-9]+)\s+R\b`)
	pdfCatalogPages = regexp.MustCompile(`/Pages\s+([0-9]+)\s+([0-9]+)\s+R\b`)
	pdfStartXRef    = regexp.MustCompile(`startxref\s+([0-9]+)`)
	pdfPageParent   = regexp.MustCompile(`/Parent(?:[\s/<>()\[\]%]|$)`)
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

// pdfPages inspects complete dictionaries in the bounded windows, newest first.
// Incremental saves append objects, including replacements with smaller page
// counts. A linearization hint is useful only when no page tree is in reach.
func pdfPages(head, tail []byte) int {
	// In a small, uncompressed PDF, follow the final trailer's actual
	// catalog and page-tree references rather than guessing from unused roots.
	if bytes.HasPrefix(tail, []byte("%PDF-")) && !pdfObjectStream.Match(tail) {
		if pages, found := pdfReferencedPages(tail); found {
			return pages
		}
	}
	unpack := int64(pdfUnpackedBytes)
	for _, part := range [][]byte{tail, head} {
		if pages, found := pdfPagesInPart(part, &unpack); found {
			return pages
		}
		if unpack == 0 {
			// Stop scanning, but keep the linearization hint as a fallback.
			break
		}
	}
	return pdfNumber(pdfLinearized, head)
}

// pdfReferencedPages handles a complete small PDF with plain objects. The
// final startxref locates either a classic trailer or an xref-stream dictionary.
// Object definitions are read newest first; no xref table is expanded.
func pdfReferencedPages(data []byte) (int, bool) {
	markers := pdfStartXRef.FindAllSubmatch(data, -1)
	if len(markers) == 0 {
		return 0, false
	}
	offset, err := strconv.Atoi(string(markers[len(markers)-1][1]))
	if err != nil || offset < 0 || offset >= len(data) {
		return 0, false
	}
	xref := data[offset:]
	if bytes.HasPrefix(xref, []byte("xref")) {
		at := bytes.Index(xref, []byte("trailer"))
		if at < 0 {
			return 0, false
		}
		xref = xref[at+len("trailer"):]
	}
	at := bytes.Index(xref, []byte("<<"))
	if at < 0 {
		return 0, false
	}
	trailer, _ := pdfDictionaryFields(xref[at:])
	root := pdfTrailerRoot.FindSubmatch(trailer)
	if root == nil {
		return 0, false
	}
	headers := pdfObjectHeader.FindAllSubmatchIndex(data, -1)
	catalog := pdfReferencedFields(data, headers, root[1], root[2])
	pages := pdfCatalogPages.FindSubmatch(catalog)
	if pages == nil {
		return 0, true
	}
	count, _ := pdfRootCount(pdfReferencedFields(data, headers, pages[1], pages[2]))
	return count, true
}

func pdfReferencedFields(data []byte, headers [][]int, number, generation []byte) []byte {
	end := len(data)
	for i := len(headers) - 1; i >= 0; i-- {
		at := headers[i]
		if bytes.Equal(data[at[2]:at[3]], number) && bytes.Equal(data[at[4]:at[5]], generation) {
			fields, _ := pdfDictionaryFields(data[at[6]:end])
			return fields
		}
		end = at[0]
	}
	return nil
}

// pdfPagesInPart walks object definitions backward, treating compressed and
// uncompressed objects in the same order. It does not resolve arbitrary xrefs
// or read the middle of the document; unknown counts use the size fallback.
func pdfPagesInPart(part []byte, unpack *int64) (int, bool) {
	headers := pdfObjectHeader.FindAllSubmatchIndex(part, -1)
	end := len(part)
	for i := len(headers) - 1; i >= 0; i-- {
		at := headers[i]
		object := part[at[6]:end]
		end = at[0]
		fields, length := pdfDictionaryFields(object)
		if length == 0 {
			continue
		}
		if pages, found := pdfRootCount(fields); found {
			return pages, true
		}
		streamAt := pdfObjectStream.FindIndex(object)
		if streamAt == nil || streamAt[0] >= length || streamAt[1] <= length {
			continue
		}
		stream, err := zlib.NewReader(bytes.NewReader(object[streamAt[1]:]))
		if err != nil {
			continue
		}
		objects, _ := io.ReadAll(io.LimitReader(stream, *unpack))
		_ = stream.Close()
		*unpack -= int64(len(objects))
		if pages, found := pdfRootPages(objects); found {
			return pages, true
		}
		if *unpack == 0 {
			break
		}
	}
	return 0, false
}

// pdfRootPages reads top-level dictionaries in an unpacked object stream.
// Nested resources and branch dictionaries are not candidate roots.
func pdfRootPages(objects []byte) (int, bool) {
	pages, found := 0, false
	for {
		start := bytes.Index(objects, []byte("<<"))
		if start < 0 {
			break
		}
		fields, length := pdfDictionaryFields(objects[start:])
		if length == 0 {
			break
		}
		if count, root := pdfRootCount(fields); root {
			pages, found = count, true
		}
		objects = objects[start+length:]
	}
	return pages, found
}

func pdfRootCount(fields []byte) (int, bool) {
	if !pdfPageTree.Match(fields) || pdfPageParent.Match(fields) {
		return 0, false
	}
	return pdfNumber(pdfPageCount, fields), true
}

// pdfDictionaryFields returns only the outer dictionary's fields and the
// length of the complete dictionary. Nested dictionaries, arrays, strings and
// comments cannot supply the root's Type, Parent or Count.
func pdfDictionaryFields(data []byte) ([]byte, int) {
	if !bytes.HasPrefix(data, []byte("<<")) {
		return nil, 0
	}
	var fields []byte
	depth, arrays := 1, 0
	for i := 2; i < len(data); {
		switch data[i] {
		case '<':
			if i+1 < len(data) && data[i+1] == '<' {
				if depth == 1 && arrays == 0 {
					fields = append(fields, ' ')
				}
				depth++
				i += 2
			} else {
				end := bytes.IndexByte(data[i+1:], '>')
				if end < 0 {
					return nil, 0
				}
				i += end + 2
				fields = append(fields, ' ')
			}
		case '>':
			if i+1 >= len(data) || data[i+1] != '>' {
				return nil, 0
			}
			depth--
			i += 2
			if depth == 0 {
				if arrays != 0 {
					return nil, 0
				}
				return fields, i
			}
		case '[':
			if depth == 1 && arrays == 0 {
				fields = append(fields, ' ')
			}
			arrays++
			i++
		case ']':
			arrays--
			if arrays < 0 {
				return nil, 0
			}
			i++
		case '(':
			length := pdfLiteralLength(data[i:])
			if length == 0 {
				return nil, 0
			}
			i += length
			fields = append(fields, ' ')
		case '%':
			end := bytes.IndexAny(data[i:], "\r\n")
			if end < 0 {
				return nil, 0
			}
			i += end
			fields = append(fields, ' ')
		default:
			if depth == 1 && arrays == 0 {
				fields = append(fields, data[i])
			}
			i++
		}
	}
	return nil, 0
}

func pdfLiteralLength(data []byte) int {
	depth := 1
	for i := 1; i < len(data); i++ {
		switch data[i] {
		case '\\':
			i++
		case '(':
			depth++
		case ')':
			depth--
			if depth == 0 {
				return i + 1
			}
		}
	}
	return 0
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
