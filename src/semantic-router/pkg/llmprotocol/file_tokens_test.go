package llmprotocol

import (
	"bytes"
	"compress/zlib"
	"encoding/base64"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// pdf is a PDF with parts for its objects, in base64.
func pdf(parts ...string) string {
	return base64.StdEncoding.EncodeToString([]byte("%PDF-1.7\n%\xe2\xe3\xcf\xd3\n" + strings.Join(parts, "\n") + "\n%%EOF\n"))
}

// objectStream is a PDF object that holds others compressed.
func objectStream(t *testing.T, objects string) string {
	t.Helper()
	var packed bytes.Buffer
	stream := zlib.NewWriter(&packed)
	if _, err := stream.Write([]byte(objects)); err != nil {
		t.Fatal(err)
	}
	if err := stream.Close(); err != nil {
		t.Fatal(err)
	}
	return fmt.Sprintf("7 0 obj\n<</Type/ObjStm/N 3/First 20/Filter/FlateDecode/Length %d>>stream\r\n%s\r\nendstream\nendobj", packed.Len(), packed.String())
}

// A PDF counts by its pages, whatever it weighs, wherever its writer keeps the
// page tree. One whose pages stay unknown counts by its size, up to a cap, and a
// text file counts its text.
func TestInlineFileTokensFollowThePagesNotTheBytes(t *testing.T) {
	picture := func(kilobytes int) string {
		return "9 0 obj<</Length 1>>stream\n" + strings.Repeat("\x00\x9c\xff\x01", kilobytes*256) + "\nendstream endobj"
	}
	root := "2 0 obj<</Type/Pages/Count 12/Kids[3 0 R 40 0 R]>>endobj"
	outline := "5 0 obj<</Type/Outlines/Count 300>>endobj"
	for _, tc := range []struct {
		name, data string
		want       int
	}{
		{"root first, then pictures", pdf("1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj", root, picture(5000)), 12 * InputFilePageTokens},
		{"pictures first, root last", pdf(picture(5000), outline, "2 0 obj\n<< /Type /Pages\n/Kids [\n3 0 R\n]\n/Count 12\n>>\nendobj"), 12 * InputFilePageTokens},
		{"count before type", pdf("2 0 obj << /Count 12 /Kids [ 3 0 R ] /Type /Pages >> endobj"), 12 * InputFilePageTokens},
		{"resources in the root", pdf("2 0 obj <</Resources<</Font<<>>>>/Type/Pages/Count 12>> endobj"), 12 * InputFilePageTokens},
		{"a branch beside the root", pdf(root, "40 0 obj<</Type/Pages/Parent 2 0 R/Count 6/Kids[]>>endobj"), 12 * InputFilePageTokens},
		{"root in an object stream", pdf(picture(1000), objectStream(t, "2 0 40 60 <</Type/Pages/Count 12/Kids[40 0 R]>><</Type/Pages/Parent 2 0 R/Count 6>>")), 12 * InputFilePageTokens},
		{"root in a stream before the pictures", pdf(objectStream(t, "2 0 <</Type/Pages/Count 12/Kids[40 0 R]>>"), picture(1000)), 12 * InputFilePageTokens},
		{"a page added later", pdf(objectStream(t, "2 0 <</Type/Pages/Count 11>>"), objectStream(t, "2 0 <</Type/Pages/Count 12>>")), 12 * InputFilePageTokens},
		{"resources after type", pdf("2 0 obj <</Type/Pages/Resources<</Font<< /Count 99 /Parent 3 0 R >>>>/Count 12>>endobj"), 12 * InputFilePageTokens},
		{"resources before count", pdf("2 0 obj <</Type/Pages/Resources<</Font<<>>>>/Count 12>> endobj"), 12 * InputFilePageTokens},
		{"nested count", pdf("2 0 obj <</Count 12/Resources<</Count 99>>/Type/Pages>> endobj"), 12 * InputFilePageTokens},
		{"parent before resources", pdf("40 0 obj <</Parent 2 0 R/Resources<<>>/Type/Pages/Count 6>> endobj", picture(160)), 160 * 1024 / InputFileBytesPerToken},
		{"nested count only", pdf("2 0 obj <</Type/Pages/Resources<</Count 99>>>> endobj", picture(160)), 160 * 1024 / InputFileBytesPerToken},
		{"comment before page dictionary", pdf("2 0 obj % ignored <<\r\n% another comment\n<</Type/Pages/Count 12>>endobj"), 12 * InputFilePageTokens},
		{"nested type is not the root", pdf(root, "8 0 obj <</Example<</Type/Pages/Count 1000>> >>endobj"), 12 * InputFilePageTokens},
		{"literal and comment are not fields", pdf("2 0 obj <</Type/Pages/Label (escaped \\( /Count 999 /Parent ) % /Count 777\n/Count 12>>endobj"), 12 * InputFilePageTokens},
		{"page removed in compressed revision", pdf(objectStream(t, "2 0 <</Type/Pages/Count 80>>"), objectStream(t, "2 0 <</Type/Pages/Count 1>>")), InputFilePageTokens},
		{"compressed revision replaces plain", pdf(root, objectStream(t, "2 0 <</Type/Pages/Count 1>>")), InputFilePageTokens},
		{"plain revision replaces compressed", pdf(objectStream(t, "2 0 <</Type/Pages/Count 80>>"), "2 0 obj<</Type/Pages/Count 1>>endobj"), InputFilePageTokens},
		{"linearized count is older than revision", pdf("1 0 obj<</Linearized 1/L 99999/O 14/E 5000/N 80/T 90000>>endobj", "2 0 obj<</Type/Pages/Count 1>>endobj"), InputFilePageTokens},
		{"objects on one line", pdf("1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj " + root), 12 * InputFilePageTokens},
		{"made for the web", pdf("1 0 obj<</Linearized 1/L 99999/O 14/E 5000/N 12/T 90000>>endobj", picture(1000)), 12 * InputFilePageTokens},

		{"only a branch of the tree in reach", pdf("40 0 obj<</Type/Pages/Parent 2 0 R/Count 6/Kids[]>>endobj", picture(160)), 160 * 1024 / InputFileBytesPerToken},
		{"a count that is no number", pdf("2 0 obj<</Type/Pages/Count 99999999999999999999>>endobj", picture(160)), 160 * 1024 / InputFileBytesPerToken},
		{"streams that unpack without end", pdf(objectStream(t, "2 0 <</Type/Pages/Count 12>>"), objectStream(t, strings.Repeat(" ", pdfUnpackedBytes))), 1},
		{"root out of reach", pdf(picture(1000), root, picture(1000)), 2000 * 1024 / InputFileBytesPerToken},
		{"pages unknown and large", pdf(picture(20_000)), InputFileMaxTokens},
		{"another document", base64.StdEncoding.EncodeToString([]byte("PK\x03\x04" + strings.Repeat("\x00", 160*1024))), 160 * 1024 / InputFileBytesPerToken},
		{"a text file", base64.StdEncoding.EncodeToString([]byte(strings.Repeat("id,name,value\n", 100_000))), 1_400_000 / InputTextBytesPerToken},
		{"nothing", "", 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := InlineFileTokens(tc.data)
			if exact := tc.want%InputFilePageTokens == 0; got < tc.want || got > tc.want+100 || exact && got != tc.want {
				t.Errorf("InlineFileTokens = %d, want %d", got, tc.want)
			}
		})
	}
}

// These synthetic PDF windows isolate the scanner's shared unpacking limit.
func TestInlineFileTokensRetainLinearizedCountAtUnpackLimit(t *testing.T) {
	hint := "1 0 obj<</Linearized 1/L 99999/O 14/E 5000/N 80/T 90000>>endobj"
	oversized := objectStream(t, strings.Repeat(" ", pdfUnpackedBytes+4096))
	noHint := pdf(oversized)
	for _, tc := range []struct {
		name, data string
		want       int
	}{
		{"hint after unpack limit", pdf(hint, oversized), 80 * InputFilePageTokens},
		{"size after unpack limit without hint", noHint, base64.StdEncoding.DecodedLen(len(noHint)) / InputFileBytesPerToken},
		{"latest page count before unpack limit", pdf(hint, oversized, "2 0 obj<</Type/Pages/Count 1>>endobj"), InputFilePageTokens},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := InlineFileTokens(tc.data); got != tc.want {
				t.Fatalf("InlineFileTokens = %d, want %d", got, tc.want)
			}
		})
	}
}

// A file in the conversation counts the same wherever it is, all of it reserve,
// which no refusal rests on.
func TestInputEstimateCountsAnInlineFileAsReserve(t *testing.T) {
	report := Content{Kind: ContentFile, MediaType: "application/pdf", Data: pdf("2 0 obj<</Type/Pages/Resources<<>>/Count 12>>endobj", strings.Repeat("\x00", 750_000))}
	text := Content{Kind: ContentText, Text: "12345678"}
	bare := EstimateInput(&Request{Messages: []Message{{Role: RoleUser, Content: []Content{text}}}})
	for name, content := range map[string][]Content{
		"message":     {text, report},
		"tool result": {text, {Kind: ContentToolResult, ToolResult: &ToolResult{Content: []Content{report}}}},
	} {
		estimate := EstimateInput(&Request{Messages: []Message{{Role: RoleUser, Content: content}}})
		if estimate.Tokens-bare.Tokens != 12*InputFilePageTokens || estimate.FileTokens != 12*InputFilePageTokens || estimate.ReserveTokens != estimate.FileTokens || !estimate.HasNonText {
			t.Errorf("%s: estimate = %+v, without the file %+v", name, estimate, bare)
		}
	}
	linked := EstimateInput(&Request{Messages: []Message{{Role: RoleUser, Content: []Content{text, {Kind: ContentFile, URL: "https://example.invalid/report.pdf"}}}}})
	if linked.FileTokens != 0 || linked.Tokens != bare.Tokens+len("https://example.invalid/report.pdf") {
		t.Errorf("a linked file: estimate = %+v, without it %+v", linked, bare)
	}
}

// Real PDFs with complete cross-reference information, including an incremental
// revision of the 80-page document and a page tree with inherited resources.
func TestInlineFileTokensCountCurrentPageTree(t *testing.T) {
	for _, tc := range []struct {
		file  string
		pages int
	}{
		{"fresh_1.pdf", 1},
		{"fresh_12.pdf", 12},
		{"fresh_80.pdf", 80},
		{"incremental_1.pdf", 1},
		{"incremental_12.pdf", 12},
		{"nested_resources_12.pdf", 12},
		{"commented_objects_12.pdf", 12},
		{"detached_root_12.pdf", 12},
	} {
		t.Run(tc.file, func(t *testing.T) {
			data, err := os.ReadFile(filepath.Join("testdata", "pdf", tc.file))
			if err != nil {
				t.Fatal(err)
			}
			if got := InlineFileTokens(base64.StdEncoding.EncodeToString(data)); got != tc.pages*InputFilePageTokens {
				t.Fatalf("got %d tokens, want %d", got, tc.pages*InputFilePageTokens)
			}
		})
	}
}
