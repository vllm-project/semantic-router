package wirejson

import (
	"bytes"
	"encoding/json"
	"iter"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/stretchr/testify/require"
)

type inner struct {
	Name  string          `json:"name"`
	Raw   json.RawMessage `json:"raw,omitempty"`
	Again *inner          `json:"again,omitempty"`
}

type outer struct {
	Text      string                     `json:"text"`
	Maybe     *string                    `json:"maybe,omitempty"`
	Flag      bool                       `json:"flag,omitempty"`
	MaybeFlag *bool                      `json:"maybe_flag,omitempty"`
	Count     *int64                     `json:"count,omitempty"`
	Small     int8                       `json:"small"`
	Share     *float64                   `json:"share,omitempty"`
	Raw       json.RawMessage            `json:"raw"`
	Raws      []json.RawMessage          `json:"raws,omitempty"`
	Members   map[string]json.RawMessage `json:"members,omitempty"`
	Names     []string                   `json:"names"`
	Inner     inner                      `json:"inner,omitzero"`
	Inners    []inner                    `json:"inners,omitempty"`
	Any       any                        `json:"any,omitempty"`
	Counts    map[string]int             `json:"counts,omitempty"`
	Number    json.Number                `json:"number,omitempty"`
	NoTag     string
	Skipped   string `json:"-"`
	hidden    string //nolint:unused // It is here to stay out of the JSON.
}

// targets are a value of each kind that a codec reads into.
func targets() []any {
	return []any{
		new(outer), new(*outer), new(inner), new([]inner), new(string), new(*string), new(bool), new(int64), new(float64), new(json.RawMessage),
		new([]json.RawMessage), new(map[string]json.RawMessage), new([]string), new(any), new(struct {
			Type string `json:"type"`
		}), new(struct{ inner }), new(map[string]string), new([]byte), new([2]int), new(json.Number),
	}
}

// sameReading holds Unmarshal to encoding/json on one document, for each target.
func sameReading(t testing.TB, document []byte) {
	t.Helper()
	for index, want := range targets() {
		got := targets()[index]
		wantErr, gotErr := json.Unmarshal(document, want), Unmarshal(document, got)
		require.Equal(t, wantErr, gotErr, "%T: %q", want, document)
		require.Equal(t, want, got, "%T: %q", want, document)

		// A strict reading takes nothing that encoding/json refuses, and leaves the rest alone.
		want, got = targets()[index], targets()[index]
		decoder := json.NewDecoder(bytes.NewReader(document))
		decoder.DisallowUnknownFields()
		wantErr = decoder.Decode(want)
		if !Decode(document, got, Options{Strict: true}) {
			require.Equal(t, targets()[index], got, "%T: %q", want, document)
			continue
		}
		require.NoError(t, wantErr, "%T: %q", want, document)
		require.Equal(t, want, got, "%T: %q", want, document)
		got = targets()[index]
		require.True(t, Decode(document, got, Options{Strict: true, Shared: true}))
		require.Equal(t, want, got, "%T: %q", want, document)
	}
	if !Check(document, Rules{Depth: 128}) {
		return
	}
	// What passed the check reads the same without another look at its strings.
	for index, want := range targets() {
		got := targets()[index]
		require.Equal(t, Decode(document, want, Options{}), Decode(document, got, Options{Checked: true}), "%T: %q", want, document)
		require.Equal(t, want, got, "%T: %q", want, document)
	}
}

var documents = []string{
	``, ` `, `null`, ` null `, `nul`, `nullx`, `true`, `false`, `tr`, `0`, `-0`, `-`, `01`, `1.`, `1.5`, `.5`, `1e5`, `1e`, `1E+5`, `-12e-3`, `127`, `128`, `9223372036854775807`,
	`9223372036854775808`, `1e400`, `""`, `"a"`, `"`, `"a`, `"\`, `"\"`, `"\x"`, `"\u12"`, `"\u12G4"`, `"\u0041\u00e9\u4e2d"`, `"\ud83d\ude00"`, `"\ud83d"`, `"\ude00"`, `"\ud83dA"`,
	`"\ud83d\n"`, `"tab	in it"`, "\"new\nline\"", `"\b\f\n\r\t\/\\\""`, `"<b>&amp;</b>"`, "\"\u2028\u2029\"", "\"\xff\"", "\"\xe2\x80\"", `"中文的文本 and more of it, past eight bytes"`, `"plain text that is longer than one word"`,
	`"text with a quote \" in the middle of it and more behind"`, `[]`, `[ ]`, `[1]`, `[1,]`, `[,1]`, `[1 2]`, `[1,2`, `["a","b"]`, `["a",null]`, `[null]`, `[[[[]]]]`, `{}`, `{ }`, `{"a":1}`, `{"a" : 1 , "b" : [ ] }`,
	`{"a":1,}`, `{a:1}`, `{"a"}`, `{"a":}`, `{"a":1 "b":2}`, `{"a":1`, `{"a":1}}`, `{"a":1} x`, `{"type":"text","text":"hello"}`, `{"Type":"text"}`, `{"TYPE":"a","type":"b"}`, `{"typ\u0065":"text"}`, `{"type":null}`, `{"type":1}`,
	`{"text":"a","maybe":"b","flag":true,"maybe_flag":false,"count":12,"small":-3,"share":0.25,"raw":{"x" : [1, 2] , "y":"<&>"},"raws":[1,"a",{ }],"members":{"b":1,"a":[ ]},"names":["x","y"],"inner":{"name":"n"},"inners":[{"name":"m","raw":null},{"again":{"name":"k","again":{}}}],"any":{"z":[1,null]},"counts":{"a":1},"number":1.50,"NoTag":"n","notag":"other"}`,
	`{"maybe":null,"count":null,"raw":null,"raws":null,"members":null,"names":null,"inner":null,"inners":null,"any":null,"flag":null,"small":null,"share":null,"text":null}`,
	`{"text":1}`, `{"count":1.5}`, `{"count":"1"}`, `{"small":300}`, `{"raws":{}}`, `{"members":[]}`, `{"names":[1]}`, `{"inner":[]}`, `{"inners":{}}`, `{"flag":"true"}`, `{"share":"x"}`, `{"text":"a","text":"b"}`, `{"text":"a","text":null}`,
	`{"inner":{"name":"a"},"inner":{"raw":1}}`, `{"inners":[{"name":"a"}],"inners":[{"raw":1}]}`, `{"unknown":{"deep":[1,{"er":"x"}]},"text":"after"}`, `{"hidden":"x","Skipped":"y","-":"z"}`, `{"中文":1,"é":2}`, `{"":1}`, `{"inner\u017f":[]}`, `{"innerſ":[],"nameſ":["a"]}`, `{"ſmall":3}`,
	`{"text":"` + strings.Repeat("long ", 40) + `","raw":"` + strings.Repeat(`\n\"`, 30) + `"}`, strings.Repeat("[", 40) + strings.Repeat("]", 40), strings.Repeat("[", 12_000) + strings.Repeat("]", 12_000), "\ufeff{}",
}

// recorded are whole requests of real agents.
func recorded(t testing.TB) [][]byte {
	t.Helper()
	paths, err := filepath.Glob("../extproc/testdata/harness_sessions/*.json")
	require.NoError(t, err)
	require.NotEmpty(t, paths)
	var bodies [][]byte
	for _, path := range paths {
		raw, err := os.ReadFile(path)
		require.NoError(t, err)
		var recording struct {
			Requests []struct{ Body json.RawMessage }
		}
		require.NoError(t, json.Unmarshal(raw, &recording))
		for _, request := range recording.Requests {
			bodies = append(bodies, request.Body)
		}
	}
	return bodies
}

func TestReadsAsEncodingJSONDoes(t *testing.T) {
	for _, document := range documents {
		sameReading(t, []byte(document))
	}
	for _, body := range recorded(t) {
		sameReading(t, body)
	}
}

func TestReadsBrokenDocumentsAsEncodingJSONDoes(t *testing.T) {
	for document := range brokenDocuments() {
		sameReading(t, document)
		requireCheckIsSafe(t, document)
	}
}

// brokenDocuments are documents with some bytes changed, dropped or doubled, so mostly no
// JSON any more.
func brokenDocuments() iter.Seq[[]byte] {
	return func(yield func([]byte) bool) {
		random := rand.New(rand.NewSource(7))
		const odd = "\"\\{}[],:0-1.eEtfnu \n\t\x00\x1f\x7f\xe2\x80\xa8\xff<&aZ"
		for range 20_000 {
			document := []byte(documents[random.Intn(len(documents))])
			if len(document) == 0 || len(document) > 2_000 {
				continue
			}
			for range 1 + random.Intn(3) {
				at := random.Intn(len(document))
				switch random.Intn(3) {
				case 0:
					document[at] = odd[random.Intn(len(odd))]
				case 1:
					document = append(document[:at:at], document[min(at+1+random.Intn(3), len(document)):]...)
				case 2:
					document = append(document[:at:at], append([]byte{odd[random.Intn(len(odd))]}, document[at:]...)...)
				}
				if len(document) == 0 {
					break
				}
			}
			if !yield(document) {
				return
			}
		}
	}
}

// requireCheckIsSafe holds a document that Check takes to what it promises.
func requireCheckIsSafe(t testing.TB, document []byte) {
	t.Helper()
	if !Check(document, Rules{Depth: 128}) {
		return
	}
	require.True(t, json.Valid(document), "%q", document)
	require.True(t, utf8.Valid(document), "%q", document)
	var value any
	decoder := json.NewDecoder(bytes.NewReader(document))
	decoder.UseNumber() // a number may be larger than any float
	require.NoError(t, decoder.Decode(&value))
	// A member that came twice, or half a surrogate pair, would not come back.
	require.Equal(t, membersOf(t, document), countMembers(value), "%q", document)
	again, err := json.Marshal(value)
	require.NoError(t, err)
	require.NotContains(t, string(bytes.ReplaceAll(again, []byte(`\\`), nil)), `\ufffd`)
}

func membersOf(t testing.TB, document []byte) int {
	t.Helper()
	decoder, count := json.NewDecoder(bytes.NewReader(document)), 0
	var open []bool // whether each open value is an object
	name := false
	for {
		token, err := decoder.Token()
		if err != nil {
			return count
		}
		if name && token != json.Delim('}') {
			count++
			name = false
			continue
		}
		switch token {
		case json.Delim('{'), json.Delim('['):
			open = append(open, token == json.Delim('{'))
		case json.Delim('}'), json.Delim(']'):
			open = open[:len(open)-1]
		}
		name = len(open) > 0 && open[len(open)-1]
	}
}

func countMembers(value any) int {
	count := 0
	switch value := value.(type) {
	case map[string]any:
		for _, member := range value {
			count += 1 + countMembers(member)
		}
	case []any:
		for _, element := range value {
			count += countMembers(element)
		}
	}
	return count
}

// Raw values are parts of the document, or copies of it. Either way who appends to one
// writes nothing into the document.
func TestRawValuesEndWhereTheyEnd(t *testing.T) {
	for _, shared := range []bool{true, false} {
		document := []byte(`{"raw":[1,2],"raws":["a",{}],"members":{"b":1},"text":"after"}`)
		before := string(document)
		var value outer
		require.True(t, Decode(document, &value, Options{Shared: shared}))
		for _, raw := range append(value.Raws, value.Raw, value.Members["b"]) {
			_ = append(raw, "written over"...)
			require.Equal(t, before, string(document))
			require.Equal(t, shared, bytes.Contains(document, raw) && sameMemory(document, raw), "%s", raw)
		}
	}
}

func sameMemory(document, raw []byte) bool {
	for at := range document {
		if &document[at] == &raw[0] {
			return true
		}
	}
	return false
}

func TestCheckTakesAPlainDocumentAndNoOther(t *testing.T) {
	shape := &Shape{Members: map[string]*Shape{
		"model": nil, "messages": {Element: &Shape{Members: map[string]*Shape{"role": nil, "content": nil}}},
	}}
	many := func(last string) string {
		names := make([]string, 0, 60)
		for i := range 60 {
			names = append(names, `"n`+strings.Repeat("x", i)+`":1`)
		}
		return "{" + strings.Join(append(names, last), ",") + "}"
	}
	for document, want := range map[string]bool{
		`{"a":{"b":[1,{"c":null}]}}`: true, ` {"a" : 1 } `: true, `"text"`: true, `[]`: true, `"\ud83d\ude00"`: true, `"\\ud83d"`: true, many(`"last":1`): true, `{"é":1,"e":2}`: true,
		``: false, `{"a":1,"a":2}`: false, `{"a":1,"A":2}`: false, `{"a":1,"\u0061":2}`: false, `{"\u212a":1,"k":2}`: false, `{"É":1,"é":2}`: false, many(`"NX":1`): false, `{"a":{"b":1,"b":1}}`: false,
		`"\ud83d"`: false, `{"\ude00":1}`: false, "\"\xff\"": false, `{} {}`: false, `{}x`: false, `[[[[[[1]]]]]]`: false, `[[[[[1]]]]]`: true, `[[[[[[]]]]]]`: true,
	} {
		require.Equal(t, want, Check([]byte(document), Rules{Depth: 5, FoldNames: true}), "%s", document)
	}
	require.True(t, Check([]byte(`{"a":1,"A":2}`), Rules{Depth: 5}), "names that differ in case")
	require.False(t, Check([]byte(`{}`), Rules{}), "no depth")
	for document, want := range map[string]bool{
		`{"model":"m","messages":[{"role":"user","content":[{"any":"thing"}]},null]}`: true, `{"messages":null}`: true, `null`: true, `{"mod\u0065l":1}`: true,
		`{"Model":"m"}`: false, `{"other":1}`: false, `{"messages":{}}`: false, `{"messages":["text"]}`: false, `{"messages":[{"name":1}]}`: false, `[]`: false, `"text"`: false,
	} {
		require.Equal(t, want, Check([]byte(document), Rules{Depth: 5, FoldNames: true, Shape: shape}), "%s", document)
	}
}

func FuzzReadsAsEncodingJSONDoes(f *testing.F) {
	for _, document := range documents {
		f.Add([]byte(document))
	}
	f.Fuzz(func(t *testing.T, document []byte) {
		sameReading(t, document)
		requireCheckIsSafe(t, document)
	})
}
