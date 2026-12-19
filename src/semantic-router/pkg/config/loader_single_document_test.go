package config

import (
	"strings"
	"testing"
)

const singleDocumentConfigA = `version: v0.5
global:
  router:
    streamed_body:
      enabled: true
      max_bytes: 1024
`

const singleDocumentConfigB = `version: v0.5
global:
  router:
    streamed_body:
      enabled: true
      max_bytes: 2048
`

// A config file holds one YAML document. A second one, valid or not, would
// otherwise be dropped without a word, so the loader and the validation path
// refuse the file.
func TestConfigRejectsAdditionalYAMLDocuments(t *testing.T) {
	cases := map[string]string{
		"two valid documents":         singleDocumentConfigA + "---\n" + singleDocumentConfigB,
		"malformed second document":   singleDocumentConfigA + "---\nglobal: [unclosed\n",
		"explicit start on both":      "---\n" + singleDocumentConfigA + "---\n" + singleDocumentConfigB,
		"document end then a new one": singleDocumentConfigA + "...\n---\n" + singleDocumentConfigB,
		"empty document between":      singleDocumentConfigA + "---\n---\n" + singleDocumentConfigB,
	}
	parsers := map[string]func([]byte) (*RouterConfig, error){
		"ParseYAMLBytes":                    ParseYAMLBytes,
		"ParseYAMLBytesWithoutEnvExpansion": ParseYAMLBytesWithoutEnvExpansion,
	}
	for name, data := range cases {
		for parserName, parse := range parsers {
			if _, err := parse([]byte(data)); err == nil || !strings.Contains(err.Error(), "single YAML document") {
				t.Errorf("%s: %s err = %v, want a single-document error", name, parserName, err)
			}
		}
		if err := ValidateRawFields([]byte(data)); err == nil || !strings.Contains(err.Error(), "single YAML document") {
			t.Errorf("%s: ValidateRawFields err = %v, want a single-document error", name, err)
		}
	}
}

func TestConfigAcceptsOneYAMLDocument(t *testing.T) {
	for name, data := range map[string]string{
		"bare":                        singleDocumentConfigA,
		"explicit start":              "---\n" + singleDocumentConfigA,
		"explicit start, end":         "---\n" + singleDocumentConfigA + "...\n",
		"trailing comment":            singleDocumentConfigA + "# end of config\n",
		"trailing separator":          singleDocumentConfigA + "---\n",
		"trailing separator, comment": singleDocumentConfigA + "---\n# end of config\n",
		"trailing empty documents":    singleDocumentConfigA + "---\n---\n",
	} {
		cfg, err := ParseYAMLBytes([]byte(data))
		if err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		if cfg.MaxStreamedBodyBytes != 1024 {
			t.Errorf("%s: max_streamed_body_bytes = %d, want 1024", name, cfg.MaxStreamedBodyBytes)
		}
	}
}
