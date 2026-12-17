package handlers

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"log"
	"net/http"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/dsl/editor"
)

// activeDSLSource names the configuration an editor view was built from.
type activeDSLSource struct {
	Hash  string `json:"hash"`
	Bytes int    `json:"bytes"`
}

// activeDSLView is the active configuration as the editor opens it: its DSL
// and the parse of that DSL.
type activeDSLView struct {
	DSL string `json:"dsl"`
	editor.ParseASTResult
	Source   activeDSLSource `json:"source"`
	Readonly bool            `json:"readonly"`
	// UnknownFields names the fields of a newer Router's config this
	// Dashboard does not know: the view leaves them out and is read-only, so
	// no save drops them.
	UnknownFields []string `json:"unknown_fields,omitempty"`
}

// activeDSLCompiled is the compile of the active configuration's DSL, as the
// editor's YAML view shows it.
type activeDSLCompiled struct {
	editor.CompileResult
	Source activeDSLSource `json:"source"`
}

// activeConfigYAML is the active configuration as the caller may read it:
// with credentials only for a caller allowed to read them. The redacted view
// is built once per revision of the file.
func activeConfigYAML(r *http.Request, configPath string) ([]byte, error) {
	data, err := readPersistedDashboardConfig(configPath)
	if err != nil || callerCanViewConfigSecrets(r) {
		return data, err
	}
	return redactedConfigView(data)
}

// redactedConfigView is the configuration a viewer without the secrets
// permission reads, built once per revision.
func redactedConfigView(data []byte) ([]byte, error) {
	sum := sha256.Sum256(data)
	return configViews.get("redacted:"+hex.EncodeToString(sum[:]), func() ([]byte, error) {
		return redactConfigYAML(data)
	})
}

// ActiveDSLHandler serves the active configuration as the config editor
// opens it, decompiled and parsed on the server: opening the editor sends
// nothing from the browser, however large the configuration.
func ActiveDSLHandler(configPath string, readonly bool) http.HandlerFunc {
	return activeDSLHandler(configPath, readonly, "view", activeDSLViewBuilder(readonly))
}

func activeDSLViewBuilder(readonly bool) func([]byte, activeDSLSource) any {
	return func(yaml []byte, source activeDSLSource) any {
		readable, unknown := readableRouterConfig(yaml)
		viewReadonly := readonly || len(unknown) > 0
		decompiled := editor.Decompile(string(readable))
		if decompiled.Error != "" {
			return activeDSLView{ParseASTResult: editor.ParseASTResult{Error: decompiled.Error}, Source: source, Readonly: viewReadonly, UnknownFields: unknown}
		}
		return activeDSLView{DSL: decompiled.DSL, ParseASTResult: editor.Parse(decompiled.DSL), Source: source, Readonly: viewReadonly, UnknownFields: unknown}
	}
}

// ActiveDSLCompiledHandler serves the compile of the active configuration's
// DSL, for the editor's YAML view.
func ActiveDSLCompiledHandler(configPath string, readonly bool) http.HandlerFunc {
	return activeDSLHandler(configPath, readonly, "compiled", func(yaml []byte, source activeDSLSource) any {
		readable, _ := readableRouterConfig(yaml)
		decompiled := editor.Decompile(string(readable))
		if decompiled.Error != "" {
			return activeDSLCompiled{CompileResult: editor.CompileResult{Error: decompiled.Error}, Source: source}
		}
		compiled := editor.Compile(decompiled.DSL)
		compiled.AST = nil
		return activeDSLCompiled{CompileResult: compiled, Source: source}
	})
}

// activeDSLBody is the encoded editor view of kind for a configuration.
func activeDSLBody(yaml []byte, kind string, build func([]byte, activeDSLSource) any) ([]byte, error) {
	sum := sha256.Sum256(yaml)
	source := activeDSLSource{Hash: hex.EncodeToString(sum[:]), Bytes: len(yaml)}
	return configViews.get(kind+":"+source.Hash, func() ([]byte, error) {
		return json.Marshal(build(yaml, source))
	})
}

func activeDSLHandler(configPath string, readonly bool, kind string, build func([]byte, activeDSLSource) any) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}
		yaml, err := activeConfigYAML(r, configPath)
		if err != nil {
			log.Printf("Failed to read config for the editor: %v", err)
			http.Error(w, "Failed to read config", http.StatusInternalServerError)
			return
		}
		body, err := activeDSLBody(yaml, kind, build)
		if err != nil {
			log.Printf("Failed to encode the editor view: %v", err)
			http.Error(w, "Failed to build the editor view", http.StatusInternalServerError)
			return
		}
		writeConditionalPayload(w, r, "application/json", body)
	}
}
